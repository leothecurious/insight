"""Representation metrics computed over encoded evaluation windows.

Each metric is ``fn(lat, **params) -> dict``. ``run`` evaluates a configured
list of them.

Sources:
  state_probe   Gonzalez Laiz & Schneider, arXiv 2610.37588 (App. D)
  rollout_probe Sobal et al., arXiv 2211.10831: each dot's position read from open-loop predictions
  frame_probe, shuffled_rollout_probe, action_probe
                rollout_probe's readout on other inputs: what one frame shows, what its score owes to the
                right context, and what the actions alone give
  rollout_state_probe
                the rollout probes of mkarmann/motion-jepa@1ef29a7 (train_probes.py): state_probe on the
                predicted embeddings of the open-loop steps
  rank_spectrum EpiWM worldmodel/analysis/probes.py (the-puzzler/epijepa@0d43616)
  latent_spread the observed and the predicted embeddings' spread and norm, on test frames
"""

from dataclasses import replace

import numpy as np
import torch
from sklearn.metrics import r2_score
from sklearn.utils.parallel import Parallel, delayed

from insight.metrics import probes


def _frames(lat, min_t=0):
    """Window and position of every valid frame at or after ``min_t``, and
    whether its window is on the train side."""
    valid = lat.valid.numpy().copy()
    valid[:, :min_t] = False
    n, t = np.nonzero(valid)
    return n, t, lat.train.numpy()[n]


def _from_context(lat):
    """``lat`` from its last context frame on, so step k is k steps after that frame."""
    start = lat.history - 1
    if not start:
        return lat
    cut = {name: getattr(lat, name)[:, start:] for name in ("z", "action", "valid", "target")}
    return replace(lat, **cut, predicted_z=lat.predicted_z[:, start:], shuffled_z=None, history=1)


def _split(train, max_train, max_test, seed):
    """Index arrays of train and test frames, subsampled to the given caps."""
    rng = np.random.default_rng(seed)
    out = []
    for side, cap in ((train, max_train), (~train, max_test)):
        idx = np.nonzero(side)[0]
        if cap is not None and len(idx) > cap:
            idx = np.sort(rng.choice(idx, cap, replace=False))
        out.append(idx)
    return out


def _selected(lat, groups):
    return [i for i, g in enumerate(lat.target_group) if groups is None or g in groups]


def _state_features(lat, n, t, columns=None):
    """True state at frames (n, t): every target, angles as (cos, sin)."""
    y = lat.target.numpy()[n, t]
    columns = range(y.shape[1]) if columns is None else columns
    return np.concatenate([probes.encode_target(y[:, j], lat.target_angle[j]) for j in columns], 1)


def state_probe(
    lat,
    groups=None,
    kinds=("linear", "mlp"),
    windows=(1,),
    max_train=20000,
    max_test=5000,
    seed=0,
    by_step=False,
):
    """Decode each target from the latent with each probe kind and window.

    Window w reads [z_{t-w+1}; ...; z_t]. All windows use the same frames
    (t >= max(windows) - 1), so they differ only in the input. ``by_step`` also scores each fit
    on the test frames of each position t, as a ``per_step`` list.
    """
    z = lat.z.numpy()
    n, t, side = _frames(lat, max(windows) - 1)
    tr, te = _split(side, max_train, max_test, seed)
    state = _state_features(lat, n, t)
    targets = list(_selected(lat, groups))
    ys = [lat.target.numpy()[n, t, j] for j in targets]
    angles = [lat.target_angle[j] for j in targets]
    inputs = {w: [probes.windowed(z, n[rows], t[rows], w) for rows in (tr, te)] for w in windows}
    # Every fit is independent; the caller's joblib config sets how many run at once.
    controls = Parallel()(
        delayed(probes.control_mae)(state[tr], y[tr], state[te], y[te], angle, seed)
        for y, angle in zip(ys, angles, strict=True)
    )
    fits = [(i, w, kind) for i in range(len(targets)) for w in windows for kind in kinds]
    scores = Parallel()(
        delayed(probes.probe_errors)(
            kind,
            inputs[w][0],
            ys[i][tr],
            inputs[w][1],
            ys[i][te],
            angles[i],
            controls[i],
            seed,
            t[te] if by_step else None,
            lat.valid.shape[1],
        )
        for i, w, kind in fits
    )
    out = {
        lat.target_names[j]: {"control_mae": c, "n_train": len(tr), "n_test": len(te)}
        for j, c in zip(targets, controls, strict=True)
    }
    for (i, w, kind), score in zip(fits, scores, strict=True):
        out[lat.target_names[targets[i]]][f"{kind}_w{w}"] = score
    return out


def rollout_state_probe(
    lat, groups=None, kinds=("linear", "mlp"), max_train=20000, max_test=5000, seed=0
):
    """``state_probe`` on the predicted embeddings of the open-loop steps, fit on the steps pooled.

    As in the MotionJEPA release (mkarmann/motion-jepa@1ef29a7), the probe reads the predictions
    after the context and is scored against the true state at the same frames. ``per_step`` lists
    the scores of step k, k steps after the last context frame, which is left out (None).
    """
    if lat.predicted_z is None:
        raise ValueError("rollout_state_probe requires predicted_z from rollout extraction")
    lat = _from_context(lat)
    valid = lat.valid.clone()
    valid[:, 0] = False
    lat = replace(lat, z=lat.predicted_z, valid=valid)
    return state_probe(lat, groups, kinds, (1,), max_train, max_test, seed, by_step=True)


def _rollout_scores(prediction, y, test_t, steps):
    """Per-step and pooled RMSE of ``(n, d)`` position predictions, in the units of ``y``."""
    squared_error = ((prediction - y) ** 2).sum(axis=1)
    counts = [int((test_t == step).sum()) for step in range(steps)]
    per_step = [
        float(np.sqrt(squared_error[test_t == step].mean())) if count else None
        for step, count in enumerate(counts)
    ]
    return {
        "rmse_per_step": per_step,
        "mean_rmse": float(np.mean([value for value in per_step if value is not None])),
        "pooled_rmse": float(np.sqrt(squared_error.mean())),
    }


def _rollout_fit(lat, fit, seed, predicted_z, target, n, t, tr, te):
    """Predicted positions of the test frames under one readout fit, the frames it was fit on and
    the test frames it can score.

    ``per_step`` fits one readout per open-loop step on that step's train frames, so a step with no
    train frames gets no readout and its test frames stay unscored. ``shared_matched`` fits the
    shared readout on a random subsample of one step's train frames, to hold the fit size against
    ``per_step``. ``observed`` fits on the observed embeddings of the train frames instead of their
    predictions.
    """
    steps = lat.valid.shape[1]
    if fit == "per_step":
        prediction = np.full((len(te), target.shape[2]), np.nan)
        keep = np.zeros(len(te), dtype=bool)
        n_train = 0
        for step in range(steps):
            rows_tr, rows_te = t[tr] == step, t[te] == step
            if not rows_tr.any() or not rows_te.any():
                continue
            probe = probes.fit_probe(
                "linear",
                predicted_z[n[tr][rows_tr], t[tr][rows_tr]].astype(np.float64),
                target[n[tr][rows_tr], t[tr][rows_tr]],
            )
            prediction[rows_te] = probe.predict(
                predicted_z[n[te][rows_te], t[te][rows_te]].astype(np.float64)
            )
            keep |= rows_te
            n_train += int(rows_tr.sum())
        return prediction, keep, n_train
    if fit == "shared_matched":
        counts = [int((t[tr] == step).sum()) for step in range(steps)]
        size = int(np.median([count for count in counts if count]))
        rows = np.sort(np.random.default_rng(seed).choice(tr, size, replace=False))
    elif fit in ("shared", "observed"):
        rows = tr
    else:
        raise ValueError(f"unknown rollout_probe fit: {fit}")
    source = lat.z.numpy() if fit == "observed" else predicted_z
    probe = probes.fit_probe(
        "linear", source[n[rows], t[rows]].astype(np.float64), target[n[rows], t[rows]]
    )
    return (
        probe.predict(predicted_z[n[te], t[te]].astype(np.float64)),
        np.ones(len(te), dtype=bool),
        len(rows),
    )


def rollout_probe(lat, max_train=None, max_test=None, seed=0, targets=None, fits=None):
    """Joint linear position readout shared across all open-loop timesteps.

    The linear readout is fit in float64, since a float32 fit inflates r.

    Step k is k steps after the last context frame, which is step 0 for a one-frame context.
    Dot coordinates are fractions of the image side length. The paper-style
    summary averages timestep Euclidean RMSEs, rather than pooling frames.
    ``r`` is the mean RMSE over that of a predictor that always says the centre.

    The joint fit's fields stay at the top level of the result, unchanged key for key, so old and
    new records compare. ``fits`` adds readouts under one ``fits`` key, each with the same fields:
    ``per_step`` one readout per open-loop step, ``shared_matched`` the joint fit on a random
    subsample of one step's train frames and ``observed`` a readout fit on the observed embeddings
    of the train frames and applied to the predictions. Listing ``shared`` adds nothing. ``targets``
    reports the one shared readout whatever ``fits`` says.

    ``targets`` maps a name to the ``(x, y)`` target names of one dot. It reads every dot from one
    readout fitted on all their coordinates, as Sobal et al.'s 3-dots probe does (a linear readout's
    outputs are independent). The result then has an entry per name, and ``average`` takes the mean of
    the dots' RMSEs, over that of the centre predictor; its ``r_pooled`` pools frames and dots as
    Sobal et al.'s code does. Without ``targets`` the one dot is ``dot_x``, ``dot_y`` and the result
    is its entry. Each dot's entry also holds, under ``coordinates``, the two coordinates' errors on
    their own, keyed by target name.
    """
    if lat.predicted_z is None:
        raise ValueError("rollout_probe requires predicted_z from rollout extraction")
    lat = _from_context(lat)
    dots = {"dot": ("dot_x", "dot_y")} if targets is None else dict(targets)
    names = [name for pair in dots.values() for name in pair]
    if any(lat.target_names.count(name) != 1 for name in names):
        raise ValueError(f"rollout_probe requires unique targets {names}")
    columns = [lat.target_names.index(name) for name in names]
    n, t, side = _frames(lat)
    tr, te = _split(side, max_train, max_test, seed)
    if not len(tr) or not len(te):
        raise ValueError("rollout_probe requires valid train and test frames")
    predicted_z, target = lat.predicted_z.numpy(), lat.target.numpy()[:, :, columns]
    y = target[n[te], t[te]]
    centre = np.full_like(y, 0.5)
    # The last context frame's true position at every step: what a rollout that never moves the dot scores.
    copy_first = target[n[te], 0]
    steps = lat.valid.shape[1]

    def scored(fit):
        """The results of one readout fit, scored on the test frames it can score."""
        prediction, keep, n_train = _rollout_fit(lat, fit, seed, predicted_z, target, n, t, tr, te)
        test_t = t[te][keep]
        results = {}
        for i, name in enumerate(dots):
            pair = slice(2 * i, 2 * i + 2)
            model = _rollout_scores(prediction[keep][:, pair], y[keep][:, pair], test_t, steps)
            center = _rollout_scores(centre[keep][:, pair], y[keep][:, pair], test_t, steps)
            copy = _rollout_scores(copy_first[keep][:, pair], y[keep][:, pair], test_t, steps)
            coordinates = {
                names[column]: _rollout_scores(
                    prediction[keep][:, [column]], y[keep][:, [column]], test_t, steps
                )
                for column in (2 * i, 2 * i + 1)
            }
            results[name] = {
                "units": "coordinate side length",
                "n_train": n_train,
                "n_test": len(test_t),
                "n_test_per_step": [int((test_t == step).sum()) for step in range(steps)],
                **model,
                "coordinates": coordinates,
                "center_control": center,
                "copy_first_control": copy,
                "r": model["mean_rmse"] / center["mean_rmse"],
                "r_pooled": model["pooled_rmse"] / center["pooled_rmse"],
            }
        if targets is None:
            return results["dot"]
        mean_rmse = float(np.mean([v["mean_rmse"] for v in results.values()]))
        center_rmse = float(np.mean([v["center_control"]["mean_rmse"] for v in results.values()]))
        copy_rmse = float(np.mean([v["copy_first_control"]["mean_rmse"] for v in results.values()]))
        # Sobal et al.'s code and Table 1 average the dots as the root of the mean squared pooled RMSE.
        pooled_rmse = float(np.sqrt(np.mean([v["pooled_rmse"] ** 2 for v in results.values()])))
        center_pooled = float(
            np.sqrt(np.mean([v["center_control"]["pooled_rmse"] ** 2 for v in results.values()]))
        )
        results["average"] = {
            "mean_rmse": mean_rmse,
            "pooled_rmse": pooled_rmse,
            "center_control": {"mean_rmse": center_rmse, "pooled_rmse": center_pooled},
            "copy_first_control": {"mean_rmse": copy_rmse},
            "r": mean_rmse / center_rmse,
            "r_pooled": pooled_rmse / center_pooled,
        }
        return results

    shared = scored("shared")
    if targets is not None or fits is None:
        return shared
    extra = {fit: scored(fit) for fit in fits if fit != "shared"}
    if not extra:
        return shared
    return {**shared, "fits": extra}


def frame_probe(lat, **params):
    """``rollout_probe`` on each frame's own embedding, with no rollout."""
    return rollout_probe(replace(lat, predicted_z=lat.z), **params)


def shuffled_rollout_probe(lat, **params):
    """``rollout_probe``'s readout, fitted as there, scored on rollouts from another window's context."""
    test_shuffled = torch.where(lat.train[:, None, None], lat.predicted_z, lat.shuffled_z)
    return rollout_probe(replace(lat, predicted_z=test_shuffled), **params)


def action_probe(lat, **params):
    """``rollout_probe`` on the sum of the actions taken before each frame, with no frame at all."""
    # Action t follows frame t, so it is left out of frame t's sum.
    taken = lat.action.cumsum(1) - lat.action
    return rollout_probe(replace(lat, predicted_z=taken), **params)


def reverse_probe(
    lat,
    groups=("state",),
    kinds=("linear",),
    max_train=20000,
    max_test=5000,
    seed=0,
):
    """Share of latent variance the true state explains: variance-weighted
    R^2 of the latent regressed on the targets in ``groups``."""
    z = lat.z.numpy()
    n, t, side = _frames(lat)
    tr, te = _split(side, max_train, max_test, seed)
    X = _state_features(lat, n, t, _selected(lat, groups))
    y = z[n, t]
    out = {}
    for kind in kinds:
        m = probes.fit_probe(kind, X[tr], y[tr], seed)
        out[kind] = float(r2_score(y[te], m.predict(X[te]), multioutput="variance_weighted"))
    return out


def effective_rank(Z):
    """exp of the entropy of the normalized singular values of centered Z."""
    Z = torch.as_tensor(Z, dtype=torch.float64)
    sv = torch.linalg.svdvals(Z - Z.mean(0))
    total = sv.sum()
    if total == 0:
        return 0.0, sv
    p = sv / total
    return float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum())), sv


def rank_spectrum(lat, frame=None, top=32, max_frames=None, seed=0, validation_only=False):
    """Effective rank and PCA spectrum for a seeded sample of valid frames.

    Constant embeddings have rank and variance shares of zero.
    """
    valid = lat.valid.numpy()
    if validation_only:
        valid = valid & ~lat.train.numpy()[:, None]
    if frame is None:
        n, t = np.nonzero(valid)
    else:
        n = np.flatnonzero(valid[:, frame])
        t = np.full_like(n, frame)
    if max_frames is not None and len(n) > max_frames:
        keep = np.sort(np.random.default_rng(seed).choice(len(n), max_frames, replace=False))
        n, t = n[keep], t[keep]
    if not len(n):
        raise ValueError("rank_spectrum needs at least one valid frame")
    erank, sv = effective_rank(lat.z[n, t])
    variance = sv.square()
    ev = variance / variance.sum() if erank else variance
    return {
        "erank": erank,
        "top2_var": float(ev[:2].sum()),
        "spectrum": ev[:top].tolist(),
        "dim": int(lat.z.shape[-1]),
        "n": len(n),
    }


def latent_spread(lat, max_test=None, seed=0):
    """Mean over dimensions of the per-dimension standard deviation, and the mean embedding L2 norm,
    of the observed and the predicted embeddings on the test frames."""
    if lat.predicted_z is None:
        raise ValueError("latent_spread requires predicted_z from rollout extraction")
    n, t, side = _frames(lat, lat.history - 1)
    _, te = _split(side, None, max_test, seed)
    out = {"n_test": len(te)}
    for name, embeddings in (("observed", lat.z), ("predicted", lat.predicted_z)):
        z = embeddings.numpy()[n[te], t[te]].astype(np.float64)
        out[name] = {
            "per_dim_std_mean": float(z.std(axis=0).mean()),
            "l2_norm_mean": float(np.linalg.norm(z, axis=1).mean()),
        }
    return out


METRICS = {
    f.__name__: f
    for f in (
        state_probe,
        rollout_probe,
        rollout_state_probe,
        frame_probe,
        shuffled_rollout_probe,
        action_probe,
        reverse_probe,
        rank_spectrum,
        latent_spread,
    )
}


def run(lat, metrics):
    """Evaluate each configured metric; ``metrics`` is a list of ``{name, **params}``."""
    results = {}
    for entry in metrics:
        params = dict(entry)
        name = params.pop("name")
        print(f"metric {name}", flush=True)
        results[name] = METRICS[name](lat, **params)
    return results
