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
  rank_spectrum the effective rank of Roy & Vetterli (2007), and the PCA variance shares
  latent_spread the observed and the predicted embeddings' spread and norm, on test frames
"""

from dataclasses import replace

import numpy as np
import torch
from sklearn.metrics import r2_score
from sklearn.utils.parallel import Parallel, delayed

from insight.metrics import probes
from insight.metrics.reference_probe import reference_probe
from insight.metrics.representation_probe import representation_probe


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


def fit_transfer_heads(lat, target, horizon, max_train=None, max_test=None, seed=0):
    """Fit matched real and forecast OLS heads and return heads and held-row indices.

    Horizon counts steps after the last context frame. Extraction must have validated the
    HDF5 split using recorded episode IDs in a shared namespace.
    """
    if lat.predicted_z is None:
        raise ValueError("transfer readout requires rollout extraction")
    if not lat.provenance or not lat.provenance.get("split_files"):
        raise ValueError("transfer readout requires a verified HDF5 split")
    if (
        not isinstance(horizon, int)
        or horizon < 1
        or lat.history - 1 + horizon >= lat.valid.shape[1]
    ):
        raise ValueError("transfer horizon must select a predicted frame")
    if lat.target_names.count(target) != 1:
        raise ValueError(f"transfer readout requires unique target {target}")
    column = lat.target_names.index(target)
    if lat.target_angle[column]:
        raise ValueError("transfer readout requires a scalar target")
    t = lat.history - 1 + horizon
    n = np.flatnonzero(lat.valid[:, t].numpy())
    tr, te = _split(lat.train.numpy()[n], max_train, max_test, seed)
    if not len(tr) or len(te) < 2:
        raise ValueError("transfer readout requires fit and at least two held examples")
    y = lat.target.numpy()[n, t, column]
    real, forecast = lat.z.numpy()[n, t], lat.predicted_z.numpy()[n, t]
    heads = {
        name: probes.fit_probe("linear", x[tr], y[tr])
        for name, x in (("real", real), ("forecast", forecast))
    }
    return heads, n[tr], n[te]


def transfer_probe(lat, target, horizon, max_train=None, max_test=None, seed=0):
    """Score matched real- and forecast-trained readouts on the same successors."""
    heads, tr, te = fit_transfer_heads(lat, target, horizon, max_train, max_test, seed)
    t = lat.history - 1 + horizon
    y = lat.target.numpy()[te, t, lat.target_names.index(target)]
    scores = {}
    for name, head, x in (
        ("real_on_real", heads["real"], lat.z),
        ("real_on_forecast", heads["real"], lat.predicted_z),
        ("forecast_on_forecast", heads["forecast"], lat.predicted_z),
    ):
        prediction = head.predict(x.numpy()[te, t])
        error = prediction - y
        scores[name] = {
            "mae": float(np.abs(error).mean()),
            "rmse": float(np.sqrt(np.mean(error**2))),
            "r2": float(r2_score(y, prediction)),
        }
    return {
        "target": target,
        "horizon": horizon,
        "n_train": len(tr),
        "n_test": len(te),
        "train_windows": tr.tolist(),
        "test_windows": te.tolist(),
        "scores": scores,
    }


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


def rollout_probe(lat, max_train=None, max_test=None, seed=0, targets=None, fits=(), fit="shared"):
    """Joint linear position readout shared across all open-loop timesteps.

    The linear readout is fit in float64, since a float32 fit inflates r.

    Step k is k steps after the last context frame, which is step 0 for a one-frame context.
    Dot coordinates are fractions of the image side length. The paper-style
    summary averages timestep Euclidean RMSEs, rather than pooling frames.
    ``r`` is the mean RMSE over that of a predictor that always says the centre.

    ``targets`` maps a name to the ``(x, y)`` target names of one dot. It reads every dot from one
    readout fitted on all their coordinates, as Sobal et al.'s 3-dots probe does (a linear readout's
    outputs are independent). The result then has an entry per name, and ``average`` takes the mean of
    the dots' RMSEs, over that of the centre predictor; its ``r_pooled`` pools frames and dots as
    Sobal et al.'s code does. Without ``targets`` the one dot is ``dot_x``, ``dot_y`` and the result
    is its entry. Each dot's entry also holds, under ``coordinates``, the two coordinates' errors on
    their own, keyed by target name.

    ``fits`` adds the same result for other ways to fit the readout, under a ``fits`` key. They tell a
    lost position from one the steps encode differently: ``per_step`` fits one readout per step,
    ``shared_matched`` the shared one on as many frames as each of those, and ``observed`` one on
    the observed embeddings of the train frames.
    """
    if fits:
        args = (lat, max_train, max_test, seed, targets)
        extra = {name: rollout_probe(*args, fit=name) for name in fits}
        return {**rollout_probe(*args), "fits": extra}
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
    steps = lat.valid.shape[1]
    everything = slice(None)
    if fit == "per_step":
        groups = [(t[tr] == step, t[te] == step) for step in range(steps)]
    elif fit == "shared_matched":
        rows = np.random.default_rng(seed).choice(len(tr), len(tr) // steps, replace=False)
        groups = [(rows, everything)]
    elif fit in ("shared", "observed"):
        groups = [(everything, everything)]
    else:
        raise ValueError(f"unknown rollout_probe fit: {fit}")
    x = (lat.z.numpy() if fit == "observed" else predicted_z)[n[tr], t[tr]]
    x_test, y_train, y = predicted_z[n[te], t[te]], target[n[tr], t[tr]], target[n[te], t[te]]
    prediction = np.empty(y.shape)
    for rows, rows_test in groups:
        probe = probes.fit_probe("linear", x[rows], y_train[rows])
        prediction[rows_test] = probe.predict(x_test[rows_test])
    centre = np.full_like(y, 0.5)
    # The last context frame's true position at every step: what a rollout that never moves the dot scores.
    copy_first = target[n[te], 0]
    results = {}
    for i, name in enumerate(dots):
        pair = slice(2 * i, 2 * i + 2)
        model = _rollout_scores(prediction[:, pair], y[:, pair], t[te], steps)
        center = _rollout_scores(centre[:, pair], y[:, pair], t[te], steps)
        copy = _rollout_scores(copy_first[:, pair], y[:, pair], t[te], steps)
        coordinates = {
            names[column]: _rollout_scores(prediction[:, [column]], y[:, [column]], t[te], steps)
            for column in (2 * i, 2 * i + 1)
        }
        results[name] = {
            "units": "coordinate side length",
            "n_train": sum(len(x[rows]) for rows, _ in groups),
            "n_test": len(te),
            "n_test_per_step": [int((t[te] == step).sum()) for step in range(steps)],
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


def frame_probe(lat, **params):
    """``rollout_probe`` on each frame's own embedding, with no rollout."""
    return rollout_probe(replace(lat, predicted_z=lat.z), **params)


def shuffled_rollout_probe(lat, **params):
    """``rollout_probe``'s readout, fitted as there, scored on rollouts from another window's context."""
    if lat.shuffled_z is None:
        raise ValueError("shuffled_rollout_probe requires shuffled rollout extraction")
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
    return float(torch.special.entr(sv / total).sum().exp()), sv


def rank_spectrum(lat, frame=None, top=32, max_frames=None, seed=0, validation_only=False):
    """Effective rank, PCA spectrum and mean per-dimension SD for a seeded sample of valid frames.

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
    z = lat.z[n, t].numpy().astype(np.float64)
    erank, sv = effective_rank(z)
    variance = sv.square()
    ev = variance / variance.sum() if erank else variance
    return {
        "erank": erank,
        "per_dim_std_mean": float(z.std(axis=0).mean()),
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
        reference_probe,
        representation_probe,
        rollout_probe,
        rollout_state_probe,
        transfer_probe,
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
    names = [entry["name"] for entry in metrics]
    if len(names) != len(set(names)):
        raise ValueError("metric names must be unique")
    results = {}
    for entry in metrics:
        params = dict(entry)
        name = params.pop("name")
        print(f"metric {name}", flush=True)
        results[name] = METRICS[name](lat, **params)
    return results
