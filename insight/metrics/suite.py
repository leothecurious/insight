"""Representation metrics computed over encoded evaluation windows.

Each metric is ``fn(lat, **params) -> dict``. ``run`` evaluates a configured
list of them.

Sources:
  state_probe   Gonzalez Laiz & Schneider, arXiv 2610.37588 (App. D)
  rollout_probe Sobal et al., arXiv 2211.10831: each dot's position read from open-loop predictions
  frame_probe, shuffled_rollout_probe, action_probe
                rollout_probe's readout on other inputs: what one frame shows, what its score owes to the
                right first frame, and what the actions alone give
  rank_spectrum EpiWM worldmodel/analysis/probes.py (the-puzzler/epijepa@0d43616)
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
):
    """Decode each target from the latent with each probe kind and window.

    Window w reads [z_{t-w+1}; ...; z_t]. All windows use the same frames
    (t >= max(windows) - 1), so they differ only in the input.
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
            kind, inputs[w][0], ys[i][tr], inputs[w][1], ys[i][te], angles[i], controls[i], seed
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


def rollout_probe(lat, max_train=None, max_test=None, seed=0, targets=None):
    """Joint linear position readout shared across all open-loop timesteps.

    The linear readout is fit in float64, since a float32 fit inflates r.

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
    """
    if lat.predicted_z is None:
        raise ValueError("rollout_probe requires predicted_z from rollout extraction")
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

    probe = probes.fit_probe(
        "linear",
        predicted_z[n[tr], t[tr]].astype(np.float64),
        target[n[tr], t[tr]],
    )
    y = target[n[te], t[te]]
    prediction = probe.predict(predicted_z[n[te], t[te]].astype(np.float64))
    centre = np.full_like(y, 0.5)
    # The first frame's true position at every step: what a rollout that never moves the dot scores.
    copy_first = target[n[te], 0]
    steps = lat.valid.shape[1]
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
            "n_train": len(tr),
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
    """``rollout_probe``'s readout, fitted as there, scored on rollouts from another window's first frame."""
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


METRICS = {
    f.__name__: f
    for f in (
        state_probe,
        rollout_probe,
        frame_probe,
        shuffled_rollout_probe,
        action_probe,
        reverse_probe,
        rank_spectrum,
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
