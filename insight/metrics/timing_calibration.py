"""Independent real-frame calibration for the development timing readout."""

from pathlib import Path

import h5py
import numpy as np
import torch
from sklearn.metrics import r2_score

from insight.data import reversals as bank
from insight.envs import dino
from insight.metrics.decision import DATA_HASHES
from insight.provenance import digest

INDEX_HASH = "0cbb11f47bbf5d0348d3fbdc2dbb8fad085288dd088c6c0272bd77b948dabaa8"
COUPLED_HASH = "b6570b401ed8b9812ce11dcbf234cec203db5721dc8a0f5256c7d2d74090ed2b"
REPLAY_HASH = "51be4272e885abc7eed6df3fe7b514f59e4eeddd7d521ff4212f035545eb30b4"
CAPS = (0.8, 0.86, 0.95, 0.995)


def starts(indices, coupled, replay, readout_files):
    """Verify independent starts and construct matched lamp-off successor branches."""
    indices, coupled, replay = map(Path, (indices, coupled, replay))
    if tuple(map(digest, (indices, coupled, replay))) != (INDEX_HASH, COUPLED_HASH, REPLAY_HASH):
        raise ValueError("incorrect independent calibration inputs")
    if tuple(map(digest, readout_files)) != DATA_HASHES:
        raise ValueError("incorrect readout fitting inputs")
    with np.load(indices, allow_pickle=False) as raw:
        episode, step, truth = (raw[k].copy() for k in ("episode", "step", "truth"))
    if len(np.unique(episode)) != 689 or not np.all((step >= 0) & (step < 24)):
        raise ValueError("invalid calibration start indices")
    for path in readout_files:
        with h5py.File(path) as f:
            if np.intersect1d(episode, f["episode_idx"][f["ep_offset"][:]]).size:
                raise ValueError("calibration overlaps readout episodes")

    def read(path):
        with h5py.File(path) as f:
            return (
                f["state"][:].reshape(1000, 25, 14),
                f["action"][:].reshape(1000, 25)[:, :24],
                f["episode_idx"][:].reshape(1000, 25)[:, 0],
            )

    c, actions, ids = read(coupled)
    q, other, qids = read(replay)
    np.testing.assert_array_equal(ids, qids)
    np.testing.assert_array_equal(c[:, :, :13], q[:, :, :13])
    np.testing.assert_array_equal(actions, other)
    np.testing.assert_array_equal(q[:, 1:, dino.LAMP], np.roll(actions, 1, axis=0))
    lookup = {e: i for i, e in enumerate(ids)}
    rows = np.asarray([lookup[e] for e in episode])
    if not np.isfinite(actions[rows, step]).all():
        raise ValueError("invalid calibration actions")
    pre = torch.from_numpy(c[rows, step].copy())
    actual = c[rows, step + 1].copy()
    env = bank.environment(True)
    branches = torch.stack(
        [env._advance(pre, torch.full((len(pre),), action)) for action in (1.0, 0.0)], 1
    )
    np.testing.assert_array_equal(
        branches[..., dino.HEARTS], pre[:, dino.HEARTS, None].expand(-1, 2)
    )
    np.testing.assert_allclose(
        branches[:, 0, dino.DINO_Y] - branches[:, 1, dino.DINO_Y], truth, rtol=0, atol=1e-7
    )
    np.testing.assert_allclose(
        branches[np.arange(len(pre)), 1 - actions[rows, step].astype(int), :13],
        actual[:, :13],
        rtol=0,
        atol=1e-6,
    )
    actual[:, dino.LAMP] = 0
    branches[:, :, dino.LAMP] = 0
    return (
        {"episode": episode, "step": step, "truth": truth, "ceiling": pre[:, dino.CEILING].numpy()},
        actual,
        branches,
    )


def heights(head, z):
    return head.predict(z.reshape(-1, z.shape[-1]).astype(np.float64)).reshape(z.shape[:-1])


def calibrate(roller, head, ordinary_r2, inputs):
    """Apply the frozen ordinary, successor and minimum press-effect gates."""
    labels, actual, branches = inputs
    truth = labels["truth"]
    active = np.abs(truth) > 1e-6
    if (int(active.sum()), int((~active).sum())) != (187, 502):
        raise ValueError("invalid calibration active counts")
    successor = heights(head, roller.encode(actual))
    y = heights(head, roller.encode(branches))
    diff = y[:, 0] - y[:, 1]
    fixed = {}
    for cap in CAPS:
        use = np.isclose(labels["ceiling"], cap, rtol=0, atol=1e-6)
        aa, ii = use & active, use & ~active
        if not aa.any() or not ii.any():
            raise ValueError("missing calibration ceiling cases")
        fixed[str(cap)] = {
            "active": int(aa.sum()),
            "ignored": int(ii.sum()),
            "contrast": float((diff[aa].mean() - diff[ii].mean()) / truth[aa].mean()),
            "active_abs_error_p95": float(np.percentile(abs(diff[aa] - truth[aa]), 95)),
            "ignored_abs_p95": float(np.percentile(abs(diff[ii]), 95)),
            "ignored_mean": float(diff[ii].mean()),
        }
    gate = {
        "ordinary_r2": float(ordinary_r2),
        "successor_r2": float(r2_score(actual[:, dino.DINO_Y], successor)),
        "fixed": fixed,
        "natural": fixed,
        "min_fixed": min(v["contrast"] for v in fixed.values()),
    }
    if not np.isfinite([gate["ordinary_r2"], gate["successor_r2"], gate["min_fixed"]]).all():
        raise ValueError("nonfinite calibration")
    gate["eligible"] = min(gate["ordinary_r2"], gate["successor_r2"], gate["min_fixed"]) >= 0.5
    arrays = {
        **labels,
        "successor": successor,
        "successor_truth": actual[:, dino.DINO_Y],
        "fixed": diff,
        "natural": diff,
    }
    return gate, arrays


def prepare(run_dir, checkpoint, data_root):
    """Fit the frozen height probe and verify its sampled windows and frames."""
    import hashlib

    from omegaconf import OmegaConf
    from sklearn.metrics import r2_score

    from insight.metrics import probes
    from insight.metrics.decision import WINDOW_HASH
    from insight.metrics.dino_readout import extract_windows
    from insight.metrics.suite import _frames, _split

    run_dir, checkpoint, data_root = map(Path, (run_dir, checkpoint, data_root))
    files = [data_root / "datasets" / f"{name}_off.h5" for name in ("fit", "held")]
    if tuple(map(digest, files)) != DATA_HASHES:
        raise ValueError("incorrect readout inputs")
    cfg = OmegaConf.load(run_dir / "config.yaml")
    kwargs = cfg.data.frames.kwargs
    if cfg.run != run_dir.name or checkpoint.parent != run_dir:
        raise ValueError("checkpoint and configuration identity mismatch")
    training_files = (cfg.data.dataset.name, cfg.data.split.val.name)
    if tuple(map(digest, training_files)) != (
        "7b60cecbde803d14721b1f423796706307e0d35471eb037b6fdbc686cb98e5e8",
        "96254aec39070267efdaeb66e8233d3105d41d185da0943cc512f11b2c33d22c",
    ):
        raise ValueError("incorrect training normalization inputs")
    if (
        kwargs.lamp is not None
        or cfg.wm.history_size != 3
        or cfg.data.frames.size != 112
        or cfg.data.frames.get("nuisance")
        or kwargs.get("decoy")
        or not np.allclose(kwargs.ceiling_levels, CAPS)
    ):
        raise ValueError("checkpoint does not use the registered capped lamp-off configuration")
    cfg.data.dataset.cache_dir = str(data_root)
    lat, _, roller = extract_windows(
        cfg,
        run_dir,
        checkpoint,
        files,
        device="cpu",
        batch_size=8,
        roller_batch=8,
        embedding="projector",
        windows_sha256=WINDOW_HASH,
    )
    n, j, mask = _frames(lat)
    tr, te = _split(mask, 20000, 5000, 0)
    target = lat.target.numpy()
    episode = lat.episode.numpy()
    is_train = lat.train.numpy()
    y = target[n, j, lat.target_names.index("dino_y")]
    fingerprint = hashlib.sha256()
    for value in (n, j, mask, tr, te, y, episode, is_train):
        a = np.ascontiguousarray(value)
        fingerprint.update(str(a.dtype).encode())
        fingerprint.update(str(a.shape).encode())
        fingerprint.update(a.tobytes())
    if (
        fingerprint.hexdigest()
        != "e3f26c4de60fdd6757982242885c434f211daef77272fef47f06b2dd4726d1e3"
        or (len(tr), len(te)) != (20000, 4000)
    ):
        raise ValueError("readout sample differs from registered cases")
    x = lat.z.numpy()[n, j].astype(np.float64)
    head = probes.fit_probe("linear", x[tr], y[tr], seed=0)
    return roller, head, float(r2_score(y[te], head.predict(x[te]))), files


def frozen_head(features, receipt, *, weights, config, receipt_sha256):
    """Fit the registered height readout from a verified feature export."""
    import json

    from insight.metrics import probes
    from insight.metrics.decision import WINDOW_HASH

    features, receipt = map(Path, (features, receipt))
    if digest(receipt) != receipt_sha256:
        raise ValueError("feature receipt checksum mismatch")
    meta = json.loads(receipt.read_text())
    if (
        meta["weight_sha256"] != weights
        or meta["config_sha256"] != config
        or (meta["fit_sha256"], meta["held_sha256"]) != DATA_HASHES
        or meta["window_sha256"] != WINDOW_HASH
        or meta["sample_sha256"]
        != "e3f26c4de60fdd6757982242885c434f211daef77272fef47f06b2dd4726d1e3"
        or digest(features) != meta["features_sha256"]
    ):
        raise ValueError("feature export identity mismatch")
    with np.load(features, allow_pickle=False) as raw:
        x = raw["projector"].reshape(-1, 192).astype(np.float64)
        y = raw["state"].reshape(-1, raw["state"].shape[-1])[:, dino.DINO_Y]
        use = np.repeat(raw["train"], 4)
    if (len(x), len(y), len(use), int(use.sum()), int((~use).sum())) != (
        24000,
        24000,
        24000,
        20000,
        4000,
    ):
        raise ValueError("invalid feature export sample")
    head = probes.fit_probe("linear", x[use], y[use], seed=0)
    return head, float(r2_score(y[~use], head.predict(x[~use])))
