"""Measure the registered E3 lamp-off backbone height predictions."""

import hashlib

import h5py
import numpy as np
from omegaconf import OmegaConf

from insight.envs import dino
from insight.metrics import data, probes
from insight.metrics.dino_readout import extract_windows
from insight.metrics.suite import _frames, _split
from insight.provenance import digest


def measure(
    *, run_dir, checkpoint, data_root, output_dir, inputs, identities, windows_sha256, device="cuda"
):
    cfg = OmegaConf.load(run_dir / "config.yaml")
    display = cfg.data.frames.kwargs.lamp
    if display not in inputs:
        raise ValueError(f"unsupported training display: {display}")
    files = [data_root / "datasets" / f"{side}_{display}.h5" for side in ("fit", "held")]
    for side, path in zip(("fit", "held"), files, strict=True):
        if digest(path) != inputs[display][side]:
            raise ValueError(f"incorrect {side} data: {path}")
    cfg.data.dataset.cache_dir = str(data_root)
    lat, loader, _ = extract_windows(
        cfg,
        run_dir,
        checkpoint,
        files,
        device=device,
        batch_size=64,
        roller_batch=32,
        embedding="backbone_cls",
        windows_sha256=windows_sha256,
    )
    sampled = [ds.windows for ds in loader.dataset.datasets]
    n, t, side = _frames(lat)
    tr, te = _split(side, 20000, 5000, 0)
    x = lat.z.numpy()[n, t].astype(np.float64)
    y = lat.target.numpy()[n, t, lat.target_names.index("dino_y")]
    head = probes.fit_probe("linear", x[tr], y[tr], seed=0)
    for i, (split, selected) in enumerate((("fit", tr), ("held", te))):
        dataset = loader.dataset.datasets[i]
        windows = n[selected] - (len(sampled[0]) if i else 0)
        if not np.all((0 <= windows) & (windows < len(dataset))):
            raise ValueError("invalid window indices")
        rows = data.window_rows(dataset.ds, dataset.windows, 4)[windows, t[selected]]
        with h5py.File(files[i]) as h5:
            episodes = h5["episode_idx"][:][rows]
            offsets = h5["ep_offset"][:]
            ids = h5["episode_idx"][offsets]
            offset_by_id = dict(zip(ids, offsets, strict=True))
            steps = rows - np.asarray([offset_by_id[e] for e in episodes])
            if not np.array_equal(h5["state"][:][rows, dino.DINO_Y], y[selected]):
                raise ValueError("height targets differ from source rows")
        fingerprint = hashlib.sha256()
        for values in (episodes, steps, y[selected], windows, t[selected]):
            fingerprint.update(np.ascontiguousarray(values).tobytes())
        if fingerprint.hexdigest() != identities[split]:
            raise ValueError(f"{split} cases differ from registration")
        if split == "held":
            output_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                output_dir / "predictions.npz",
                episode=episodes,
                step=steps,
                label=y[te],
                predicted=head.predict(x[te]),
                window=windows,
                frame=t[te],
            )
    return {
        "artifacts": {"predictions": "predictions.npz"},
        "display": "off",
        "inputs": {side: digest(path) for side, path in zip(("fit", "held"), files, strict=True)},
    }


def preflight(data_root, *, inputs, preview=False, **_):
    """Verify every native-display development file used by this result."""
    if preview:
        return [
            data_root / "datasets" / f"{side}_{display}.h5"
            for display, checksums in inputs.items()
            for side in checksums
        ]
    for display, checksums in inputs.items():
        for side, expected in checksums.items():
            path = data_root / "datasets" / f"{side}_{display}.h5"
            if digest(path) != expected:
                raise ValueError(f"incorrect development input: {path}")
