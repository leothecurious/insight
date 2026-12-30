"""Measure the registered E3 lamp-off backbone height predictions."""

import hashlib
import json

import h5py
import numpy as np
import stable_worldmodel as swm
import torch
from omegaconf import OmegaConf

from insight.data.build import build
from insight.data.frames import frame_columns
from insight.envs import dino
from insight.metrics import data, probes, reversals
from insight.metrics.latents import Latents, extract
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
    train, val = build(cfg.data, cfg.seed, [str(path) for path in files])
    window = OmegaConf.create(
        {
            "frames": 4,
            "min_frames": 4,
            "n_train": 5000,
            "n_val": 1000,
            "start": "any_start",
            "precision": "fp32",
            "shuffled": True,
            "rollout": False,
            "batch_size": 64,
            "num_workers": 0,
        }
    )
    columns = frame_columns(cfg.data.frames, cfg.data.ids, cfg.data.frames.get("nuisance"))
    loader, target, episode, is_train = data.windows_loader(
        train, val, columns, cfg.data.measure, window, 0
    )
    sampled = [ds.windows for ds in loader.dataset.datasets]
    if hashlib.sha256(json.dumps(sampled).encode()).hexdigest() != windows_sha256:
        raise ValueError("window sampling differs from registered cases")
    ds = data.side(train)[0]
    model = (
        swm.wm.utils.load_pretrained(
            f"{run_dir.name}/{checkpoint.name}", cache_dir=str(run_dir.parent.parent)
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    roller = reversals.Roller(
        model, ds.gpu_transform, ds.transform, OmegaConf.to_container(cfg.data.ids), device, 32
    ).for_condition("off")
    features = extract(model, loader, roller.transform, window.precision, embedding="backbone_cls")
    lat = Latents(
        **features,
        target=torch.from_numpy(target),
        episode=torch.from_numpy(episode),
        train=torch.from_numpy(is_train),
        target_names=[t.name for t in cfg.data.measure.targets],
        target_angle=[False] * len(cfg.data.measure.targets),
        target_group=[None] * len(cfg.data.measure.targets),
        embedding="backbone_cls",
    )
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
        rows = data.window_rows(dataset.ds, dataset.windows, window.frames)[windows, t[selected]]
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


def preflight(data_root, *, inputs, **_):
    """Verify every native-display development file used by this result."""
    for display, checksums in inputs.items():
        for side, expected in checksums.items():
            path = data_root / "datasets" / f"{side}_{display}.h5"
            if digest(path) != expected:
                raise ValueError(f"incorrect development input: {path}")
