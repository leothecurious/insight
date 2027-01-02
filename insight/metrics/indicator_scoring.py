"""Matched randomized-door indicator readouts on the registered episode windows."""

import hashlib
import json
from pathlib import Path

import numpy as np
import stable_worldmodel as swm
from omegaconf import OmegaConf
from sklearn.metrics import r2_score

from insight.data.build import build
from insight.data.frames import frame_columns
from insight.metrics import data
from insight.metrics.latents import extract
from insight.metrics.probes import fit_probe
from insight.provenance import digest

DATA_SHA = "6b106e2da328e3dab128c666b4114f4e45d56f2f027c6137c5f694f7b5ee94bd"
WINDOWS_SHA = {
    3072: "6d45ac3ce3573729b0a2f00222be7ffdd5330c09dbc2084af97f3271e2e788ad",
    1: "307d1af6ff66a5a2abc5e5cc6ffa9df9cc9d81eb07b0c75fe63f83fea25ce5f9",
}


def preflight(data_root, *, preview=False):
    path = Path(data_root) / "datasets/tworoom_random_door.h5"
    if preview:
        return [path]
    if digest(path) != DATA_SHA:
        raise ValueError("incorrect randomized-door dataset")


class HashedTransform:
    def __init__(self, transform):
        self.transform = transform
        self.hash = hashlib.sha256()

    def to(self, device):
        self.transform.to(device)
        return self

    def __call__(self, batch):
        result = self.transform(batch)
        self.hash.update(result["pixels"].detach().cpu().contiguous().numpy().tobytes())
        return result


def score(features, target, action, valid, train):
    n, t = np.nonzero(valid)
    side = train[n]
    if not side.any() or (~side).sum() < 2:
        raise ValueError("empty episode split")
    x = features[n, t]
    physical = {}
    for j, name in enumerate(("agent_x", "agent_y", "door_center")):
        y = target[n, t, j]
        physical[name] = {}
        for kind in ("linear", "mlp"):
            pred = fit_probe(kind, x[side], y[side]).predict(x[~side])
            physical[name][kind] = float(r2_score(y[~side], pred, force_finite=False))
    n, t = np.nonzero(valid[:, 1:])
    t += 1
    side = train[n]
    x, y = features[n, t], action[n, t - 1].astype(np.float64)
    if y.shape[1] != 10 or not np.isfinite(y).all():
        raise ValueError("expected ten finite preceding command coordinates")
    pred = fit_probe("linear", x[side], y[side]).predict(x[~side])
    permutation = np.random.default_rng(0).permutation(side.sum())
    null = fit_probe("linear", x[side], y[side][permutation]).predict(x[~side])
    commands = []
    for j in range(10):
        commands.append(
            {
                "steps_back": 5 - j // 2,
                "axis": "xy"[j % 2],
                "linear": float(r2_score(y[~side, j], pred[:, j], force_finite=False)),
                "shuffled": float(r2_score(y[~side, j], null[:, j], force_finite=False)),
            }
        )
    values = [v for item in physical.values() for v in item.values()]
    values += [v for item in commands for v in (item["linear"], item["shuffled"])]
    if not np.isfinite(values).all():
        raise ValueError("nonfinite readout")
    return {"physical": physical, "commands": commands}


def measure(*, run_dir, checkpoint, data_root, output_dir, device="cuda"):
    preflight(data_root)
    cfg = OmegaConf.load(Path(run_dir) / "config.yaml")
    native = cfg.data.frames.command_indicator
    if native not in ("coupled", "replay") or cfg.seed not in WINDOWS_SHA:
        raise ValueError("unexpected indicator fit")
    cfg.data.dataset.cache_dir = str(data_root)
    window = OmegaConf.create(
        {
            "frames": 33,
            "min_frames": 4,
            "n_train": 800,
            "n_val": 200,
            "start": "episode_start",
            "precision": "fp32",
            "rollout": False,
            "shuffled": True,
            "batch_size": 16,
            "num_workers": 0,
        }
    )
    model = (
        swm.wm.utils.load_pretrained(str(checkpoint), cache_dir=str(Path(run_dir).parent.parent))
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    result = {"native": native, "displays": {}}
    identity = None
    for display in ("native", "blank"):
        cfg.data.frames.command_indicator = native if display == "native" else "off"
        train, val = build(cfg.data, cfg.seed)
        columns = frame_columns(cfg.data.frames, cfg.data.ids, cfg.data.frames.get("nuisance"))
        loader, target, episodes, split = data.windows_loader(
            train, val, columns, cfg.data.measure, window, 0
        )
        windows = [ds.windows for ds in loader.dataset.datasets]
        if hashlib.sha256(json.dumps(windows).encode()).hexdigest() != WINDOWS_SHA[cfg.seed]:
            raise ValueError("window sampling differs from registration")
        data.split_identity(loader, cfg.data.ids.episode)
        for layer in ("projector", "backbone_cls"):
            transform = HashedTransform(data.side(train)[0].gpu_transform)
            out = extract(model, loader, transform, embedding=layer)
            fingerprint = hashlib.sha256()
            for a in (target, episodes, split, out["action"].numpy(), out["valid"].numpy()):
                fingerprint.update(np.ascontiguousarray(a).tobytes())
            fingerprint = fingerprint.hexdigest()
            if identity is not None and identity != fingerprint:
                raise ValueError("unaligned windows or labels")
            identity = fingerprint
            value = score(
                out["z"].numpy(), target, out["action"].numpy(), out["valid"].numpy(), split
            )
            value["pixels_sha256"] = transform.hash.hexdigest()
            result["displays"].setdefault(display, {})[layer] = value
    result["rows_sha256"] = identity
    path = Path(output_dir) / "indicator.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return {"artifacts": {"score": path.name}}
