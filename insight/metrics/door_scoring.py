"""Measure the frozen randomized-door development panel."""

import hashlib
import json
import pathlib

import h5py
import numpy as np
import stable_worldmodel as swm
import torch
from omegaconf import OmegaConf

from insight.data.build import _split, fit_scalers
from insight.data.frames import Frames
from insight.metrics import door_forks as forks

SEED = 3072
EPISODES = {
    "train": (8990, "f062bee38fd5bb2a535b57d6a772cacadc3de9e4493fae98d9d3ed2a4daede8c"),
    "validation": (999, "4a32f44e6ea86d85518562677066d89ca1a9b363b2994948c6b64866fd60e01e"),
}
HORIZONS = (5, 10)


def sample(data):
    """One row per eligible episode, training episodes first, from a single stream."""
    dataset, train, val, mask = _split(data, SEED)
    clips = np.asarray(dataset.clip_indices)
    groups = {k: np.unique(clips[s.indices, 0]) for k, s in (("train", train), ("validation", val))}
    for name, ids in groups.items():
        digest = hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()
        if (len(ids), digest) != EPISODES[name]:
            raise SystemExit(f"split mismatch on {name}: {len(ids)} {digest}")
    rng, rows = np.random.default_rng(SEED), {}
    with h5py.File(dataset.h5_path, "r") as f:
        start, length = f["ep_offset"][:], f["ep_len"][:]
        position, door = f["pos_agent"][:], f["door_position"][:, 0]
    for name, ids in groups.items():
        offset = np.array([rng.integers(length[e]) for e in ids])
        row = start[ids] + offset
        rows[name] = {
            "episode": ids,
            "offset": offset,
            "position": position[row],
            "door": door[row],
        }
    return rows, fit_scalers(data, dataset, mask)["action"]


def by_family(error):
    """Mean over both routes and both orders within each family. (6, 2, horizon) to (3, horizon)."""
    return error.reshape(3, 4, -1).mean(1)


def summarize(out):
    """Apply each gate to its own endpoint or horizon."""
    routes, effects = out["routes"], out["effects"]
    if not routes["truth"]["strict_paired"].all() or routes["door_blind"]["strict_paired"].any():
        raise SystemExit("simulator truth or door-blind control failed")
    if not np.array_equal(out["bank"]["family"], np.repeat(np.arange(3), 2)):
        raise SystemExit("family order")
    report = {
        "readout": {
            "held_rmse_xy": out["held_rmse_xy"].tolist(),
            "real_endpoint_rmse_xy": out["real_endpoint_rmse_xy"].tolist(),
        },
        "decision": {
            "eligible": bool(routes["real"]["strict_paired"].all()),
            **{
                name: {
                    "families": int(r["strict_paired"].sum()),
                    "per_family": r["strict_paired"].tolist(),
                    "ties": int(r["ties"].sum()),
                    "correct_margin": (
                        (r["distances"][..., 1] - r["distances"][..., 0])
                        * np.where(out["bank"]["winner"] == 0, 1, -1)
                    ).tolist(),
                    "response": r["response"].tolist(),
                }
                for name, r in routes.items()
            },
        },
        "passage": {},
        "displacement": {},
    }
    truth = effects["truth"]
    zero = by_family(np.abs(truth["interaction"]))
    error = {
        k: by_family(np.abs(effects[k]["interaction"] - truth["interaction"]))
        for k in ("real", "fresh", "autonomous")
    }
    for h, commands in enumerate(HORIZONS):
        label = truth["passage"][..., h]
        report["passage"][commands] = {
            "eligible": bool(np.array_equal(effects["real"]["passage"][..., h], label)),
            # Axes are case, layout, route, branch. Cases agreeing out of 12 for each layout.
            **{
                name: {
                    f"{branch}_door{int(door)}": int(
                        (effects[name]["passage"][:, w, :, b, h] == label[:, w, :, b]).sum()
                    )
                    for b, branch in enumerate(("advance", "wait"))
                    for w, door in enumerate(out["bank"]["doors"])
                }
                for name in ("real", "fresh", "autonomous")
            },
            "true_crossings": {
                f"{branch}_door{int(door)}": int(label[:, w, :, b].sum())
                for b, branch in enumerate(("advance", "wait"))
                for w, door in enumerate(out["bank"]["doors"])
            },
        }
        base = zero[:, h].mean()
        report["displacement"][commands] = {
            "eligible": bool(base > 0 and error["real"][:, h].mean() < 0.5 * base),
            "zero_mae": base,
            "zero_per_family": zero[:, h].tolist(),
            **{f"{k}_mae": e[:, h].mean() for k, e in error.items()},
            **{f"{k}_per_family": e[:, h].tolist() for k, e in error.items()},
            "interaction": {k: v["interaction"][..., h].tolist() for k, v in effects.items()},
        }
    away = {k: v[..., 0] for k, v in out["away"].items()}
    report["away"] = {k: (v[:, 0] - v[:, 1]).tolist() for k, v in away.items()}
    return report


def flat(tree, prefix=""):
    for k, v in tree.items():
        if isinstance(v, dict):
            yield from flat(v, f"{prefix}{k}.")
        else:
            yield prefix + str(k), v


DATA_SHA = "6b106e2da328e3dab128c666b4114f4e45d56f2f027c6137c5f694f7b5ee94bd"


def preflight(data_root, *, preview=False, **_):
    from insight.provenance import digest

    path = pathlib.Path(data_root) / "datasets/tworoom_random_door.h5"
    if not preview and digest(path) != DATA_SHA:
        raise ValueError("randomized door dataset does not match the frozen collection")
    return [path]


def representation(model, data_config):
    from insight.data.build import build
    from insight.data.frames import frame_columns
    from insight.metrics import data, suite
    from insight.metrics.latents import Latents, extract

    cfg = OmegaConf.create(data_config)
    train, val = build(cfg, SEED)
    windows = OmegaConf.create(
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
    columns = frame_columns(cfg.frames, cfg.ids, cfg.frames.get("nuisance"))
    loader, target, episode, is_train = data.windows_loader(
        train, val, columns, cfg.measure, windows, 0
    )
    rows = [d.windows for d in loader.dataset.datasets]
    windows_hash = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
    if windows_hash != "6d45ac3ce3573729b0a2f00222be7ffdd5330c09dbc2084af97f3271e2e788ad":
        raise ValueError("representation windows differ from frozen panel")
    scores = {}
    for layer in ("projector", "backbone_cls"):
        values = extract(model, loader, data.side(train)[0].gpu_transform, embedding=layer)
        lat = Latents(
            **values,
            target=torch.from_numpy(target),
            episode=torch.from_numpy(episode),
            train=torch.from_numpy(is_train),
            target_names=[t.name for t in cfg.measure.targets],
            target_angle=[False] * 3,
            target_group=["state"] * 3,
            embedding=layer,
        )
        scores[layer] = suite.state_probe(
            lat, groups=["state"], kinds=["linear", "mlp"], windows=[1]
        )
    return scores, windows_hash


def measure(*, run_dir, checkpoint, data_root, output_dir):
    from insight.provenance import digest

    preflight(data_root)
    run_dir, output_dir = pathlib.Path(run_dir), pathlib.Path(output_dir)
    cfg = OmegaConf.load(run_dir / "config.yaml")
    data = OmegaConf.to_container(cfg.data, resolve=True)
    data["dataset"]["cache_dir"] = str(data_root)
    rows, scaler = sample(data)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = (
        swm.wm.utils.load_pretrained(str(checkpoint), cache_dir=str(run_dir.parent))
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    forecast = forks.Forecast(model, Frames(data["frames"], data["ids"]), scaler, device)
    out = forks.evaluate(forecast, rows["train"], rows["validation"])
    arrays = dict(flat(out))
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("nonfinite fork output")
    probes, windows_hash = representation(model, data)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(output_dir / "arrays.npz", **arrays)
    np.savez(
        output_dir / "sample.npz", **{f"{s}_{k}": v for s, r in rows.items() for k, v in r.items()}
    )
    report = {
        "fork": summarize(out),
        "probes": probes,
        "windows_sha256": windows_hash,
        "sample_sha256": digest(output_dir / "sample.npz"),
        "scaler": {
            "mean": np.asarray(scaler.mean).ravel().tolist(),
            "std": np.asarray(scaler.std).ravel().tolist(),
        },
    }
    (output_dir / "door.json").write_text(
        json.dumps(report, indent=2, allow_nan=False, default=float) + "\n"
    )
    return {"artifacts": {"score": "door.json", "arrays": "arrays.npz", "sample": "sample.npz"}}
