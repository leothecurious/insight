"""Measure capped Dino's aligned five-feature development panel."""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import stable_worldmodel as swm
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from insight.data.build import build
from insight.data.frames import frame_columns
from insight.envs import dino
from insight.metrics import data, probes, reversals
from insight.metrics.reference_probe import _head
from insight.provenance import digest


def measure(*, run_dir, checkpoint, data_root, output_dir, random_cell, random_seed=1008):
    run_dir, data_root, output_dir = map(Path, (run_dir, data_root, output_dir))
    cfg = OmegaConf.load(run_dir / "config.yaml")
    if cfg.data.frames.kwargs.lamp not in (None, "off") or "zscore_rows" in cfg.data:
        raise ValueError("panel requires lamp-off and ImageNet normalization")
    files = [data_root / "datasets" / f"{name}_off.h5" for name in ("fit", "held")]
    preflight(data_root)
    cfg.data.dataset.cache_dir = str(data_root)
    cfg.data.dataset.name = str(files[0])
    cfg.data.split.val.name = str(files[1])
    train, val = build(cfg.data, cfg.seed, [str(path) for path in files])
    windows = OmegaConf.create(
        {
            "frames": 4,
            "min_frames": 4,
            "n_train": 5000,
            "n_val": 1000,
            "start": "any_start",
            "precision": "fp32",
            "shuffled": True,
            "rollout": False,
            "batch_size": 4,
            "num_workers": 0,
        }
    )
    columns = frame_columns(cfg.data.frames, cfg.data.ids, cfg.data.frames.get("nuisance"))
    loader, targets, episodes, split = data.windows_loader(
        train, val, columns, cfg.data.measure, windows, 0
    )
    sets = loader.dataset.datasets
    sampled = [dataset.windows for dataset in sets]
    if (
        hashlib.sha256(json.dumps(sampled).encode()).hexdigest()
        != "1e2a660ee0da6d4f51cadee90ea0fcc62c8e18a59e5875aace0bd9a5e5246d70"
    ):
        raise ValueError("panel windows differ from reference")
    n, t = np.repeat(np.arange(6000), 4), np.tile(np.arange(4), 6000)
    side = split[n]
    names = [target.name for target in cfg.data.measure.targets]
    values = (
        n,
        t,
        side,
        np.flatnonzero(side),
        np.flatnonzero(~side),
        targets[n, t, names.index("dino_y")],
        episodes,
        split,
    )
    sample = hashlib.sha256()
    for value in values:
        array = np.ascontiguousarray(value)
        sample.update(str(array.dtype).encode())
        sample.update(str(array.shape).encode())
        sample.update(array.tobytes())
    if sample.hexdigest() != "e3f26c4de60fdd6757982242885c434f211daef77272fef47f06b2dd4726d1e3":
        raise ValueError("panel sample differs from reference")
    states, ids, steps = [], [], []
    for dataset, path in zip(sets, files, strict=True):
        rows = data.window_rows(dataset.ds, dataset.windows, 4)
        with h5py.File(path) as h5:
            state, ep = h5["state"][:][rows], h5["episode_idx"][:][rows]
            offsets = h5["ep_offset"][:]
            lookup = dict(zip(h5["episode_idx"][offsets], offsets, strict=True))
            step = rows - np.vectorize(lookup.__getitem__)(ep)
        states.append(state)
        ids.append(ep)
        steps.append(step)
    states, ids, steps = map(np.concatenate, (states, ids, steps))
    if not np.array_equal(
        states[:, :, dino.DINO_Y], targets[:, :, names.index("dino_y")]
    ) or not np.all(states[:, :, dino.CEILING] == states[:, :1, dino.CEILING]):
        raise ValueError("panel state rows are misaligned")
    labels = states[:, :, [dino.DINO_Y, dino.CACTUS_X, dino.CEILING, dino.CLOUD_H]].astype(
        np.float32
    )
    phase = states[:, :, [dino.CLOUD0, dino.CLOUD1, dino.CLOUD2]] * (2 * np.pi)
    labels = np.concatenate(
        (labels, np.stack((np.sin(phase), np.cos(phase)), axis=-1).reshape(*phase.shape[:2], 6)),
        axis=-1,
    )
    checkpoint = Path(checkpoint)
    if checkpoint.parent != run_dir:
        raise ValueError("checkpoint must belong to run")
    model = swm.wm.utils.load_pretrained(str(checkpoint), cache_dir=str(run_dir.parent))
    models = {"predictions": model}
    if run_dir.name == f"{random_cell}_1":
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(random_seed)
            models["random_predictions"] = instantiate(
                json.loads((run_dir / "config.json").read_text())
            )
    ds = data.side(train)[0]
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for artifact, model in models.items():
        model = model.cpu().eval().requires_grad_(False)
        roller = reversals.Roller(
            model, ds.gpu_transform, ds.transform, OmegaConf.to_container(cfg.data.ids), "cpu", 4
        ).for_condition("off")
        layers = {"backbone_cls": [], "projector": []}
        with torch.inference_mode():
            for batch in loader:
                pixels = roller.transform(batch)["pixels"]
                captured = []

                def capture(_module, args, sink=captured):
                    sink.append(args[0])

                with model.projector.register_forward_pre_hook(capture):
                    projected = model.encode({"pixels": pixels})["emb"]
                layers["backbone_cls"].append(
                    captured[0].unflatten(0, pixels.shape[:2]).float().numpy().copy()
                )
                layers["projector"].append(projected.float().numpy().copy())
        output = {"episode": ids[~split], "step": steps[~split], "labels": labels[~split]}
        for layer, batches in layers.items():
            z = np.concatenate(batches)
            fit = np.repeat(split, 4)
            flat, y = z.reshape(-1, z.shape[-1]), labels.reshape(-1, 10)
            output[layer + "_linear"] = probes.fit_probe("linear", flat[fit], y[fit]).predict(
                flat[~fit]
            )
            generator = torch.Generator().manual_seed(0)
            indices = torch.where(torch.from_numpy(split))[0]
            indices = indices[torch.randperm(len(indices), generator=generator)]
            used = len(indices) // 128 * 128
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(0)
                head = _head("residual_mlp", z.shape[-1], 10)
                optimizer = torch.optim.AdamW(head.parameters(), lr=0.003, weight_decay=0.001)
                for start in range(0, used, 128):
                    ix = indices[start : start + 128]
                    x = torch.from_numpy(z[ix]).float().flatten(0, 1)
                    target = torch.from_numpy(labels[ix]).float().flatten(0, 1)
                    optimizer.zero_grad(set_to_none=True)
                    (head(x) - target).square().mean().backward()
                    optimizer.step()
                head.eval()
                with torch.inference_mode():
                    output[layer + "_residual_mlp"] = head(
                        torch.from_numpy(z[~split]).float().reshape(-1, z.shape[-1])
                    ).numpy()
        filename = artifact + ".npz"
        np.savez_compressed(output_dir / filename, **output)
        artifacts[artifact] = filename
    return {
        "artifacts": artifacts,
        "random_seed": random_seed if len(models) > 1 else None,
        "model_config_sha256": digest(run_dir / "config.json"),
    }


def preflight(data_root, *, preview=False, **_):
    """Verify the panel's lamp-off development datasets."""
    files = [data_root / "datasets" / f"{name}_off.h5" for name in ("fit", "held")]
    expected = (
        "5c29977adcae67daaaacad937b75990d7c2e408425b408644402b87b7b937fef",
        "e7cad088f637faf09ee3ebb9b41ccd39e50c6af326b6c124b3b8506e7344e0a8",
    )
    if preview:
        return files
    if tuple(map(digest, files)) != expected:
        raise ValueError("incorrect panel development inputs")
