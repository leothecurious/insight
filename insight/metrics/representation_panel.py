"""Measure the principal Dino panel on its fixed, lamp-off development frames."""

import hashlib
import json
from pathlib import Path

import numpy as np
import stable_worldmodel as swm
import torch
from omegaconf import OmegaConf

from insight.data.build import build
from insight.data.frames import frame_columns
from insight.metrics import data
from insight.metrics.latents import Latents
from insight.metrics.representation_probe import representation_probe
from insight.metrics.reversals import Roller
from insight.metrics.suite import rank_spectrum
from insight.provenance import digest

FIT_SHA = "9800daf990d97efaec82373bdcb52ef105264e94699c829f51216bd8e66471e1"
HELD_SHA = "96254aec39070267efdaeb66e8233d3105d41d185da0943cc512f11b2c33d22c"
TARGETS = [("dino_height", 1), ("cactus_position", 3), ("hearts", 5), ("ceiling_height", 12), ("cloud_height", 6)]  # fmt: skip
LAYERS = ("backbone_cls", "projector")


def preflight(data_root, *, preview=False, **_):
    files = [Path(data_root) / "datasets" / name for name in ("dino_probe_capped.h5", "val_off.h5")]
    if not preview and tuple(map(digest, files)) != (FIT_SHA, HELD_SHA):
        raise ValueError("principal panel inputs differ")
    return files


def windows(cfg, files):
    cfg = cfg.copy()
    cfg.dataset.name, cfg.split.val.name = map(str, files)
    cfg.dataset.cache_dir = str(files[0].parent)
    cfg.measure = OmegaConf.create(
        {
            "columns": [{"column": "state", "dim": 14}],
            "targets": [{"name": n, "column": "state", "index": i} for n, i in TARGETS],
        }
    )
    train, val = build(cfg, 0, list(map(str, files)))
    fit_ds, fit_eps = data.side(train)
    val_ds, val_eps = data.side(val)
    sample = lambda ds, eps, n, seed: data.sample_windows(ds, eps, 4, 4, "any_start", n, seed)
    held = sample(val_ds, val_eps, 1000, 0)
    fit = sample(fit_ds, fit_eps, 5000, 0)
    unused = np.setdiff1d(val_eps, [w[0] for w in held])
    topup = sample(val_ds, unused, 5000 - len(fit), 1)
    if (len(fit), len(topup), len(held)) != (3464, 1536, 1000):
        raise ValueError("principal panel episode counts differ")
    parts = [(fit_ds, fit), (val_ds, topup), (val_ds, held)]
    rng = np.random.default_rng(0)
    first, second = np.arange(len(fit)), np.arange(len(fit), 5000)
    n_first = round(1000 * len(first) / 5000)
    validation = np.concatenate(
        [
            rng.choice(first, n_first, replace=False),
            rng.choice(second, 1000 - n_first, replace=False),
        ]
    )
    fitting = np.setdiff1d(np.arange(5000), validation)
    slots = np.arange(5000)
    np.random.default_rng(0).shuffle(slots)
    order = np.empty(5000, dtype=int)
    order[slots[:1000]] = rng.permutation(validation)
    order[np.setdiff1d(np.arange(5000), slots[:1000])] = rng.permutation(fitting)
    order = np.concatenate([order, np.arange(5000, 6000)])
    columns = frame_columns(cfg.frames, cfg.ids, cfg.frames.get("nuisance"))
    sets = [data.Windows(ds, ws, 4, ["action", *columns]) for ds, ws in parts]
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(torch.utils.data.ConcatDataset(sets), order.tolist()),
        batch_size=4,
        num_workers=0,
    )
    rows = [data.window_rows(ds, ws, 4) for ds, ws in parts]
    state = np.concatenate(
        [np.asarray(ds.get_col_data("state"))[r] for (ds, _), r in zip(parts, rows, strict=True)]
    )[order]
    episode = np.concatenate(
        [
            np.asarray(ds.get_col_data("episode_idx"))[r]
            for (ds, _), r in zip(parts, rows, strict=True)
        ]
    )[order].reshape(6000, 4)
    step = np.concatenate(
        [np.asarray(ds.get_col_data("step_idx"))[r] for (ds, _), r in zip(parts, rows, strict=True)]
    )[order].reshape(6000, 4)
    if (
        not np.all(episode == episode[:, :1])
        or len(np.unique(episode[:, 0])) != 6000
        or not np.all(np.diff(step, axis=1) == 1)
        or not np.all(state[..., 13] == 0)
    ):
        raise ValueError("panel windows are not distinct consecutive lamp-off episodes")
    labels = state[..., [i for _, i in TARGETS]].astype(np.float32)
    if not np.isfinite(labels).all():
        raise ValueError("non-finite panel targets")
    for array, expected in (
        (
            state.astype(np.float32),
            "e5f364acf293b0e60da1f4703768e907d1ad0b13cfebc37f6ffbe62e91349c2e",
        ),
        (
            np.concatenate(rows)[order].astype(np.int64),
            "7de784f3d70728d0fbc3557d5e07fc8a68ea239348dba29f692a6bc298283c39",
        ),
    ):
        array = np.ascontiguousarray(array)
        check = hashlib.sha256()
        check.update(f"{array.dtype}|{array.shape}".encode())
        check.update(array.tobytes())
        if check.hexdigest() != expected:
            raise ValueError("principal panel rows differ from the recorded protocol")
    identity = hashlib.sha256()
    for a in (episode, step, state):
        a = np.ascontiguousarray(a)
        identity.update(f"{a.dtype}|{a.shape}".encode())
        identity.update(a.tobytes())
    return loader, labels, episode[:, 0], identity.hexdigest(), data.side(train)[0]


def measure(*, run_dir, checkpoint, data_root, output_dir):
    run_dir, output_dir = Path(run_dir), Path(output_dir)
    files = preflight(data_root)
    cfg = OmegaConf.load(run_dir / "config.yaml")
    if cfg.data.frames.kwargs.lamp not in (None, "off") or "zscore_rows" in cfg.data:
        raise ValueError("panel requires lamp-off and ImageNet normalization")
    loader, labels, episode, identity, dataset = windows(cfg.data, files)
    model = (
        swm.wm.utils.load_pretrained(str(checkpoint), cache_dir=str(run_dir.parent))
        .cpu()
        .eval()
        .requires_grad_(False)
    )
    roller = Roller(
        model,
        dataset.gpu_transform,
        dataset.transform,
        OmegaConf.to_container(cfg.data.ids),
        "cpu",
        4,
    ).for_condition("off")
    features = {name: [] for name in LAYERS}
    pixels_hash = hashlib.sha256()
    with torch.inference_mode():
        for batch in loader:
            pixels = roller.transform(batch)["pixels"]
            pixels_hash.update(pixels.float().numpy().tobytes())
            captured = []
            with model.projector.register_forward_pre_hook(
                lambda _m, x, store=captured: store.append(x[0])
            ):
                z = model.encode({"pixels": pixels})["emb"]
            features["backbone_cls"].append(
                captured[0].unflatten(0, pixels.shape[:2]).float().numpy()
            )
            features["projector"].append(z.float().numpy())
    output = {"cases_sha256": identity, "pixels_sha256": pixels_hash.hexdigest(), "layers": {}}
    for layer, batches in features.items():
        lat = Latents(
            z=torch.from_numpy(np.concatenate(batches)),
            action=torch.zeros(6000, 4, 1),
            valid=torch.ones(6000, 4, dtype=torch.bool),
            target=torch.from_numpy(labels),
            episode=torch.from_numpy(episode),
            train=torch.arange(6000) < 5000,
            target_names=[n for n, _ in TARGETS],
            target_angle=[False] * 5,
            target_group=["state"] * 5,
            embedding=layer,
            provenance={"split_files": [FIT_SHA, HELD_SHA]},
        )
        result = representation_probe(
            lat, max_train=400000, validation_episodes=1000, passes=500, batch_size=256, seed=0
        )
        result["spread"] = rank_spectrum(lat, validation_only=True)
        if result["spread"]["n"] != 4000:
            raise ValueError("panel diversity frames differ")
        output["layers"][layer] = result
    path = output_dir / "panel.json"
    path.write_text(json.dumps(output, allow_nan=False) + "\n")
    return {"artifacts": {"panel": path.name}}
