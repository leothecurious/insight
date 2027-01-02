"""Shared lamp-off Dino window extraction for development readouts."""

import hashlib
import json

import stable_worldmodel as swm
import torch
from omegaconf import OmegaConf

from insight.data.build import build
from insight.data.frames import frame_columns
from insight.metrics import data, reversals
from insight.metrics.latents import Latents, extract


def extract_windows(
    cfg,
    run_dir,
    checkpoint,
    files,
    *,
    device,
    batch_size,
    roller_batch,
    embedding,
    windows_sha256,
    input_lamp=None,
):
    frames = OmegaConf.to_container(cfg.data.frames, resolve=True)
    if input_lamp is not None:
        frames["kwargs"]["lamp"] = input_lamp
    train, val = build(cfg.data, cfg.seed, [str(path) for path in files], file_frames=frames)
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
            "batch_size": batch_size,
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
        model,
        ds.gpu_transform,
        ds.transform,
        OmegaConf.to_container(cfg.data.ids),
        device,
        roller_batch,
    ).for_condition("off")
    features = extract(model, loader, roller.transform, window.precision, embedding=embedding)
    names = [target.name for target in cfg.data.measure.targets]
    lat = Latents(
        **features,
        target=torch.from_numpy(target),
        episode=torch.from_numpy(episode),
        train=torch.from_numpy(is_train),
        target_names=names,
        target_angle=[False] * len(names),
        target_group=[None] * len(names),
        embedding=embedding,
    )
    return lat, loader, roller
