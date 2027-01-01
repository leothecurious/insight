"""Matched camera screen readouts on capped development episodes."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from sklearn.metrics import r2_score
from stable_pretraining.data import dataset_stats, gpu_transforms
from stable_worldmodel.wm.utils import load_pretrained

from insight.data.frames import Frames
from insight.metrics.probes import fit_probe
from insight.metrics.tag_motion import BATCH_SIZE, LAYERS, check, read_split
from insight.provenance import digest


def preflight(data_root, *, preview=False, **_):
    files = {
        "dino_probe.h5": "9800daf990d97efaec82373bdcb52ef105264e94699c829f51216bd8e66471e1",
        "dino_val.h5": "96254aec39070267efdaeb66e8233d3105d41d185da0943cc512f11b2c33d22c",
    }
    paths = [Path(data_root) / "datasets" / name for name in files]
    if preview:
        return paths
    for path, expected in zip(paths, files.values(), strict=True):
        check(digest(path) == expected, f"incorrect development dataset: {path.name}")


@torch.inference_mode()
def extract(model, renderer, batch):
    normalize = gpu_transforms.GPUNormalize(
        **dataset_stats.ImageNet, source="pixels", target="pixels"
    )
    outputs = {layer: [] for layer in LAYERS}
    pixels_hash = hashlib.sha256()
    for start in range(0, len(batch["state"]), BATCH_SIZE):
        rows = {key: value[start : start + BATCH_SIZE] for key, value in batch.items()}
        frames = renderer.draw(rows)
        pixels_hash.update(frames.numpy().tobytes())
        pixels = normalize({"pixels": frames.permute(0, 1, 4, 2, 3).float().div_(255)})["pixels"]
        captured = {}

        def capture(_module, args, captured=captured, shape=pixels.shape[:2]):
            captured["backbone_cls"] = args[0].unflatten(0, shape)

        with model.projector.register_forward_pre_hook(capture):
            captured["projector"] = model.encode({"pixels": pixels})["emb"]
        for layer in LAYERS:
            outputs[layer].append(captured[layer].flatten(0, 1).numpy())
    return {k: np.concatenate(v) for k, v in outputs.items()}, pixels_hash.hexdigest()


def measure(*, run_dir, checkpoint, data_root, output_dir):
    run_dir, checkpoint, data_root, output_dir = map(
        Path, (run_dir, checkpoint, data_root, output_dir)
    )
    preflight(data_root)
    config = OmegaConf.to_container(OmegaConf.load(run_dir / "config.yaml"), resolve=True)
    data = config["data"]
    data["dataset"]["cache_dir"] = str(data_root)
    spec = data["frames"]
    check(spec["env"] == "Dino" and spec["size"] == 112, "unexpected camera geometry")
    camera = spec["nuisance"]["camera"]
    rate = camera["rate"]
    steady = spec.get("steady_difference")
    arm = "still" if rate == 0 else "stabilized" if steady else "sway"
    check(rate in (0, 2 / 30), "unexpected camera rate")
    fit = read_split(data, data_root / "datasets/dino_probe.h5", 512, 22, 1201)
    val = read_split(data, data_root / "datasets/dino_val.h5", 192, 23, 1202)
    check(not (set(fit[1][:, 0].tolist()) & set(val[1][:, 0].tolist())), "episode IDs overlap")
    model = load_pretrained(str(checkpoint), cache_dir=str(run_dir.parent)).eval()
    displays = {}
    for display, display_rate in (("native", rate), ("common_still", 0), ("common_sway", 2 / 30)):
        view = OmegaConf.to_container(OmegaConf.create(spec), resolve=True)
        view["nuisance"]["camera"]["rate"] = display_rate
        renderer = Frames(view, data["ids"])
        x_fit, fit_hash = extract(model, renderer, fit[0])
        x_val, val_hash = extract(model, renderer, val[0])
        y_fit = fit[3][..., :2].flatten(0, 1).numpy()
        y_val = val[3][..., :2].flatten(0, 1).numpy()
        scores = {}
        for layer in LAYERS:
            check(len(x_fit[layer]) > x_fit[layer].shape[1], "insufficient rows for OLS")
            scores[layer] = {}
            for index, target in enumerate(("dino_y", "cactus_x")):
                prediction = fit_probe("linear", x_fit[layer], y_fit[:, index]).predict(
                    x_val[layer]
                )
                value = float(r2_score(y_val[:, index], prediction, force_finite=False))
                check(np.isfinite(value), f"nonfinite R2: {target}")
                scores[layer][target] = value
        displays[display] = {
            "r2": scores,
            "fit_pixels_sha256": fit_hash,
            "val_pixels_sha256": val_hash,
        }
    for split in (fit, val):
        split[4].pop("file")
    result = {"arm": arm, "probe": fit[4], "validation": val[4], "displays": displays}
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "camera.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return {"artifacts": {"score": path.name}}
