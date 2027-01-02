"""Measure the delayed ground screen on held-out Dino episodes."""

import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from stable_pretraining.data import dataset_stats, gpu_transforms
from stable_worldmodel.wm.utils import load_pretrained

from insight.data.build import _load, scalers
from insight.data.frames import Frames
from insight.metrics.data import Windows, sample_windows, side
from insight.provenance import digest


def half(pixels, start):
    """The eight panel colours from RGB frames, in their original units."""
    strip = pixels[..., 104:112, :, :].reshape(*pixels.shape[:-3], 8, 8, 14, 3)
    return strip[..., start : start + 7, :].mean(dim=(-4, -2))


@torch.inference_mode()
def forecast(model, decoder, pixels, actions):
    encoded = model.encode({"pixels": pixels, "action": actions})
    predicted = model.predict(encoded["emb"], encoded["act_emb"])
    return decoder(predicted[:, -1]).float()


def measure(*, run_dir, checkpoint, data_root, output_dir, n_episodes=1000):
    run_dir, checkpoint, data_root, output_dir = map(
        Path, (run_dir, checkpoint, data_root, output_dir)
    )
    cfg = OmegaConf.load(run_dir / "config.yaml")
    data = OmegaConf.to_container(cfg.data, resolve=True)
    data["dataset"]["cache_dir"] = str(data_root)
    ds = _load(data, name="dino_val.h5", num_steps=4)
    windows = sample_windows(ds, side(ds)[1], 4, 4, "any_start", n_episodes, 23)
    if len(windows) != n_episodes or n_episodes < 2:
        raise ValueError("insufficient held-out episodes")
    columns = ["state", "action", *data["ids"].values()]
    samples = Windows(ds, windows, 4, columns)
    batch = {k: torch.stack([samples[i][k] for i in range(len(samples))]) for k in columns}
    ids = data["ids"]
    episode = batch[ids["episode"]][:, 0].numpy()
    if len(np.unique(episode)) != len(episode):
        raise ValueError("windows must be from distinct episodes")
    spec = dict(data["frames"])
    spec.pop("pixel_target", None)
    renderer = Frames(spec, ids)
    # The donor is a fixed derangement of the same held-out episodes.
    order = np.random.default_rng(24).permutation(len(windows))
    donors = np.empty_like(order)
    donors[order] = np.roll(order, 1)
    scaler = scalers(OmegaConf.create(data), int(cfg.seed))["action"]
    normalizer = gpu_transforms.GPUNormalize(
        **dataset_stats.ImageNet, source="pixels", target="pixels"
    )
    mean = torch.tensor(dataset_stats.ImageNet["mean"])[None, :, None, None]
    std = torch.tensor(dataset_stats.ImageNet["std"])[None, :, None, None]
    model = load_pretrained(str(checkpoint), cache_dir=str(run_dir.parent)).cpu().eval()
    decoder = (
        load_pretrained(str(run_dir / "decoder" / checkpoint.name), cache_dir=str(run_dir.parent))
        .cpu()
        .eval()
    )
    predictions, swaps, truths, originals, donor_colours, errors = [], [], [], [], [], []
    for start in range(0, len(windows), 16):
        ix = np.arange(start, min(start + 16, len(windows)))
        source = {k: v[ix] for k, v in batch.items()}
        other = {k: v[donors[ix]] for k, v in batch.items()}
        frames = renderer.draw(source).float().div(255)
        donor_frames = renderer.draw(other).float().div(255)
        changed = frames[:, :3].clone()
        for panel in range(8):
            sl = slice(panel * 14, panel * 14 + 7)
            changed[:, -1, 104:112, sl] = donor_frames[:, 2, 104:112, sl]

        def norm(x):
            return normalizer({"pixels": x.permute(0, 1, 4, 2, 3)})["pixels"]

        action = scaler(source["action"][:, :3])
        pred = forecast(model, decoder, norm(frames[:, :3]), action) * std + mean
        swap = forecast(model, decoder, norm(changed), action) * std + mean
        pred_rgb = pred.permute(0, 2, 3, 1)
        target_rgb = frames[:, 3]
        right_pred = pred_rgb[:, 104:112].reshape(-1, 8, 8, 14, 3)[..., 7:, :]
        right_true = target_rgb[:, 104:112].reshape(-1, 8, 8, 14, 3)[..., 7:, :]
        errors.append(((right_pred - right_true) ** 2).mean(dim=(1, 2, 3, 4)).numpy())
        predictions.append(half(pred_rgb, 7).numpy())
        swaps.append(half(swap.permute(0, 2, 3, 1), 7).numpy())
        truths.append(half(frames[:, 3], 7).numpy())
        originals.append(half(frames[:, 2], 0).numpy())
        donor_colours.append(half(donor_frames[:, 2], 0).numpy())
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "predictions.npz"
    np.savez_compressed(
        path,
        episode=episode,
        step=batch[ids["step"]][:, 0].numpy(),
        donors=donors,
        prediction=np.concatenate(predictions),
        mse=np.concatenate(errors),
        swapped=np.concatenate(swaps),
        truth=np.concatenate(truths),
        original=np.concatenate(originals),
        donor=np.concatenate(donor_colours),
    )
    receipt = {
        "weights": digest(checkpoint),
        "decoder": digest(run_dir / "decoder" / checkpoint.name),
        "data": digest(data_root / "datasets" / "dino_val.h5"),
        "predictions": digest(path),
    }
    (output_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return {"artifacts": {"predictions": path.name, "receipt": "receipt.json"}}
