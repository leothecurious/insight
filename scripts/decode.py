"""Decode a run's rollout predictions per colour channel.

    uv run scripts/decode.py run=<run> [weights=<series>_epoch_N.pt] [out=<folder>]

The validation windows of the run's measure protocol are rolled out open-loop from frame 0, as measure's rollout
extraction does, and the predicted embeddings are decoded with the run's decoder, saved beside its
weights; LeWM's and Sobal et al.'s networks alike load from the run's config. ``out`` (default: the
first run's folder) receives ``decode_results.json``, one record per run with the pixel MSE of the
rollout decodes against the true frames per colour channel (red the action dot, green the random one,
blue the stationary one), beside the same MSE of two references on those windows, ``no_dot`` (each
channel at its background value everywhere) and ``copy_first`` (frame 0 repeated), and
``decode.png``, the shown windows' frames 1, 8 and 16 of the true sequence beside each run's decodes
of them. Give ``run`` a list, ``run=[<run>,<other>]``, to compare runs in one PNG.
"""

import json
from pathlib import Path

import hydra
import numpy as np
import stable_worldmodel as swm
import torch
from omegaconf import OmegaConf
from PIL import Image, ImageDraw
from stable_pretraining.data import dataset_stats

from insight.checkpoints import filename
from insight.data.build import build
from insight.metrics import data
from insight.metrics.latents import PRECISION
from insight.provenance import dataset_hashes, digest, resolved_config, revision

CHANNELS = ["action(red)", "random(green)", "fixed(blue)"]
SHOWN = 4  # windows the PNG shows
FRAMES = [1, 8, 16]  # predicted frames the PNG shows: the first, middle and last of the rollout


def run_dir(cfg, name):
    return Path(
        swm.data.utils.get_cache_dir(cfg.paths.runs, sub_folder="checkpoints"), name
    ).resolve()


def to_img(frame, mean, std):
    """One normalized frame back to a PIL image."""
    x = (frame * std + mean).clamp(0, 1)
    return Image.fromarray((x.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))


@torch.inference_mode()
def decode_run(cfg, name):
    """Roll out the run's windows and decode them.

    Returns the record and the shown windows.
    """
    directory = run_dir(cfg, name)
    train = OmegaConf.load(directory / "config.yaml")
    train.data.dataset.cache_dir = cfg.paths.data
    weights = cfg.weights or filename(
        train.series, train.trainer.max_epochs, train.trainer.max_epochs
    )
    model = swm.wm.utils.load_pretrained(f"{name}/{weights}", cache_dir=cfg.paths.runs)
    decoder = swm.wm.utils.load_pretrained(f"{name}/decoder/{weights}", cache_dir=cfg.paths.runs)
    device = torch.device(cfg.device)
    model = model.to(device).eval().requires_grad_(False)
    decoder = decoder.to(device).eval().requires_grad_(False)

    _, val_set = build(train.data, train.seed, train.data.measure.files)
    frame_columns = {leaf.column for leaf in train.data.frames.leaves.values()}
    if train.data.frames.get("nuisance"):
        frame_columns |= set(train.data.ids.values())
    # The validation windows measure draws: same sampler, count and seed.
    w = cfg.windows
    ds, episodes = data.side(val_set)
    windows = data.sample_windows(ds, episodes, w.frames, w.min_frames, w.start, w.n_val, cfg.seed)
    loader = torch.utils.data.DataLoader(
        data.Windows(ds, windows, w.frames, ["action", *sorted(frame_columns)]),
        batch_size=w.batch_size,
        num_workers=w.num_workers,
    )
    transform = ds.gpu_transform.to(device)

    dtype = PRECISION[w.precision]
    mean = torch.tensor(dataset_stats.ImageNet["mean"], device=device).view(3, 1, 1)
    std = torch.tensor(dataset_stats.ImageNet["std"], device=device).view(3, 1, 1)
    # The frames' black background in normalized units: the no_dot reference's value per channel.
    background = -mean / std
    sums = {ref: torch.zeros(3, device=device) for ref in ("rollout", "no_dot", "copy_first")}
    shown, n_windows = [], 0
    for bi, batch in enumerate(loader):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        pixels = transform(batch)["pixels"]
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            # As measure's rollout extraction: the last action leaves the window.
            info = {"pixels": pixels[:, None, :1]}
            predicted = model.rollout(info, batch["action"][:, None, :-1])
            # The rollout's first entry is the encoded first frame; the rest are its predictions.
            dec = (
                decoder(predicted["predicted_emb"][:, 0].flatten(0, 1))
                .float()
                .unflatten(0, pixels.shape[:2])
            )
        true = pixels[:, 1:]
        references = (
            ("rollout", dec[:, 1:]),
            ("no_dot", background.expand_as(true)),
            ("copy_first", true[:, :1].expand_as(true)),
        )
        for ref, image in references:
            sums[ref] += (image - true).pow(2).sum(dim=(0, 1, 3, 4))
        if bi == 0:
            shown = [
                (
                    [to_img(pixels[w, t], mean, std) for t in FRAMES],
                    [to_img(dec[w, t], mean, std) for t in FRAMES],
                )
                for w in range(min(SHOWN, pixels.shape[0]))
            ]
        n_windows += true.shape[0]
    denominator = n_windows * true.shape[1] * true.shape[3] * true.shape[4]
    record = {
        "run": name,
        "weights": weights,
        "provenance": {
            "source": revision(),
            "weights_sha256": digest(run_dir(cfg, name) / weights),
            "decoder_sha256": digest(run_dir(cfg, name) / "decoder" / weights),
            "config": resolved_config(cfg),
            "train_config": digest(run_dir(cfg, name) / "config.yaml"),
            "model_config": digest(run_dir(cfg, name) / "config.json"),
            "decoder_config": digest(run_dir(cfg, name) / "decoder" / "config.json"),
            "inputs": dataset_hashes(train.data, cfg.paths.data, train.data.measure.files or []),
            "split_seed": train.seed,
        },
        "windows": n_windows,
        "mse": {
            ref: dict(zip(CHANNELS, (s / denominator).tolist(), strict=True))
            for ref, s in sums.items()
        },
    }
    return record, shown


def save_png(shown_per_run, names, path):
    """Rows are the shown windows; columns are the true frames, then each run's decodes of them."""
    groups = ["true", *names]
    n = len(FRAMES)
    cell = shown_per_run[0][0][0][0].width * 4
    strip = 18
    canvas = Image.new(
        "RGB", (n * cell * len(groups), strip + cell * len(shown_per_run[0])), "white"
    )
    draw = ImageDraw.Draw(canvas)
    for g, group in enumerate(groups):
        draw.text((n * g * cell + 4, 3), group, fill="black")

    def paste(column, row, image):
        canvas.paste(image.resize((cell, cell), Image.NEAREST), (column * cell, strip + row * cell))

    for w, shown in enumerate(shown_per_run[0]):
        for f, image in enumerate(shown[0]):
            paste(f, w, image)
    for g, run_shown in enumerate(shown_per_run):
        for w, shown in enumerate(run_shown):
            for f, image in enumerate(shown[1]):
                paste(n + n * g + f, w, image)
    canvas.save(path)


@hydra.main(version_base=None, config_path="../configs", config_name="decode")
def run(cfg):
    names = [cfg.run] if isinstance(cfg.run, str) else list(cfg.run)
    records, shown_per_run = [], []
    for name in names:
        record, shown = decode_run(cfg, name)
        records.append(record)
        shown_per_run.append(shown)
    out = Path(cfg.out) if cfg.out else run_dir(cfg, names[0])
    out.mkdir(parents=True, exist_ok=True)
    (out / "decode_results.json").write_text(json.dumps(records, indent=1) + "\n")
    save_png(shown_per_run, names, out / "decode.png")
    print(json.dumps(records, indent=1))


if __name__ == "__main__":
    run()
