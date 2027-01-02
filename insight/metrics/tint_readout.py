"""Read Dino state from a tint-trained model, with its own tint on screen and with the tint removed."""

import copy
import hashlib
import json

import numpy as np
import stable_worldmodel as swm
import torch
from omegaconf import OmegaConf

from insight.data.build import build
from insight.data.frames import frame_columns
from insight.envs import dino
from insight.metrics import data
from insight.metrics.latents import Latents
from insight.metrics.representation_probe import representation_probe
from insight.metrics.tag_motion import preflight

LAYERS = ("backbone_cls", "projector")
SCALARS = {
    "height": dino.DINO_Y,
    "cactus_position": dino.CACTUS_X,
    "hearts": dino.HEARTS,
    "cloud_height": dino.CLOUD_H,
    "sky_tint": dino.TINT,
}
PHASES = {"cloud0_phase": dino.CLOUD0, "cloud1_phase": dino.CLOUD1, "cloud2_phase": dino.CLOUD2}
OFFSET = ("offset_r", "offset_g", "offset_b")
N_FRAMES = 4


class Limit:
    """Limit scene values as ``Tint`` does, without adding its offset."""

    def __init__(self, levels):
        self.levels = levels

    def __call__(self, frames, episode, step):
        return frames.clamp(self.levels, 255 - self.levels)


def windows(cfg, files):
    """The first four rows of 5,000 fit and 1,000 held episodes, with their state and ids."""
    train, val = build(cfg.data, cfg.seed, [str(path) for path in files])
    rng = np.random.default_rng(0)
    parts = []
    for split, count in ((train, 5000), (val, 1000)):
        ds, _ = data.side(split)
        episodes = np.flatnonzero(np.asarray(ds.lengths) >= N_FRAMES)
        picked = np.sort(rng.choice(episodes, count, replace=False))
        parts.append((ds, [(int(ep), 0, N_FRAMES) for ep in picked]))
    rows = [data.window_rows(ds, chosen, N_FRAMES) for ds, chosen in parts]
    labels = {
        column: torch.from_numpy(
            np.concatenate(
                [
                    np.asarray(ds.get_col_data(column))[r]
                    for (ds, _), r in zip(parts, rows, strict=True)
                ]
            )
        )
        for column in ("state", cfg.data.ids.episode, cfg.data.ids.step)
    }
    # A display can add a nuisance the fit never saw, so the row ids are always loaded.
    columns = frame_columns(cfg.data.frames, cfg.data.ids, True)
    sets = [data.Windows(ds, chosen, N_FRAMES, ["action", *columns]) for ds, chosen in parts]
    loader = torch.utils.data.DataLoader(torch.utils.data.ConcatDataset(sets), batch_size=250)
    return loader, labels, parts[1][0].gpu_transform


@torch.inference_mode()
def encode(model, loader, transform, device):
    features, pixels_hash = {layer: [] for layer in LAYERS}, hashlib.sha256()
    for batch in loader:
        pixels = transform({key: value.to(device) for key, value in batch.items()})["pixels"]
        pixels_hash.update(pixels.float().cpu().numpy().tobytes())
        captured = []
        with model.projector.register_forward_pre_hook(
            lambda _m, args, store=captured: store.append(args[0])
        ):
            z = model.encode({"pixels": pixels})["emb"]
        features["backbone_cls"].append(captured[0].unflatten(0, pixels.shape[:2]).float().cpu())
        features["projector"].append(z.float().cpu())
    return {layer: torch.cat(parts) for layer, parts in features.items()}, pixels_hash.hexdigest()


def read(run_dir, checkpoint, cfg, data_root, draw, device):
    """Score both layers on every display of one fit.

    ``draw`` takes the fit's transform and the rows' episode and step ids, and returns the overlays of
    each display and the nuisance colour on each frame, or None. The reader fits on 4,000 episodes,
    selects each target's pass on 1,000 and is scored on 1,000 others.
    """
    preflight(data_root)
    cfg.data.dataset.cache_dir = str(data_root)
    files = [data_root / "datasets" / name for name in ("dino_probe.h5", "dino_val.h5")]
    loader, labels, transform = windows(cfg, files)
    state, episode, step = (labels[c] for c in ("state", cfg.data.ids.episode, cfg.data.ids.step))
    displays, colour = draw(transform, episode, step)
    names = [*SCALARS, *PHASES]
    target = [
        state[..., list(SCALARS.values())].float(),
        state[..., list(PHASES.values())].float() * 2 * np.pi,
    ]
    if colour is not None:
        names, target = [*names, *OFFSET], [*target, colour]
    target = torch.cat(target, -1)
    angle = [name in PHASES for name in names]
    train = torch.arange(len(state)) < 5000
    model = (
        swm.wm.utils.load_pretrained(
            f"{run_dir.name}/{checkpoint.name}", cache_dir=str(run_dir.parent.parent)
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    result = {}
    for display, overlays in displays.items():
        drawn = copy.deepcopy(transform)
        drawn.transforms[0].nuisance = overlays
        features, pixels_sha256 = encode(model, loader, drawn.to(device), device)
        readouts = []
        for layer, z in features.items():
            lat = Latents(
                z=z,
                action=torch.zeros(*z.shape[:2], 1),
                valid=torch.ones(z.shape[:2], dtype=torch.bool),
                target=target,
                # Ids repeat between the two files.
                episode=episode[:, 0] + (~train) * 10**7,
                train=train,
                target_names=names,
                target_angle=angle,
                target_group=[None] * len(names),
                embedding=layer,
                provenance={"split_files": [str(path.name) for path in files]},
            )
            readouts += [
                representation_probe(lat, passes=500, device=device, shuffled=shuffled)
                for shuffled in (False, True)
            ]
        result[display] = {"pixels_sha256": pixels_sha256, "readouts": readouts}
    return result


def measure(*, run_dir, checkpoint, data_root, output_dir, device="cuda"):
    """Score a tint-trained fit on its training display and on the same scenes without the tint."""
    cfg = OmegaConf.load(run_dir / "config.yaml")
    if set(cfg.data.frames.get("nuisance") or {}) != {"tint"}:
        raise ValueError("expected a fit trained with the tint alone")
    nuisance = cfg.data.frames.nuisance.tint

    def draw(transform, episode, step):
        tint = transform.transforms[0].nuisance[0]
        shown = tint(torch.zeros(*episode.shape, 1, 1, 3, dtype=torch.uint8), episode, step)
        displays = {"native": [tint], "tint_removed": [Limit(tint.levels)]}
        return displays, shown[:, :, 0, 0].float() - tint.levels

    views = read(run_dir, checkpoint, cfg, data_root, draw, device)
    result = {"flicker": nuisance.flicker, "levels": nuisance.levels, "displays": views}
    (output_dir / "tint.json").write_text(json.dumps(result, allow_nan=False) + "\n")
    return {"artifacts": {"tint": "tint.json"}}
