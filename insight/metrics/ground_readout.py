"""Read Dino state from a model on the same scenes with each ground-strip nuisance and without it."""

import json

import torch
from omegaconf import OmegaConf

from insight.data.nuisance import GroundLight
from insight.metrics.tint_readout import read

GROUND = 108  # a row of the ground strip


def measure(*, run_dir, checkpoint, data_root, output_dir, displays, device="cuda"):
    """Score a fit on each of ``displays``, which maps a name to its overlay or None.

    A ground light's colour on each frame is read too, as drawn on the fit's own training display.
    """
    cfg = OmegaConf.load(run_dir / "config.yaml")
    if not set(cfg.data.frames.get("nuisance") or {}) <= {"terrain", "ground_light"}:
        raise ValueError("expected a fit trained on the ordinary or a changed ground strip alone")

    def draw(transform, episode, step):
        overlays = {name: [] if x is None else [x] for name, x in displays.items()}
        colour = None
        for own in transform.transforms[0].nuisance:
            if isinstance(own, GroundLight):
                blank = torch.zeros(*episode.shape, 112, 112, 3, dtype=torch.uint8)
                colour = own(blank, episode, step)[:, :, GROUND, 0].float()
        return overlays, colour

    views = read(run_dir, checkpoint, cfg, data_root, draw, device)
    (output_dir / "ground.json").write_text(json.dumps({"displays": views}, allow_nan=False) + "\n")
    return {"artifacts": {"ground": "ground.json"}}
