"""Dataset eligibility for capped Dino episodes."""

import numpy as np


def leave_out_capped_starts(dataset, frames):
    """Drop clips of episodes starting above the lowest bar, which the first step clamps."""
    kwargs = frames.get("kwargs") or {}
    if kwargs.get("ceiling"):
        leaf = frames["leaves"]["dino_y"]
        first = dataset.get_col_data(leaf["column"])[dataset.offsets, leaf["columns"][0]]
        keep = first <= np.float32(min(kwargs.get("ceiling_levels") or kwargs["ceiling"]))
        dataset.clip_indices = [clip for clip in dataset.clip_indices if keep[clip[0]]]
