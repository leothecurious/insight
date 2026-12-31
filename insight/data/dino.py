"""Dataset eligibility for capped Dino episodes and the paired lamp view of Dino rows."""

import numpy as np
import torch


def leave_out_capped_starts(dataset, frames):
    """Drop clips of episodes starting above the lowest bar, which the first step clamps."""
    kwargs = frames.get("kwargs") or {}
    if kwargs.get("ceiling"):
        leaf = frames["leaves"]["dino_y"]
        first = dataset.get_col_data(leaf["column"])[dataset.offsets, leaf["columns"][0]]
        keep = first <= np.float32(min(kwargs.get("ceiling_levels") or kwargs["ceiling"]))
        dataset.clip_indices = [clip for clip in dataset.clip_indices if keep[clip[0]]]


class PairedLamp:
    """Add ``inverse_state``, each row's state under the lamp that ``paired`` records at the same
    episode and step. The two datasets must hold the same rows apart from the lamp."""

    def __init__(self, dataset, paired, frames, ids):
        leaf = frames["leaves"]["lamp"]
        self.column, self.index, self.ids = leaf["column"], leaf["columns"][0], ids
        for name in ("lengths", "offsets"):
            if not np.array_equal(getattr(dataset, name), getattr(paired, name)):
                raise ValueError(f"paired file differs in episode {name}")
        for column in dataset.column_names:
            own, other = dataset.get_col_data(column), paired.get_col_data(column)
            if column == self.column:
                own, other = (np.delete(x, self.index, axis=1) for x in (own, other))
            if not np.array_equal(own, other, equal_nan=True):
                raise ValueError(f"paired file differs in {column!r} beyond the lamp")
        self.lamp = torch.from_numpy(paired.get_col_data(self.column)[:, self.index].copy())
        episodes = paired.get_col_data(ids["episode"])[paired.offsets]
        self.starts = dict(zip(episodes.tolist(), paired.offsets.tolist(), strict=True))

    def __call__(self, sample):
        rows = self.starts[int(sample[self.ids["episode"]][0])] + sample[self.ids["step"]].long()
        state = sample[self.column].clone()
        state[:, self.index] = self.lamp[rows]
        sample["inverse_state"] = state
        return sample
