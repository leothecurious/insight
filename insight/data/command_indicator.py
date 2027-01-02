"""A row-aligned display of the five commands preceding a TwoRoom observation."""

import numpy as np
import torch
from torch import nn
from torchvision.transforms import functional as TF


class CommandIndicator(nn.Module):
    """Look up commands by recorded episode and step, independently of the window start."""

    def __init__(self, dataset=None, mask=None, mode="off"):
        super().__init__()
        if mode not in ("coupled", "replay", "off"):
            raise ValueError(f"unknown command indicator {mode!r}")
        self.mode = mode
        if mode == "off":
            return
        lengths = np.asarray(dataset.lengths, dtype=np.int64)
        offsets = np.asarray(dataset.offsets, dtype=np.int64)
        episodes = np.asarray(dataset.get_col_data("ep_idx"))
        steps = np.asarray(dataset.get_col_data("step_idx"))
        if not np.array_equal(episodes[offsets], np.arange(len(lengths))):
            raise ValueError("indicator requires consecutive recorded episode IDs")
        if not np.array_equal(steps, np.arange(len(steps)) - np.repeat(offsets, lengths)):
            raise ValueError("indicator requires consecutive recorded steps")
        actions = np.asarray(dataset.get_col_data("action"), dtype=np.float32)
        if actions.shape != (len(steps), 2):
            raise ValueError("indicator requires two-dimensional commands")
        donor = np.full(len(steps), -1, dtype=np.int64)
        eligible = np.unique([ep for ep, _ in dataset.clip_indices])
        rng = np.random.default_rng(3072)
        for split in (mask, ~mask):
            eps = eligible[split[eligible]]
            # A seeded length-local derangement stays fixed for the episode.
            order = rng.permutation(eps)
            fixed = np.arange(len(lengths))
            for length in np.unique(lengths[eps]):
                group = order[lengths[order] == length]
                fixed[group] = np.roll(group, 1) if mode == "replay" else group
            for step in range(int(lengths[eps].max())):
                active = order[lengths[order] > step]
                weights = sum(
                    (
                        (step - j * dataset.frameskip >= 0)
                        & (step - j * dataset.frameskip <= lengths[active] - dataset.span)
                    )
                    for j in range(dataset.num_steps)
                )
                for weight in np.unique(weights):
                    group = active[weights == weight]
                    source = fixed[group].copy()
                    unmatched = np.flatnonzero(source == group) if mode == "replay" else []
                    if len(unmatched) > 1:
                        source[unmatched] = np.roll(group[unmatched], 1)
                    elif len(unmatched) == 1:
                        i = unmatched[0]
                        if len(group) > 1:
                            j = 0 if i else 1
                            source[i], source[j] = source[j], source[i]
                        elif weight == 0 and len(active) > 1:
                            source[i] = active[active != group[i]][0]
                        else:
                            raise ValueError("no split-local donor with matching clip multiplicity")
                    donor[offsets[group] + step] = offsets[source] + step
        self.register_buffer("offsets", torch.from_numpy(offsets), persistent=False)
        self.register_buffer("donor", torch.from_numpy(donor), persistent=False)
        self.register_buffer("actions", torch.from_numpy(actions), persistent=False)

    def forward(self, frames, episode=None, step=None):
        if frames.shape[-3:-1] != (112, 112):
            raise ValueError("command indicator requires 112 pixel frames")
        b, t = frames.shape[:2]
        scene = TF.resize(frames.reshape(b * t, 112, 112, 3).permute(0, 3, 1, 2), [96, 96])
        out = frames.new_full(frames.shape, 30)
        out[..., :96, :96, :] = scene.permute(0, 2, 3, 1).reshape(b, t, 96, 96, 3)
        if self.mode == "off":
            return out
        episode, step = episode.long(), step.long()
        source = self.donor[self.offsets[episode] + step]
        if (source < 0).any():
            raise ValueError("indicator row has no donor")
        history = source[..., None] - torch.arange(5, 0, -1, device=source.device)
        valid = step[..., None] >= torch.arange(5, 0, -1, device=source.device)
        values = self.actions[history.clamp_min(0)]
        encoded = ((values.clamp(-1, 1) + 1) * 127 + 1).round().to(frames.dtype)
        encoded = torch.where(valid[..., None], encoded, 0)
        for command in range(5):
            for axis in range(2):
                y, x = 96 + axis * 8, 2 + command * 19
                out[..., y : y + 7, x : x + 15, :] = encoded[..., command, axis, None, None, None]
        return out
