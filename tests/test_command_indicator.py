"""A frame's command history must not depend on its window or its own future action."""

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from toy import CONFIGS

from insight.data.command_indicator import CommandIndicator
from insight.data.frames import Frames


class Rows:
    def __init__(self):
        self.lengths = np.full(4, 30)
        self.offsets = np.arange(4) * 30
        self.num_steps, self.frameskip, self.span = 4, 5, 20
        self.clip_indices = [(e, s) for e in range(4) for s in range(11)]
        self.columns = {
            "ep_idx": np.repeat(np.arange(4), 30),
            "step_idx": np.tile(np.arange(30), 4),
            "action": np.stack(
                [np.tile(np.arange(30) / 30, 4), np.repeat(np.arange(4) / 4, 30)], -1
            ).astype(np.float32),
        }

    def get_col_data(self, column):
        return self.columns[column]


def test_command_history_aligns_across_windows_and_split():
    ds = Rows()
    with initialize_config_dir(str(CONFIGS), version_base=None):
        cfg = compose("train", overrides=["data=tworoom_random_door", "img_size=112"])
    spec = OmegaConf.to_container(cfg.data.frames, resolve=True)
    ids = dict(cfg.data.ids)
    mask = np.array([True, True, False, False])
    rows = {
        "pos_agent": torch.tensor([[[30.0, 30.0], [30.0, 30.0]]]),
        "door_position": torch.full((1, 2, 3), 112.0),
        "ep_idx": torch.tensor([[0, 0]]),
        "step_idx": torch.tensor([[5, 10]]),
    }
    for mode, donor in (("coupled", 0), ("replay", 1)):
        frame = Frames(spec, ids, CommandIndicator(ds, mask, mode))
        pixels = frame.draw(rows)
        expected = ds.columns["action"][donor * 30 : donor * 30 + 5]
        recovered = np.array(
            [[pixels[0, 0, 99 + a * 8, 5 + j * 19, 0].item() for a in range(2)] for j in range(5)]
        )
        np.testing.assert_allclose((recovered - 1) / 127 - 1, expected, atol=1 / 127)
        later_y = np.array([pixels[0, 1, 107, 5 + j * 19, 0].item() for j in range(5)])
        np.testing.assert_allclose((later_y - 1) / 127 - 1, donor / 4, atol=1 / 127)
        single = {key: value[:, 1:] for key, value in rows.items()}
        assert torch.equal(pixels[:, 1:], frame.draw(single))
        ds.columns["action"][10] = [-1, -1]
        assert torch.equal(pixels[:, 1:], frame.draw(single))


def test_off_panel_preserves_scene_and_active_spec_requires_source():
    import pytest

    with initialize_config_dir(str(CONFIGS), version_base=None):
        cfg = compose("train", overrides=["data=tworoom_random_door", "img_size=112"])
    spec = OmegaConf.to_container(cfg.data.frames, resolve=True)
    ids = dict(cfg.data.ids)
    rows = {
        "pos_agent": torch.tensor([[[30.0, 30.0]]]),
        "door_position": torch.full((1, 1, 3), 112.0),
        "ep_idx": torch.tensor([[0]]),
        "step_idx": torch.tensor([[5]]),
    }
    mask = np.array([True, True, False, False])
    active = Frames(
        {**spec, "command_indicator": "coupled"}, ids, CommandIndicator(Rows(), mask, "coupled")
    )
    off = Frames({**spec, "command_indicator": "off"}, ids)
    active_frame, off_frame = active.draw(rows), off.draw(rows)
    assert torch.equal(active_frame[..., :96, :96, :], off_frame[..., :96, :96, :])
    assert torch.all(off_frame[..., 96:, :, :] == 30)
    assert torch.all(off_frame[..., :, 96:, :] == 30)
    with pytest.raises(ValueError, match="dataset-bound command source"):
        Frames({**spec, "command_indicator": "replay"}, ids)
    with pytest.raises(ValueError, match="does not match frame spec"):
        Frames(
            {**spec, "command_indicator": "replay"}, ids, CommandIndicator(Rows(), mask, "coupled")
        )
