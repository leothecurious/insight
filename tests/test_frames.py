import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from toy import CONFIGS, DEVICE, agent_position, build_toy_dot, build_toy_tworoom, draw, rgb

from insight.data.frames import Frames
from insight.metrics.data import Windows, side, window_targets


def test_window_rows_align_with_loaded_frames_and_padding(tmp_path):
    ds, _ = side(build_toy_tworoom(tmp_path))
    windows = [(1, 3, 3), (2, 8, 2)]
    loaded = Windows(ds, windows, 4, ["pos_agent"])
    targets = window_targets(
        ds, windows, 4, OmegaConf.create([{"name": "x", "column": "pos_agent"}])
    )
    for i, (ep, start, n) in enumerate(windows):
        steps = start + 2 * np.minimum(np.arange(4), n - 1)
        expected = agent_position(ep, steps)
        np.testing.assert_array_equal(loaded[i]["pos_agent"], expected)
        np.testing.assert_array_equal(targets[i, :, 0], expected[:, 0])
        np.testing.assert_array_equal(loaded[i]["valid"], np.arange(4) < n)


def test_dot_frames_follow_state_rows(tmp_path):
    """Collect, write, load and render a tiny moving-dot set: each frame draws its own row's dot.

    A wrong column, leaf, axis order or (B, T) layout puts the dot away from its row's position.
    """
    batch = draw(build_toy_dot(tmp_path))

    weight = rgb(batch["pixels"])[:, :, 0]  # (B, T, H, W): the dot, grey in every channel
    size = weight.shape[-1]
    axis = (torch.arange(size, device=DEVICE, dtype=weight.dtype) + 0.5) / size
    total = weight.sum((-1, -2))
    centroid = torch.stack(
        [(weight.sum(-2) * axis).sum(-1) / total, (weight.sum(-1) * axis).sum(-1) / total], dim=-1
    )

    np.testing.assert_allclose(
        centroid.cpu().numpy(), batch["state"].cpu().numpy(), atol=0.3 / size
    )


def test_tworoom_frames_follow_state_rows(tmp_path):
    """Collect, write, load and render a toy TwoRoom file: each frame draws its own row's agent.

    A wrong column, leaf or (B, T) layout puts the agent on another row's position, more than
    10 px away.
    """
    train = build_toy_tworoom(tmp_path)

    batch = next(iter(DataLoader(train, batch_size=len(train))))
    gpu_transform = train.dataset.gpu_transform.to(DEVICE)  # spt does this on the first batch
    batch = gpu_transform({k: v.to(DEVICE) for k, v in batch.items()})

    pixels = rgb(batch["pixels"])
    weight = (pixels[:, :, 0] - pixels[:, :, 1]).clamp(min=0)  # (B, T, H, W): the red agent only
    axis = torch.arange(weight.shape[-1], device=DEVICE, dtype=weight.dtype)
    total = weight.sum((-1, -2))
    centroid = torch.stack(
        [(weight.sum(-2) * axis).sum(-1) / total, (weight.sum(-1) * axis).sum(-1) / total], dim=-1
    )

    expected = agent_position(batch["ep_idx"].cpu().numpy(), batch["step_idx"].cpu().numpy())
    np.testing.assert_allclose(centroid.cpu().numpy(), expected, atol=1.5)


def test_the_held_camera_difference_view_is_the_still_arm(tmp_path):
    """The stabilized arm's difference view must be the still arm's frames, sky texture included, beside
    unchanged swaying frames. A dropped texture, another phase or a sway left in would train without error."""

    def draw_dino(*overrides):
        with initialize_config_dir(str(CONFIGS), version_base=None):
            cfg = compose("train", overrides=["data=dino", "img_size=112", *overrides])
        rows = {
            "state": torch.rand(2, 4, 14, generator=torch.Generator().manual_seed(0)),
            "episode_idx": torch.tensor([[4] * 4, [9] * 4]),
            "step_idx": torch.arange(4).expand(2, -1),
        }
        return Frames(cfg.data.frames, cfg.data.ids)(rows)

    still = draw_dino("+nuisance=[backdrop,camera_sway_still]")
    sway = draw_dino("+nuisance=[backdrop,camera_sway]")
    held = draw_dino(
        "+nuisance=[backdrop,camera_sway]", "+data.frames.steady_difference={camera: {rate: 0}}"
    )

    assert torch.equal(held["difference_pixels"], still["pixels"])
    assert torch.equal(held["pixels"], sway["pixels"])
    assert not torch.equal(held["pixels"], held["difference_pixels"])
    assert not torch.equal(still["pixels"], draw_dino("+nuisance=camera_sway_still")["pixels"])
