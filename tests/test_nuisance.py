from functools import partial

import pytest
import torch
from torchvision.io import write_png
from toy import DEVICE, STEPS, build_toy_dot, draw

from insight.data.nuisance import CornerSquare, UniformNoise, WoodBackground
from insight.envs.moving_dot import SIGMA


@pytest.mark.parametrize("vary", ["episode", "frame"])
@pytest.mark.parametrize("overlay", [partial(CornerSquare, 2), partial(UniformNoise, 1.5)])
def test_overlay_depends_only_on_the_row(overlay, vary):
    """An overlay keyed by clip position or batch index, or by the wrong one of episode and step, would
    still look like a nuisance while training and measurement draw the same row differently."""
    overlay = overlay(vary=vary, seed=1)
    episode = torch.tensor([[4, 4], [4, 4], [9, 9]])
    step = torch.tensor([[0, 1], [1, 2], [0, 1]])
    frames = torch.full((3, 2, 4, 4, 3), 128, dtype=torch.uint8)
    out = overlay(frames.clone(), episode, step)  # the tag stamps in place

    assert (out[0, 1] == out[1, 0]).all()  # one row, at two positions of two clips
    alone = overlay(frames[2:].clone(), episode[2:], step[2:])
    assert (alone == out[2:]).all()  # the last clip, drawn without the others
    assert (out[0, 0] == out[0, 1]).all() == (vary == "episode")
    assert (out[0, 0] != out[2, 0]).any()  # another episode at the same step


def test_noise_keeps_uint8_frames_in_range():
    """Without the 1/(1 + alpha) rescale the noise wraps around in uint8, which still looks like noise."""
    alpha = 1.5
    frames = torch.tensor([0, 255], dtype=torch.uint8)[:, None, None, None, None]
    frames = frames.expand(2, 1, 32, 32, 3)
    ids = torch.zeros(2, 1, dtype=torch.int64)  # one row, so both frames get the same noise
    black, white = UniformNoise(alpha)(frames, ids, ids).double()
    torch.testing.assert_close(
        white - black, torch.full_like(black, 255 / (1 + alpha)), atol=1, rtol=0
    )
    top = 255 * alpha / (1 + alpha)
    assert black.max() <= top
    assert 0.45 < black.mean() / top < 0.55


def test_sobal_preprocessing_matches_their_code(tmp_path):
    """A uint8 rounding, the 1/(1 + alpha) rescale or ImageNet statistics left on the path, or statistics
    of another condition, would train the arm on other pixels without failing. The expected frames follow
    data/single.py: the dot at peak 1, plus alpha times the noise, z-scored."""
    alpha, seed, size = 3.0, 5, 28
    train = build_toy_dot(
        tmp_path,
        # One clip per sequence, so the batch holds every row once, as the statistics do.
        [
            "+nuisance=noise_frame",
            f"data.frames.nuisance.noise.alpha={alpha}",
            f"seed={seed}",
            f"data.dataset.num_steps={STEPS + 1}",
        ],
        experiment="sobal_dot/position_sobal",
    )
    batch = draw(train)
    state = batch["state"].double()
    grid = (torch.arange(size, device=DEVICE, dtype=torch.float64) + 0.5) / size
    dx, dy = (grid - state[..., i : i + 1] for i in (0, 1))
    dot = torch.exp(-(dy[..., :, None] ** 2 + dx[..., None, :] ** 2) / (2 * SIGMA**2))
    noise = UniformNoise(alpha, "frame", seed).pattern(
        batch["episode_idx"], batch["step_idx"], size, size
    )
    noisy = dot + alpha * noise
    expected = (noisy - noisy.mean()) / noisy.std()
    torch.testing.assert_close(
        batch["pixels"].double(), expected[:, :, None].expand(-1, -1, 3, -1, -1), atol=1e-4, rtol=0
    )


def test_wood_replaces_the_white_background_per_episode(tmp_path):
    """A crop keyed by step or by batch position, or a mask that also catches the foreground or stops
    below the threshold, would train on other pixels without failing."""
    grid = torch.arange(48, dtype=torch.uint8).reshape(6, 8)
    path = tmp_path / "wood.png"
    write_png(torch.stack([grid, 255 - grid, grid]), str(path))
    overlay = WoodBackground(path, seed=1, threshold=245)

    frames = torch.full((2, 2, 4, 4, 3), 255, dtype=torch.uint8)
    frames[0, 0, 1, 1] = torch.tensor([10, 20, 30], dtype=torch.uint8)
    frames[0, 0, 2, 2] = torch.tensor([245, 245, 244], dtype=torch.uint8)
    frames[0, 1, 3, 3] = torch.tensor([245, 245, 245], dtype=torch.uint8)
    episode = torch.tensor([[4, 4], [9, 9]])
    out = overlay(frames, episode, torch.tensor([[0, 1], [0, 3]]))

    assert out[0, 0, 1, 1].tolist() == [10, 20, 30]
    assert out[0, 0, 2, 2].tolist() == [245, 245, 244]
    assert out[0, 1, 3, 3].tolist() != [245, 245, 245]
    assert (out[:, 0, 0, 0] == out[:, 1, 0, 0]).all()  # both steps of an episode draw its crop
    assert (out[0, :, 0, 0] != out[1, :, 0, 0]).any()  # another episode draws another crop
    again = overlay(frames.flip(0), episode.flip(0), torch.tensor([[11, 17], [21, 23]]))
    assert (again == out.flip(0)).all()


def test_delayed_ground_and_independent_target():
    from insight.data.nuisance import DelayedGround

    episode = torch.tensor([[4, 4, 4, 4], [9, 9, 9, 9]])
    step = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]])
    frames = torch.full((2, 4, 112, 112, 3), 128, dtype=torch.uint8)
    observed = DelayedGround(417)(frames.clone(), episode, step)
    target = DelayedGround(417, independent_target=True)(frames.clone(), episode, step)
    panels = observed[..., 104:, :, :].reshape(2, 4, 8, 8, 14, 3)
    control = target[..., 104:, :, :].reshape(2, 4, 8, 8, 14, 3)
    assert torch.equal(panels[:, 1:, :, :, 7:], panels[:, :-1, :, :, :7])
    prehistory = DelayedGround(417)(frames[:, :1].clone(), episode[:, :1], step[:, :1] - 1)
    assert torch.equal(
        panels[:, 0, :, :, 7:],
        prehistory[..., 104:, :, :].reshape(2, 1, 8, 8, 14, 3)[:, 0, :, :, :7],
    )
    assert torch.equal(panels[..., :7, :], control[..., :7, :])
    assert (panels[..., 7:, :] != control[..., 7:, :]).any()
    assert torch.equal(observed[..., :104, :, :], frames[..., :104, :, :])
    assert torch.equal(observed[..., :104, :, :], target[..., :104, :, :])
    assert set(observed[..., 104:, :, :].unique().tolist()) == {0, 255}
