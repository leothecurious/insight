import pytest
import torch
from stable_pretraining.data import dataset_stats
from torch.utils.data import DataLoader
from torchvision.io import write_png
from toy import DEVICE, STEPS, build_toy_dot, draw, rgb

from insight.data.nuisance import UniformNoise, WoodBackground
from insight.envs.moving_dot import SIGMA


def corner_colours(pixels):
    """Colours of the tag pixel of every frame, as uint8 ``(B, T, 3)``."""
    mean, std = (
        torch.tensor(dataset_stats.ImageNet[k], device=pixels.device).view(1, 1, 3, 1, 1)
        for k in ("mean", "std")
    )
    return ((pixels * std + mean)[..., 0, 0] * 255).round().to(torch.uint8)


def uint8_frames(pixels):
    """Frames of the normalised ``pixels`` as uint8 ``(B, T, H, W)``, read from the first channel."""
    return (rgb(pixels)[:, :, 0] * 255).round().to(torch.uint8)


def render(tmp_path, monkeypatch, overlay=None):
    """Draw every clip of the toy dot set, under the ``nuisance`` config ``overlay`` if given."""
    train = build_toy_dot(tmp_path, monkeypatch, [f"+nuisance={overlay}"] if overlay else [])
    return draw(train), train


def test_episode_tag_is_constant_within_an_episode(tmp_path, monkeypatch):
    """A colour keyed by clip position instead of by episode would differ between the frames of a clip."""
    batch, _ = render(tmp_path, monkeypatch, "tag_episode")
    colours = corner_colours(batch["pixels"])
    assert (colours == colours[:, :1]).all()
    by_episode = {}
    for e, c in zip(batch["episode_idx"][:, 0].tolist(), colours[:, 0].tolist(), strict=True):
        assert by_episode.setdefault(e, c) == c
    assert len({tuple(c) for c in by_episode.values()}) == len(by_episode) > 1


def test_frame_tag_follows_the_dataset_row(tmp_path, monkeypatch):
    """Overlapping clips share rows at different positions: a colour keyed by position would differ."""
    batch, _ = render(tmp_path, monkeypatch, "tag_frame")
    colours = corner_colours(batch["pixels"])
    by_row = {}
    for e, s, c in zip(
        batch["episode_idx"].flatten(),
        batch["step_idx"].flatten(),
        colours.flatten(0, 1),
        strict=True,
    ):
        assert by_row.setdefault((int(e), int(s)), tuple(c.tolist())) == tuple(c.tolist())
    assert len(set(by_row.values())) == len(by_row)


@pytest.mark.parametrize("overlay", ["tag_episode", "tag_frame", "noise_episode", "noise_frame"])
def test_overlays_do_not_depend_on_the_batch(tmp_path, monkeypatch, overlay):
    """Drawing clips one at a time must give the frames of drawing them together."""
    batch, train = render(tmp_path, monkeypatch, overlay)
    raw = next(iter(DataLoader(train, batch_size=len(train))))
    for i in (0, 7, len(train) - 1):
        single = train.gpu_transform({k: v[i : i + 1].to(DEVICE) for k, v in raw.items()})
        assert (single["pixels"][0] == batch["pixels"][i]).all()


def test_sobal_preprocessing_matches_their_code(tmp_path, monkeypatch):
    """A uint8 rounding, the 1/(1 + alpha) rescale or ImageNet statistics left on the path, or statistics
    of another condition, would train the arm on other pixels without failing. The expected frames follow
    data/single.py: the dot at peak 1, plus alpha times the noise, z-scored."""
    alpha, seed, size = 3.0, 5, 28
    train = build_toy_dot(
        tmp_path,
        monkeypatch,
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


@pytest.mark.parametrize("vary", ["episode", "frame"])
def test_noise_is_fixed_per_episode_or_redrawn_per_frame(tmp_path, monkeypatch, vary):
    """Recover the noise Z from the noisy and the clean render of the same rows. Z drawn per clip position
    instead of per episode would differ between the frames of an episode-noise clip; a pattern shared by
    all pixels or all episodes would not look uniform."""
    alpha = 1.5
    noisy = uint8_frames(render(tmp_path, monkeypatch, f"noise_{vary}")[0]["pixels"])
    clean = uint8_frames(render(tmp_path / "clean", monkeypatch)[0]["pixels"])
    z = (noisy.float() * (1 + alpha) - clean.float()) / (alpha * 255)
    within = (z[:, 1] - z[:, 0]).abs()
    assert within.mean() > 0.1 if vary == "frame" else within.max() < 0.01
    assert (z[0, 0] - z[-1, 0]).abs().mean() > 0.1
    assert 0.4 < z.mean() < 0.6


def test_wood_replaces_the_white_background_per_episode(tmp_path):
    """A crop keyed by step or by batch position, or a mask that also catches the foreground or stops
    below the threshold, would train on other pixels without failing."""
    grid = torch.arange(48, dtype=torch.uint8).reshape(6, 8)
    texture = torch.stack([grid, 255 - grid, grid], -1)
    path = tmp_path / "wood.png"
    write_png(texture.permute(2, 0, 1), str(path))
    overlay = WoodBackground(path, seed=1, threshold=245)

    frames = torch.full((2, 2, 4, 4, 3), 255, dtype=torch.uint8)
    frames[0, 0, 1, 1] = torch.tensor([10, 20, 30], dtype=torch.uint8)
    frames[0, 0, 2, 2] = torch.tensor([245, 245, 244], dtype=torch.uint8)
    frames[0, 1, 3, 3] = torch.tensor([245, 245, 245], dtype=torch.uint8)
    # (B, T) ids as every real caller passes them: both steps of an episode draw its crop.
    episode = torch.tensor([[4, 4], [9, 9]])
    out = overlay(frames, episode, torch.tensor([[0, 1], [0, 3]]))

    # The corners the release's uint64 arithmetic picks for these ids and seed 1.
    crops = [texture[0:4, 3:7], texture[1:5, 3:7]]
    white = (frames >= 245).all(-1)
    for i in range(2):
        for t in range(2):
            assert (out[i, t][white[i, t]] == crops[i][white[i, t]]).all()
    assert out[0, 0, 1, 1].tolist() == [10, 20, 30]
    assert out[0, 0, 2, 2].tolist() == [245, 245, 244]

    # The same ids in another order under other steps draw the same crops.
    again = overlay(frames.flip(0), episode.flip(0), torch.tensor([[11, 17], [21, 23]]))
    assert (again == out.flip(0)).all()
