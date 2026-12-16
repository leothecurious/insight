"""The generalized nuisance overlays: the legacy bits kept, plus drift, walk and k tags.

Each test names the failure it would catch. The overlays are called directly on small CPU tensors, which
is the real ``__call__(frames, episode, step)`` path ``Frames`` uses; the dataset-pipeline integration of
the legacy configs is covered by ``test_nuisance.py``.
"""

import torch

from insight.data.nuisance import CornerSquare, UniformNoise

# Hard-coded from the unchanged dev draws (seed 5): the legacy episode/frame tag colours and the noised
# uint8 frames on a zero input. Checkpoints and graph results depend on these bits.
EPISODE_COLOURS = [[1, 131, 108], [226, 171, 218]]
FRAME_COLOURS = [[231, 164, 175], [25, 31, 116]]
EPISODE_NOISE = [[[1, 79], [65, 10]], [[135, 103], [131, 134]]]
FRAME_NOISE = [[[138, 99], [105, 88]], [[15, 19], [70, 19]]]


def test_legacy_overlays_keep_their_bits():
    """A change to the episode/frame draw path would silently alter the frames checkpoints were trained on."""
    episode, step = torch.tensor([0, 1]), torch.tensor([3, 7])
    assert CornerSquare(5, "episode", 5).colour(episode).tolist() == EPISODE_COLOURS
    assert CornerSquare(5, "frame", 5).colour(episode, step).tolist() == FRAME_COLOURS

    tagged = CornerSquare(5, "episode", 5)(torch.zeros(2, 8, 8, 3, dtype=torch.uint8), episode)
    for i, colour in enumerate(EPISODE_COLOURS):
        assert tagged[i, :5, :5].eq(torch.tensor(colour, dtype=torch.uint8)).all()

    noised = UniformNoise(1.5, "episode", 5)(torch.zeros(2, 2, 2, 3, dtype=torch.uint8), episode)
    for i, expected in enumerate(EPISODE_NOISE):
        assert noised[i, :, :, 0].tolist() == expected
    assert (noised[0, :, :, 0] == noised[0, :, :, 1]).all()  # Z is shared by the three channels

    noised = UniformNoise(1.5, "frame", 5)(
        torch.zeros(2, 2, 2, 3, dtype=torch.uint8), episode, step
    )
    for i, expected in enumerate(FRAME_NOISE):
        assert noised[i, :, :, 0].tolist() == expected


def test_state_depends_only_on_episode_and_step():
    """Drawing a row alone or inside a batch must agree: frames are keyed by (seed, episode, step), not position."""
    # int32 ids, as collect.py stores them, and a step-0 row beside nonzero steps: a state that read the
    # batch's longest step, or that overflowed an int32 episode, would differ here.
    episode = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    step = torch.tensor([[0, 6], [7, 8]], dtype=torch.int32)
    cases = [
        CornerSquare(5, "episode", 5),
        CornerSquare(5, "frame", 5),
        CornerSquare(5, "drift", 5, rate=2.0),
        CornerSquare(5, "walk", 5, sigma=2.0),
        UniformNoise(1.5, "drift", 5, rate=0.01),
        UniformNoise(1.5, "walk", 5, sigma=0.01),
    ]
    for overlay in cases:
        is_tag = isinstance(overlay, CornerSquare)
        full = overlay.state(episode, step) if is_tag else overlay.pattern(episode, step, 4, 4)
        for i, j in ((0, 0), (0, 1), (1, 1)):
            e = episode[i : i + 1, j : j + 1]
            s = step[i : i + 1, j : j + 1]
            single = overlay.state(e, s) if is_tag else overlay.pattern(e, s, 4, 4)
            assert (full[i : i + 1, j : j + 1] == single).all(), (
                type(overlay).__name__,
                overlay.vary,
                i,
                j,
            )


def test_drift_moves_the_state_by_the_episode_velocity():
    """A drift state that did not advance by its per-episode velocity would not be deterministic drift."""
    overlay = CornerSquare(5, "drift", 5, rate=3.0)
    episode = torch.tensor([0, 1, 2])
    velocity = overlay.velocity(episode)
    base = overlay.state(episode, torch.zeros(3, dtype=torch.long))
    for t in (1, 4, 9):
        moved = overlay.state(episode, torch.full((3,), t, dtype=torch.long))
        # state(t) - state(0) == t * velocity, and each step adds exactly the velocity (float32 rounding).
        torch.testing.assert_close(moved - base, t * velocity, rtol=0, atol=1e-4)
        nxt = overlay.state(episode, torch.full((3,), t + 1, dtype=torch.long))
        torch.testing.assert_close(nxt - moved, velocity, rtol=0, atol=1e-4)


def test_walk_increments_have_the_configured_sigma():
    """A walk whose increments were not N(0, sigma^2), or that leaked across episodes, would mis-train the arm."""
    sigma = 4.0
    overlay = CornerSquare(5, "walk", 7, sigma=sigma)  # k = 1: three independent channel walks
    steps = torch.arange(1, 201)
    states = overlay.state(torch.full((200,), 10), steps)  # (200, 1, 3)
    increments = states[1:] - states[:-1]  # (199, 1, 3), each ~ N(0, sigma^2)
    torch.testing.assert_close(
        increments.float().std(dim=0), torch.full((1, 3), sigma), rtol=0, atol=0.6
    )
    assert increments.float().mean().abs() < 0.6
    # The increments are keyed to the episode: another episode walks differently.
    other = overlay.state(torch.full((200,), 11), steps)
    assert not (states == other).all()

    # A tag's increments do not depend on the other tags being there, and each tag walks at sigma.
    steps = torch.arange(1, 101)
    episode = torch.full((100,), 10)
    one = CornerSquare(5, "walk", 7, sigma=sigma, positions=[[0, 0]])
    two = CornerSquare(5, "walk", 7, sigma=sigma, positions=[[0, 0], [16, 0]])
    assert torch.equal(one.state(episode, steps), two.state(episode, steps)[:, :1])
    increments = (two.state(episode, steps)[1:] - two.state(episode, steps)[:-1]).float()
    torch.testing.assert_close(increments.std(dim=0), torch.full((2, 3), sigma), rtol=0, atol=0.8)
    assert not (increments[:, 0] == increments[:, 1]).all()
