import numpy as np
import pytest
import stable_envs as snv
import torch
from stable_envs import get_field

from insight.data import reversals
from insight.envs import dino as d
from insight.metrics import reversals as scoring


@pytest.fixture(scope="module")
def bank():
    return reversals.build(
        seed=7, horizon=14, per_template=1, per_press=1, stress=0, capped=(True,)
    )


def public_hearts(rows, actions):
    """Hearts after each step of ``(n, 14)`` rows, run through the environment's own ``set_state`` and ``step``."""
    kwargs = {"ceiling": (reversals.LOWEST, 1.0)}
    with snv.make("Dino", num_envs=len(rows), device="cpu", **kwargs) as env:
        env.reset(seed=0)
        state = env.get_state()
        for column, (_, leaf) in enumerate(d.FIELDS):
            field = get_field(state, ".".join(leaf))
            field.copy_(rows[:, column].reshape(field.shape))
        env.set_state(state)
        out = env.step(torch.as_tensor(actions, dtype=torch.float32)[..., None], frames=None)
        return torch.round(out["states", "hearts"].reshape(len(rows), -1) * d.N_HEARTS)


def test_the_safe_schedule_flips_for_every_motion_the_frames_allow(bank):
    """A label that held only at the drawn subpixel motion, or that the simulator did not produce, would score models
    on something their frames do not show."""
    part = reversals.section(bank, "decision_capped")
    crossed = part["kind"] == 0
    assert crossed.sum() >= 10
    ctx = torch.as_tensor(part["ctx"][crossed]).flatten(0, 1)
    own = torch.as_tensor(np.repeat(part["ctx_actions"][crossed], 4, 0))
    env = reversals.environment(True)

    def columns(rows):
        return torch.round(rows[..., d.CACTUS_X] * reversals.SIZE - reversals.CACTUS_PX / 2)

    for shift, change in (
        (0.0, 0.0),
        (0.4, 0.2),
        (0.4, 0.4),
        (-0.4, -0.3),
        (-0.4, -0.2),
    ):  # px, px per step
        start = ctx[:, 0].clone()
        start[:, d.CACTUS_X] += shift / reversals.SIZE
        start[:, d.CACTUS_V] += change / np.ptp(reversals.SPEEDS)
        moved = reversals.context(env, start, own)
        alike = (columns(moved) == columns(ctx)).all(1)
        alike &= (start[:, d.CACTUS_V] >= 0) & (start[:, d.CACTUS_V] <= 1)
        assert alike.any()
        for slot in range(2):
            plans = np.repeat(part["schedules"][crossed][:, slot], 4, 0)
            before = torch.round(moved[:, -1, d.HEARTS] * d.N_HEARTS)[:, None]
            lost = (public_hearts(moved[:, -1], plans) < before).any(1).reshape(-1, 4).numpy()
            stored = part["first_hit"][crossed][:, :, slot] > 0
            kept = alike.reshape(-1, 4).numpy()
            np.testing.assert_array_equal(lost[kept], stored[kept])
            np.testing.assert_array_equal(stored, stored[:, :1] ^ [[False, True, True, False]])


class Oracle:
    """A roller whose embedding is the simulator's own state."""

    def rollout(self, ctx, own, candidates):
        env = reversals.environment(True)
        n, k = candidates.shape[:2]
        ctx = torch.as_tensor(ctx).repeat_interleave(k, 0)
        plans = torch.as_tensor(candidates).flatten(0, 1)
        rows = reversals.simulate(env, ctx[:, -1], plans)
        return torch.cat([ctx, rows], 1).unflatten(0, (n, k)).numpy()

    def encode(self, rows):
        return torch.as_tensor(rows).numpy()

    def pixels(self, rows):
        return torch.as_tensor(rows)[..., None, None]


class Height:
    def predict(self, z):
        return z[:, d.DINO_Y]


class Hearts:
    classes_ = np.arange(d.N_HEARTS + 1)

    def predict_proba(self, z):
        return np.eye(d.N_HEARTS + 1)[np.rint(z[:, d.HEARTS] * d.N_HEARTS).astype(int)]


def test_a_model_that_predicts_the_simulator_scores_perfectly(bank):
    """A prediction read one step off, or a command shifted against its frame, would still give plausible scores."""
    readout = {"dino_y": Height(), "classifier": Hearts(), "rollout_classifier": Hearts()}
    press = reversals.section(bank, "press_capped")
    effects = scoring._press_effects(Oracle(), press, readout, "off")
    true = press["height"][..., 0] - press["height"][..., 1]
    assert np.abs(true).max() > 0.4
    for fork in ("original", "fresh", "real"):
        np.testing.assert_allclose(effects[fork], true, atol=1e-5)
    part = reversals.section(bank, "decision_capped")
    risks, heights, _ = scoring._decision_risks(Oracle(), part, readout, "off")
    decided = part["kind"] != reversals.KINDS.index("no_effect")
    hits = part["first_hit"] > 0
    for name in ("model", "real"):
        assert scoring.correct(risks[name], hits)[0][decided].all()
    np.testing.assert_allclose(heights, part["end"][..., d.DINO_Y], atol=1e-5)
