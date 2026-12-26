from pathlib import Path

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
        seed=7, horizon=14, per_template=1, per_press=1, timings=2, stress=0, capped=(True,)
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
    """A label that held only at the drawn subpixel motion, that the simulator did not produce, or that is read before the
    last scheduled press, where the two candidates differ in count or last press, would score models on something their
    frames do not show."""
    part = reversals.section(bank, "decision_capped")
    steps = np.arange(1, part["schedules"].shape[-1] + 1)
    prefix = part["schedules"] * (steps <= part["endpoint"][:, None, None])
    assert (part["endpoint"] >= part["settled"]).all()
    assert (prefix == part["schedules"]).all()
    assert (prefix.sum(-1)[:, 0] == prefix.sum(-1)[:, 1]).all()
    assert (prefix[:, 0] != prefix[:, 1]).any(-1).all()
    crossed = part["kind"] == 0
    assert crossed.sum() >= 10
    ctx = torch.as_tensor(part["ctx"][crossed]).flatten(0, 1)
    own = torch.as_tensor(np.repeat(part["ctx_actions"][crossed], 4, 0))
    env = reversals.environment(True)
    endpoint = np.repeat(part["endpoint"][crossed], 4)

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
            before = torch.round(moved[:, -1, d.HEARTS] * d.N_HEARTS)
            hearts = public_hearts(moved[:, -1], plans)[torch.arange(len(plans)), endpoint - 1]
            lost = (hearts < before).reshape(-1, 4).numpy()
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


class LampedHeight:
    """A height readout that also depends on the lamp, as a probe of frames that show it does."""

    def predict(self, z):
        return z[:, d.DINO_Y] * (1 + z[:, d.LAMP])


class Hearts:
    classes_ = np.arange(d.N_HEARTS + 1)

    def predict_proba(self, z):
        return np.eye(d.N_HEARTS + 1)[np.rint(z[:, d.HEARTS] * d.N_HEARTS).astype(int)]


def test_a_model_that_predicts_the_simulator_scores_perfectly(bank):
    """A prediction read one step off, a command shifted against its frame, or the lamp of a real frame one step early,
    from another case's donor or from the other branch would still give plausible scores. A height read that depends on
    the lamp shows the last three under the coupled and the replayed lamp."""
    readout = {"dino_y": Height(), "classifier": Hearts(), "rollout_classifier": Hearts()}
    press = reversals.section(bank, "press_capped")
    effects = scoring._press_effects(Oracle(), press, readout, "off", True)
    true = press["height"][..., 0] - press["height"][..., 1]
    assert np.abs(true).max() > 0.4
    for fork in ("original", "fresh", "real"):
        np.testing.assert_allclose(effects[fork], true, atol=1e-5)
    # A common offset in the paired embeddings could preserve all height effects.
    for extract in (scoring.original_press_embeddings, scoring.fresh_press_embeddings):
        z = extract(Oracle(), press, "off")
        np.testing.assert_allclose(z[..., d.DINO_Y], press["height"], atol=1e-5)
    z = scoring.real_press_embeddings(Oracle(), press, "off", True)
    np.testing.assert_allclose(z[..., d.DINO_Y], press["height"], atol=1e-5)
    part = reversals.section(bank, "decision_capped")
    risks, heights, _ = scoring._decision_risks(Oracle(), part, readout, "off")
    decided = part["kind"] != reversals.KINDS.index("no_effect")
    hits = part["first_hit"] > 0
    for name in ("model", "real"):
        assert scoring.correct(risks[name], hits)[0][decided].all()
    np.testing.assert_allclose(heights, part["end"][..., d.DINO_Y], atol=1e-5)
    n, step = len(press["family"]), press["step"]
    donor = press["donor"][np.arange(n)[:, None], step + 1][:, None]
    jump, wait = press["height"][..., 0], press["height"][..., 1]
    for lamp, (lit_jump, lit_wait) in {"coupled": (1, 0), "replay": (donor, donor)}.items():
        read = scoring._press_effects(Oracle(), press, {"dino_y": LampedHeight()}, lamp, True)
        np.testing.assert_allclose(
            read["real"], (1 + lit_jump) * jump - (1 + lit_wait) * wait, atol=1e-5
        )


def test_every_fork_has_both_signs_and_no_constant_interaction_wins(bank):
    """Cases whose interaction has one sign let a constant interaction, or a timer that cannot tell the two runner
    states apart, solve the decisive press."""
    press = reversals.section(bank, "press_capped")
    decisive = press["stratum"][0].tolist().index(reversals.STRATA.index("decisive"))
    true = press["height"][..., 0] - press["height"][..., 1]
    interaction = true[:, ::2, decisive] - true[:, 1::2, decisive]
    np.testing.assert_allclose(interaction[:, 0], -interaction[:, 1], atol=1e-5)
    assert (np.abs(interaction) > 0.4).all()
    constant = np.zeros_like(true)
    constant[:, ::2] = reversals.ACTS
    scored = {
        k: scoring.score_presses(press, {"f": v})
        for k, v in (("true", true), ("constant", constant))
    }
    balanced = {k: v["decisive"]["f"]["balanced"] for k, v in scored.items()}
    assert balanced["true"]["sign_correct"] == 1
    assert balanced["constant"]["sign_correct"] == 0.5
    assert balanced["constant"]["rmse"] >= balanced["constant"]["zero_rmse"] - 1e-9


def test_discrete_rollout_head_uses_training_support(bank, monkeypatch):
    """The rollout readout must see the same ceiling support and start filter as training."""
    levels = [0.8, 0.86, 0.95, 0.995]

    class Recorder:
        def rollout(self, rows, own, candidates):
            self.starts = rows[:, 0]
            return np.zeros((len(rows), 1, 3 + candidates.shape[-1], 2))

    monkeypatch.setattr(scoring, "fit_classifier", lambda x, y: (x, y))
    roller = Recorder()
    x, y = scoring.rollout_head(roller, [0.8, 0.995], 8, 256, 0, "off", levels)
    assert len(x) == len(y) == 256
    assert (roller.starts[:, d.DINO_Y] <= min(levels)).all()
    observed = roller.starts[:, d.CEILING].numpy()
    assert np.isclose(observed[:, None], levels, rtol=0, atol=1e-6).any(1).all()
    assert all(np.isclose(observed, level).any() for level in levels)

    continuous = Recorder()
    x, y = scoring.rollout_head(continuous, [0.8, 0.995], 8, 256, 0, "off")
    assert len(x) == len(y) == 256
    assert (continuous.starts[:, d.DINO_Y] <= 0.8).all()
    bars = continuous.starts[:, d.CEILING].numpy()
    assert ((bars >= 0.8) & (bars <= 0.995)).all()
    assert (~np.isclose(bars[:, None], levels, rtol=0, atol=1e-6).any(1)).any()

    frames = {"size": reversals.SIZE, "kwargs": {"ceiling": [0.8, 0.995], "ceiling_levels": levels}}
    assert scoring.check_frames(frames, ["off"], bank) == "capped"
    unsupported = dict(bank)
    unsupported["press_capped.ceilings"] = bank["press_capped.ceilings"].copy()
    unsupported["press_capped.ceilings"].flat[0] = 0.9
    with pytest.raises(ValueError, match="trained levels"):
        scoring.check_frames(frames, ["off"], unsupported)


def test_display_renderer_uses_requested_lamp(bank):
    """The same physical rows render identically off, whatever the training display."""
    import stable_pretraining as spt
    from omegaconf import OmegaConf
    from stable_pretraining.data import dataset_stats, gpu_transforms

    from insight.data.frames import Frames

    cfg = OmegaConf.load(Path(__file__).parents[1] / "configs/data/dino.yaml")
    cfg.frames.size = reversals.SIZE
    ids = OmegaConf.to_container(cfg.ids)
    spec = OmegaConf.to_container(cfg.frames, resolve=True)
    rows = torch.as_tensor(reversals.section(bank, "decision_capped")["ctx"][:1, 0])
    own = torch.tensor([[0, 1]])
    donor = 1 - own

    def roller(lamp):
        spec["kwargs"]["lamp"] = lamp
        transform = spt.data.GPUCompose(
            [
                Frames(spec.copy() | {"kwargs": spec["kwargs"].copy()}, ids),
                gpu_transforms.GPUNormalize(
                    **dataset_stats.ImageNet, source="pixels", target="pixels"
                ),
            ],
            compile=False,
        )
        return scoring.Roller(None, transform, None, ids, "cpu", 4)

    off, native = roller(None), roller("coupled")
    off_rows = scoring.display(rows, own, donor, "off")
    expected = off.pixels(off_rows)
    assert torch.equal(native.for_condition("off").pixels(off_rows), expected)
    assert torch.equal(off.for_condition("off").pixels(off_rows), expected)
    coupled = scoring.display(rows, own, donor, "coupled")
    assert torch.equal(native.for_condition("coupled").pixels(coupled), native.pixels(coupled))
    assert torch.equal(off.for_condition("coupled").pixels(coupled), native.pixels(coupled))
    assert not torch.equal(native.pixels(coupled), expected)
    assert torch.equal(
        native.for_condition("off").pixels(scoring.display(rows, donor, own, "off")), expected
    )


def test_display_override_must_match_native(bank):
    from types import SimpleNamespace

    frames = {"size": reversals.SIZE, "kwargs": {"lamp": None}}
    with pytest.raises(ValueError, match="does not match the native"):
        scoring.measure(
            None,
            SimpleNamespace(embedding="projector"),
            bank,
            None,
            None,
            None,
            frames,
            lamps=("off", "coupled"),
            display="coupled",
        )
