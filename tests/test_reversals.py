import numpy as np
import stable_envs as snv
import torch
from stable_envs import get_field

from insight.data import reversals
from insight.envs import dino as d


def public_hearts(env_kwargs, rows, actions):
    """Hearts after each step of ``(n, 14)`` rows, run through the environment's own ``set_state`` and ``step``."""
    with snv.make("Dino", num_envs=len(rows), device="cpu", **env_kwargs) as env:
        env.reset(seed=0)
        state = env.get_state()
        for column, (_, leaf) in enumerate(d.FIELDS):
            field = get_field(state, ".".join(leaf))
            field.copy_(rows[:, column].reshape(field.shape))
        env.set_state(state)
        out = env.step(torch.as_tensor(actions, dtype=torch.float32)[..., None], frames=None)
        return torch.round(out["states", "hearts"].reshape(len(rows), -1) * d.N_HEARTS)


def test_a_reversal_pair_differs_in_one_field_and_flips_when_resimulated():
    """A pair that differed in a second field, or whose stored outcome was not the simulator's, would score
    models on a confound or on a label nothing produced."""
    bank = reversals.build(
        seed=7, target=3, cap=20000, chunk=1000, kinds=("phase_reversal", "ceiling_reversal")
    )
    assert reversals.meta(bank)["shortfall"] == {}
    for kind, column, env_kwargs in (
        ("phase_reversal", d.CACTUS_X, {}),
        ("ceiling_reversal", d.CEILING, {"ceiling": (d.CLEAR_Y + 0.01, 1.0)}),
    ):
        rows = bank["kind"] == reversals.KINDS.index(kind)
        ctx = bank["ctx"][rows]
        differs = (ctx[:, 0] != ctx[:, 1]).any(axis=(0, 1))
        assert np.flatnonzero(differs).tolist() == [column]
        hit = bank["first_hit"][rows] > 0
        assert (hit[:, 0] != hit[:, 1]).all() and (hit[:, :, 0] != hit[:, :, 1]).all()
        for world in range(2):
            for slot in range(2):
                start = torch.as_tensor(ctx[:, world, -1])
                hearts = public_hearts(env_kwargs, start, bank["schedules"][rows][:, slot])
                before = torch.round(start[:, d.HEARTS] * d.N_HEARTS)[:, None]
                assert ((hearts < before).any(1).numpy() == hit[:, world, slot]).all()


def test_a_history_has_one_donor_whatever_the_batch_order_or_kinds():
    """The replayed lamp of a history must be the same in every kind that draws on it and whatever it is
    batched with: the env's own replay shows the previous row's jump, so the recorded donor has to be a
    property of the history."""
    rng = np.random.default_rng(0)
    commands = (rng.random((30, 10)) < 0.5).astype(np.uint8)
    history = np.repeat(np.arange(30), 2)
    commands = np.repeat(commands, 2, axis=0)
    donor, donor_commands = reversals.assign_donors(commands, history)
    shuffled = rng.permutation(60)
    again, again_commands = reversals.assign_donors(commands[shuffled], history[shuffled])
    np.testing.assert_array_equal(donor[shuffled], again)
    np.testing.assert_array_equal(donor_commands[shuffled], again_commands)
    np.testing.assert_array_equal(donor[::2], donor[1::2])
    assert (donor != history).all()
    assert (donor_commands.sum(1) == commands.sum(1)).mean() > 0.9
