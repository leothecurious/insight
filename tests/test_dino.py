import pytest
import stable_envs as snv
import torch
from stable_envs.testing import conformance

import insight.envs  # noqa: F401

KNOBS = {"decoy": True, "ceiling": (0.75, 0.95), "lamp": "coupled", "cloud_scale": 1.5}


@pytest.mark.parametrize("knobs", [{}, KNOBS], ids=["off", "knobs"])
def test_dino_conforms_to_the_renderer_checks(knobs):
    """The checks stable-envs runs on its own classes: a frame that depended on the batch it was drawn
    in, or a State field that is declared drawn and changes no pixel (a knob without its drawing),
    would pass silently through training."""
    with snv.make("Dino", num_envs=4, device="cpu", **knobs) as env:
        assert conformance.check_batch_invariance(env)["max_abs_diff"] == 0
        assert conformance.check_determinism(env)["identical"]
        assert conformance.check_state_dims_matter(env)["dead_dims"] == []


def test_the_physics_ignore_the_render_size():
    """The release's collision constants follow the sprite size, so an env built at another render size
    would step differently and its datasets would not be comparable."""
    states = []
    for size in (64, 112):
        with snv.make("Dino", num_envs=32, device="cpu", size=size, **KNOBS) as env:
            env.reset(seed=0)
            jumps = torch.randint(0, 2, (32, 24, 1), generator=torch.Generator().manual_seed(0))
            states.append(env.step(jumps.float(), frames=None)["state"])
    assert (states[0] == states[1]).all()


def test_the_lamp_replay_ignores_the_actions_that_the_coupled_lamp_shows():
    """The replay arm is a control only while its lamp is independent of the episode's actions."""
    jumps = torch.randint(0, 2, (32, 24, 1), generator=torch.Generator().manual_seed(0)).float()
    lamps = {}
    for mode, actions in (("coupled", jumps), ("replay", jumps), ("replay_flipped", 1 - jumps)):
        with snv.make("Dino", num_envs=32, device="cpu", lamp=mode.split("_")[0]) as env:
            start = env.reset(seed=0)
            start["hearts"] = torch.ones_like(start["hearts"])  # a dead row holds still
            env.set_state(start)
            lamps[mode] = env.step(actions, frames=None)["states", "lamp", "on"][..., 0]
    assert (lamps["coupled"] == jumps[..., 0]).all()
    assert (lamps["replay"] == lamps["replay_flipped"]).all()
    assert (lamps["replay"] != jumps[..., 0]).any()
