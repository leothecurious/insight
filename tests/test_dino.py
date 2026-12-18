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


def test_the_replayed_lamp_is_independent_of_the_episodes_own_actions():
    """The replay arm is a control only while its lamp does not follow the episode's own actions, and the
    coupled lamp must keep following them on dead rows too."""
    jumps = torch.randint(0, 2, (32, 24, 1), generator=torch.Generator().manual_seed(0)).float()
    flipped = jumps.clone()
    flipped[5] = 1 - flipped[5]
    lamps = {}
    for name, mode, actions in (
        ("coupled", "coupled", jumps),
        ("replay", "replay", jumps),
        ("flipped", "replay", flipped),
    ):
        with snv.make("Dino", num_envs=32, device="cpu", lamp=mode) as env:
            env.reset(seed=0)
            lamps[name] = env.step(actions, frames=None)["states", "lamp", "on"][..., 0]
    assert (lamps["coupled"] == jumps[..., 0]).all()
    assert (lamps["replay"][5] == lamps["flipped"][5]).all()
    assert (lamps["replay"] != jumps[..., 0]).any()
