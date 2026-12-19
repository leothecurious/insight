from pathlib import Path

import h5py
import pytest
import stable_envs as snv
import torch
from hydra import compose, initialize_config_dir
from stable_envs.testing import conformance

import insight.envs  # noqa: F401
from insight.data.build import build
from insight.data.collect import KWARGS_ATTR, collect
from insight.data.frames import Frames
from insight.envs.dino import FIELDS
from insight.policies.bernoulli import Bernoulli

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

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


def test_the_knobs_leave_the_start_stream_of_the_other_fields_alone():
    """A decoy or ceiling dataset must hold the episodes of the knob-free dataset of the same seed, or a
    contrast between them is confounded by different starts; knob draws that came before the warm-up
    would shift every later draw, on every reset."""
    starts = {}
    for name, knobs in (
        ("off", {}),
        ("on", {"decoy": True, "ceiling": (0.75, 0.95), "lamp": "coupled"}),
    ):
        with snv.make("Dino", num_envs=64, device="cpu", **knobs) as env:
            first = env.reset(seed=0)
            second = env.reset()
            if knobs:
                assert (first["lamp", "on"] == 0).all()  # no action precedes row 0
            starts[name] = [{leaf: s[leaf] for _, leaf in FIELDS[:10]} for s in (first, second)]
    for off, on in zip(starts["off"], starts["on"], strict=True):
        for leaf in off:
            assert (off[leaf] == on[leaf]).all(), leaf


def test_a_dataset_is_not_drawn_with_other_knobs_than_it_was_collected_with(tmp_path, monkeypatch):
    """A file collected with a ceiling and drawn without one keeps the capped physics but shows no bar,
    and nothing downstream would say so."""
    monkeypatch.setenv("STABLEWM_HOME", str(tmp_path))
    with initialize_config_dir(str(CONFIGS), version_base=None):
        cfg = compose(
            "train",
            overrides=["paths.data=null", "data=dino", "data.frames.kwargs.ceiling=[0.75,0.95]"],
        )
    frames = Frames(cfg.data.frames, cfg.data.ids)
    for name in (cfg.data.dataset.name, cfg.data.split.val.name):
        collect(tmp_path / "datasets" / name, frames, Bernoulli(), 4, 6, 0, 0, 4)
    build(cfg.data, seed=0)
    cfg.data.frames.kwargs.ceiling = None
    with pytest.raises(ValueError, match="collected with env kwargs"):
        build(cfg.data, seed=0)


def test_a_file_without_recorded_kwargs_loads_as_knobs_off(tmp_path, monkeypatch):
    """Files collected before the kwargs were recorded hold the knob-free game; they load for a spec
    with every knob off and are refused by one with a knob on."""
    monkeypatch.setenv("STABLEWM_HOME", str(tmp_path))
    with initialize_config_dir(str(CONFIGS), version_base=None):
        cfg = compose("train", overrides=["paths.data=null", "data=dino"])
    frames = Frames(cfg.data.frames, cfg.data.ids)
    for name in (cfg.data.dataset.name, cfg.data.split.val.name):
        path = tmp_path / "datasets" / name
        collect(path, frames, Bernoulli(), 4, 6, 0, 0, 4)
        with h5py.File(path, "a") as f:
            del f.attrs[KWARGS_ATTR]
    build(cfg.data, seed=0)
    cfg.data.frames.kwargs.ceiling = [0.75, 0.95]
    with pytest.raises(ValueError, match="collected with env kwargs"):
        build(cfg.data, seed=0)
