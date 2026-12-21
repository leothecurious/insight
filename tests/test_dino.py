from pathlib import Path

import numpy as np
import pytest
import stable_envs as snv
import torch
from hydra import compose, initialize_config_dir
from stable_envs.testing import conformance

import insight.envs  # noqa: F401
from insight.data.build import build
from insight.data.collect import collect
from insight.data.frames import Frames
from insight.envs.dino import CEILING, DINO_Y, FIELDS
from insight.metrics.data import side
from insight.policies.bernoulli import Bernoulli

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

KNOBS = {"decoy": True, "ceiling": (0.75, 0.95), "lamp": "coupled", "cloud_scale": 1.5}


def test_dino_conforms_to_the_renderer_checks():
    """The checks stable-envs runs on its own classes: a frame that depended on the batch it was drawn
    in, or a State field that is declared drawn and changes no pixel (a knob without its drawing),
    would pass silently through training."""
    with snv.make("Dino", num_envs=4, device="cpu", **KNOBS) as env:
        assert conformance.check_batch_invariance(env)["max_abs_diff"] == 0
        assert conformance.check_determinism(env)["identical"]
        assert conformance.check_state_dims_matter(env)["dead_dims"] == []


def test_the_replayed_lamp_is_independent_of_the_episodes_own_actions():
    """The replay arm is a control only while its lamp shows another episode's jumps, and the coupled
    lamp must keep following its own on dead rows too."""
    jumps = torch.randint(0, 2, (32, 24, 1), generator=torch.Generator().manual_seed(0)).float()
    for mode, shown in (("coupled", jumps), ("replay", jumps.roll(1, 0))):
        with snv.make("Dino", num_envs=32, device="cpu", lamp=mode) as env:
            env.reset(seed=0)
            lamp = env.step(jumps, frames=None)["states", "lamp", "on"]
        assert (lamp[..., 0] == shown[..., 0]).all(), mode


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


def test_a_ceiling_dataset_is_drawn_with_its_knobs_and_leaves_out_starts_above_the_lowest_bar(
    tmp_path, monkeypatch
):
    """A file collected with a ceiling and drawn without one keeps the capped physics but shows no bar, and
    the first step clamps a runner that starts above the lowest bar, so those episodes must be absent from
    every side that evaluation and scaler fits read; nothing downstream would say either."""
    monkeypatch.setenv("STABLEWM_HOME", str(tmp_path))
    levels = [0.8, 0.86, 0.95, 0.995]
    with initialize_config_dir(str(CONFIGS), version_base=None):
        cfg = compose(
            "train",
            overrides=[
                "paths.data=null",
                "data=dino",
                "data.frames.kwargs.ceiling=[0.75,0.995]",
                f"+data.frames.kwargs.ceiling_levels={levels}",
            ],
        )
    frames = Frames(cfg.data.frames, cfg.data.ids)
    for name in (cfg.data.dataset.name, cfg.data.split.val.name):
        collect(tmp_path / "datasets" / name, frames, Bernoulli(), 64, 6, 0, 0, 64)
    for side_set in build(cfg.data, seed=0):
        dataset, episodes = side(side_set)
        state = dataset.get_col_data("state")
        first = state[dataset.offsets, DINO_Y]
        assert 0 < len(episodes) < 64
        assert set(episodes) == set(np.flatnonzero(first <= np.float32(0.8)))
        assert np.allclose(np.unique(state[:, CEILING]), levels)
    cfg.data.frames.kwargs.ceiling = None
    with pytest.raises(ValueError, match="collected with env kwargs"):
        build(cfg.data, seed=0)
