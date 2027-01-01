"""Recorded door geometry must survive collection, drawing and simulator resets."""

import h5py
import numpy as np
import stable_envs as snv
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torchvision.transforms import functional as TF
from toy import CONFIGS

from insight.data.collect import collect
from insight.data.frames import Frames
from insight.planning.task import Task
from insight.policies.von_mises import VonMisesHeading


def test_recorded_door_controls_render_and_eval(tmp_path):
    with initialize_config_dir(str(CONFIGS), version_base=None):
        cfg = compose("train", overrides=["data=tworoom_random_door", "img_size=112"])
    frames = Frames(OmegaConf.to_container(cfg.data.frames, resolve=True), dict(cfg.data.ids))
    path = tmp_path / "doors.h5"
    collect(path, frames, VonMisesHeading(), 8, 8, 17, 0, 8)
    with h5py.File(path) as f:
        doors = f["door_position"][:].reshape(8, 9, 3)
        pos = f["pos_agent"][:].reshape(8, 9, 2)
        actions = f["action"][:].reshape(8, 9, 2)
    assert len(np.unique(doors[:, 0, 0])) == 8
    np.testing.assert_array_equal(doors, np.broadcast_to(doors[:, :1], doors.shape))

    env = snv.TwoRoom(num_envs=1, device="cpu", simulation_backend="torch")
    variation = {"door.position": doors[0, 0:1]}
    env.set_variation(variation)
    state = env.reset(options={"state": pos[0, 0]})
    out = env.step(torch.as_tensor(actions[0, :8])[None], frames=None)
    actual = snv.get_field(out["states"], "agent.position").numpy()[0]
    np.testing.assert_allclose(actual, pos[0, 1:], atol=1e-5)
    batch = {"pos_agent": torch.from_numpy(pos[:2]), "door_position": torch.from_numpy(doors[:2])}
    rendered = frames.draw(batch)
    for i in range(2):
        state = env.reset(options={"state": pos[i, 0]})
        expected = env.render(state, variation={"door.position": doors[i, 0:1]})
        expected = TF.resize(expected.permute(0, 3, 1, 2), [112, 112]).permute(0, 2, 3, 1)
        assert torch.equal(rendered[i, 0], expected[0])

    task = Task(frames, OmegaConf.to_container(cfg.data.eval), frames_device="cpu")
    start = {"pos_agent": np.array([90, 49]), "door_position": np.full(3, 49, np.float32)}
    goal = {"goal_pos_agent": np.array([140, 49]), "goal_door_position": start["door_position"]}
    options = task.reset_options_from_dataset(start, goal)
    task.reset(options=options)
    for _ in range(8):
        task.step(np.array([1, 0]))
    through = task._observation(task._state)["state"][0]
    start["door_position"] = np.full(3, 150, np.float32)
    goal["goal_door_position"] = start["door_position"]
    options = task.reset_options_from_dataset(start, goal)
    task.reset(options=options)
    for _ in range(8):
        task.step(np.array([1, 0]))
    blocked = task._observation(task._state)["state"][0]
    assert through > 112 > blocked
    task.close()
    env.close()
