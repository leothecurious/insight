"""Recorded door geometry must survive collection, drawing and simulator resets."""

import h5py
import numpy as np
import stable_envs as snv
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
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
        lengths, offsets = f["ep_len"][:], f["ep_offset"][:]
        all_doors, all_pos, all_actions = f["door_position"][:], f["pos_agent"][:], f["action"][:]
    assert len(np.unique(all_doors[offsets, 0])) == 8
    for offset, length in zip(offsets, lengths, strict=True):
        np.testing.assert_array_equal(
            all_doors[offset : offset + length],
            np.broadcast_to(all_doors[offset], (length, 3)),
        )
        assert np.isnan(all_actions[offset + length - 1]).all()
    full = offsets[lengths == 9][:2]
    assert len(full) == 2
    doors = np.stack([all_doors[offset : offset + 9] for offset in full])
    pos = np.stack([all_pos[offset : offset + 9] for offset in full])
    actions = np.stack([all_actions[offset : offset + 9] for offset in full])

    env = snv.TwoRoom(num_envs=1, device="cpu", simulation_backend="torch")
    variation = {"door.position": doors[0, 0:1]}
    env.set_variation(variation)
    # Without a goal the env draws one, and an episode that starts near it ends early.
    goal = np.array([200.0, 20.0], np.float32)
    assert np.linalg.norm(pos[0] - goal, axis=-1).min() > 50
    env.reset(options={"state": pos[0, 0], "target_state": goal})
    out = env.step(torch.as_tensor(actions[0, :8])[None], frames=None)
    actual = snv.get_field(out["states"], "agent.position").numpy()[0]
    np.testing.assert_allclose(actual, pos[0, 1:], atol=1e-5)
    # A recorded door center must place its opening in the frame, not the default opening.
    first, last = all_doors[offsets][np.argsort(all_doors[offsets, 0])][[0, -1]]
    assert last[0] - first[0] > 30
    batch = {
        "pos_agent": torch.tensor([[[30.0, 30.0]], [[30.0, 30.0]]]),
        "door_position": torch.from_numpy(np.stack([first, last]))[:, None],
    }
    rendered = frames.draw(batch)
    opening_row = int(first[0] / 2)
    assert rendered[0, 0, opening_row, 56, 0] > 200
    assert rendered[1, 0, opening_row, 56, 0] < 50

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
