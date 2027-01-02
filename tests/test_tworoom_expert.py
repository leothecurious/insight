"""Expert rows retain exact native transitions and episode boundaries."""

import h5py
import numpy as np
import stable_envs as snv
import torch
from stable_worldmodel.data.formats.hdf5 import HDF5Dataset

from scripts.collect_tworoom_expert import collect


def test_expert_rows_replay_and_repeat(tmp_path):
    first, second = tmp_path / "first.h5", tmp_path / "second.h5"
    collect(first, 8, 30, 3072)
    collect(second, 8, 30, 3072)
    with h5py.File(first) as a, h5py.File(second) as b:
        for key in a:
            np.testing.assert_equal(a[key][:], b[key][:])
        assert len(np.unique(a["door_position"][a["ep_offset"][:], 0])) == 8
        with snv.make("TwoRoom", num_envs=1, device="cpu", simulation_backend="torch") as env:
            for i, (offset, length) in enumerate(
                zip(a["ep_offset"][:], a["ep_len"][:], strict=True)
            ):
                rows = slice(offset, offset + length)
                positions = a["pos_agent"][rows]
                actions = a["action"][rows]
                doors = a["door_position"][rows]
                goal = a["goal_pos_agent"][offset]
                assert (positions[0, 0] < 112) == (i % 2 == 0)
                assert (positions[0, 0] < 112) != (goal[0] < 112)
                np.testing.assert_array_equal(doors, np.broadcast_to(doors[0], doors.shape))
                np.testing.assert_array_equal(a["step_idx"][rows], np.arange(length))
                assert np.isnan(actions[-1]).all()
                assert np.isfinite(actions[:-1]).all()
                env.set_variation({"door.position": doors[:1]})
                env.reset(options={"variation": [], "state": positions[0], "target_state": goal})
                outcome = env.step(torch.from_numpy(actions[None, :-1]), state=False, frames=None)
                assert bool(outcome["state_valid"].all())
                actual = snv.get_field(outcome["states"], "agent.position")[0].numpy()
                np.testing.assert_array_equal(actual, positions[1:])
    dataset = HDF5Dataset(path=first)
    row = dataset.get_row_data(8)
    assert row["episode_seed"] == dataset.get_col_data("episode_seed")[8]
    assert len(dataset[8]["episode_seed"]) == 1
