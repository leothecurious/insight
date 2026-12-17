import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from stable_worldmodel.data import HDF5Writer
from stable_worldmodel.policy import RandomPolicy

from insight.data.frames import Frames

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
sys.path.insert(0, str(CONFIGS.parent / "scripts"))

import eval as eval_script  # scripts/ is not a package


def test_eval_plans_the_rows_the_global_episode_ids_name(tmp_path, monkeypatch):
    """Held-out eval: every task plans the row its recorded global episode id and start name.

    The collector offsets episode ids across splits, so a held-out file's ids start above zero,
    while ``load_chunk`` takes episode positions in the file. Passing the ids as positions reads
    another episode's rows or fails; the planner then sees frames no recorded task stands for.
    """
    episodes, rows, first, offset = 3, 28, 100, 25
    steps = np.arange(rows)
    heldout = tmp_path / "heldout.h5"
    with HDF5Writer(heldout) as writer:
        writer.write_episodes(
            [
                {
                    "action": np.zeros((rows, 2), np.float32),
                    # x moves with the step, y with the episode: every row draws a distinct frame.
                    "pos_agent": np.stack([30 + 6 * steps, 40 + 12 * i + 3 * steps], -1).astype(
                        np.float32
                    ),
                    "ep_idx": np.full(rows, first + i, np.int32),
                    "step_idx": steps.astype(np.int64),
                }
                for i in range(episodes)
            ]
        )

    run_dir = tmp_path / "checkpoints" / "heldout_eval"
    run_dir.mkdir(parents=True)
    with initialize_config_dir(str(CONFIGS), version_base=None):
        train_cfg = compose(
            "train",
            overrides=[
                "data=tworoom",
                # The tag keys on the episode id, so the frames fix the ids that reach the overlay.
                "+nuisance=tag_episode",
                "run=heldout_eval",
                f"paths.data={tmp_path}",
                f"paths.runs={tmp_path}",
            ],
        )
        cfg = compose(
            "eval",
            overrides=[
                "run=heldout_eval",
                "weights=random",
                f"paths.data={tmp_path}",
                f"paths.runs={tmp_path}",
                f"dataset={heldout}",
                f"num_eval={episodes * (rows - offset)}",  # every valid start step
                f"goal_offset_steps={offset}",
                "eval_budget=25",
                "render_device=cpu",
            ],
        )
    OmegaConf.save(train_cfg, run_dir / "config.yaml", resolve=True)

    # The planner's first call carries the reset infos: each env's start frame, goal frame and
    # state, in task order.
    seen = {}
    original = RandomPolicy.get_action

    def record(policy, infos, **kwargs):
        if not seen:
            seen.update({k: np.array(v) for k, v in infos.items() if isinstance(v, np.ndarray)})
        return original(policy, infos, **kwargs)

    monkeypatch.setattr(RandomPolicy, "get_action", record)
    eval_script.evaluate(cfg)

    result = json.loads((run_dir / "eval_results.jsonl").read_text().splitlines()[-1])
    tasks = result["tasks"]
    expected = [(first + i, start) for i in range(episodes) for start in range(rows - offset)]
    assert [(t["episode"], t["start"]) for t in tasks] == expected
    assert [t["goal"] for t in tasks] == [start + offset for _, start in expected]
    assert [t["seed"] for t in tasks] == [cfg.seed] * len(tasks)

    # The rows the ids name, read back from the file by id.
    with h5py.File(heldout) as f:
        file_ids, file_steps, file_positions = f["ep_idx"][:], f["step_idx"][:], f["pos_agent"][:]

    def row_of(episode, step):
        (i,) = np.nonzero((file_ids == episode) & (file_steps == step))
        return file_positions[i[0]]

    # Each task's frames equal its row's render, drawn independently of the eval path.
    frames = Frames(
        OmegaConf.to_container(train_cfg.data.frames, resolve=True),
        OmegaConf.to_container(train_cfg.data.ids),
    )

    def render(position, episode, step):
        batch = {
            "pos_agent": torch.tensor(position, dtype=torch.float32)[None, None],
            train_cfg.data.ids.episode: torch.tensor([[episode]]),
            train_cfg.data.ids.step: torch.tensor([[step]]),
        }
        return frames.draw(batch)[0, 0].numpy()

    for i, task in enumerate(tasks):
        start_row = row_of(task["episode"], task["start"])
        goal_row = row_of(task["episode"], task["goal"])
        np.testing.assert_array_equal(
            seen["pixels"][i, 0], render(start_row, task["episode"], task["start"])
        )
        np.testing.assert_array_equal(
            seen["goal"][i, 0], render(goal_row, task["episode"], task["goal"])
        )
        np.testing.assert_array_equal(seen["state"][i, 0], start_row)
