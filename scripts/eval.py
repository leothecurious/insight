"""Plan with a trained model: ``uv run scripts/eval.py run=<run> weights=<series>_epoch_N.pt``.

Follows stable-worldmodel ``scripts/plan/eval_wm.py`` and stable-envs ``examples/lewm/eval.py``. The
run's ``config.yaml`` gives the dataset, the frames, the action statistics and the planning units.
``weights=random`` evaluates random actions.
"""

import dataclasses
import time

import hydra
import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from omegaconf import OmegaConf
from torchvision.transforms import v2 as transforms

from insight.checkpoints import load_config
from insight.checkpoints import run_dir as checkpoint_dir
from insight.data.build import scalers
from insight.data.frames import Frames
from insight.planning.task import ENV_ID
from insight.provenance import append_record, dataset_hashes, digest, input_hash, revision


def evaluate(cfg, *, output_path=None):
    run_dir = checkpoint_dir(cfg.paths.runs, cfg.run)
    train = load_config(cfg.paths.runs, cfg.run, cfg.paths.data)
    # Eval plans uint8 frames normalised with the ImageNet statistics. A run whose pixels are
    # normalised with fitted statistics, or drawn as float frames, cannot be served by that path.
    if "zscore_rows" in train.data or train.data.frames.get("float"):
        raise ValueError(
            f"{cfg.run} normalises its pixels with fitted statistics or float frames; "
            "eval plans uint8 frames with the ImageNet statistics"
        )
    indicator = train.data.frames.get("command_indicator")
    if indicator:
        if cfg.command_indicator != "off":
            raise ValueError(
                "indicator planning needs command_indicator=off; active replay has no online source"
            )
        train.data.frames.command_indicator = "off"
    elif cfg.command_indicator is not None:
        raise ValueError("command_indicator override requires an indicator-trained model")
    history_len = train.wm.history_size if cfg.history_len is None else cfg.history_len
    plan = swm.PlanConfig(
        **cfg.plan_config,
        action_block=train.data.dataset.frameskip,
        history_len=history_len,
    )
    assert plan.plan_len <= cfg.eval_budget, "the plan must fit in eval_budget"

    # The dataset is read raw: at the dataset's own frameskip and without the training transform.
    dataset = swm.data.load_dataset(
        cfg.dataset or train.data.dataset.name,
        cache_dir=cfg.paths.data,
        keys_to_load=list(train.data.dataset.keys_to_load),
        keys_to_cache=list(train.data.dataset.keys_to_cache),
    )
    # Start steps that have a goal goal_offset_steps later in the same episode, as eval_wm.py draws them.
    episodes = dataset.get_col_data(train.data.ids.episode)
    steps = dataset.get_col_data(train.data.ids.step)
    _, inverse = np.unique(episodes, return_inverse=True)
    last = np.zeros(inverse.max() + 1, np.int64)
    np.maximum.at(last, inverse, steps)
    valid = np.nonzero(steps <= last[inverse] - cfg.goal_offset_steps)[0]
    num_eval = min(cfg.num_eval, len(valid))
    if num_eval < cfg.num_eval:
        print(f"only {num_eval} valid start steps, fewer than num_eval={cfg.num_eval}")
    rng = np.random.default_rng(cfg.seed)
    picked = np.sort(valid[rng.choice(len(valid), size=num_eval, replace=False)])
    # The episode column holds the global ids the collector offsets across splits, while
    # load_chunk takes the episode's position in the file: a held-out file's ids start above zero.
    episodes_idx = np.searchsorted(np.cumsum(dataset.lengths), picked, side="right")

    frames = Frames(
        OmegaConf.to_container(train.data.frames, resolve=True),
        OmegaConf.to_container(train.data.ids),
    )
    world = swm.World(
        ENV_ID,
        num_envs=num_eval,
        image_shape=(frames.spec["size"],) * 2,
        max_episode_steps=2 * cfg.eval_budget,
        frames=frames,
        spec=OmegaConf.to_container(train.data.eval),
        device=cfg.env_device,
        frames_device=cfg.render_device,
    )

    if cfg.weights == "random":
        policy = swm.policy.RandomPolicy(seed=cfg.seed)
    else:
        model = swm.wm.utils.load_pretrained(f"{cfg.run}/{cfg.weights}", cache_dir=cfg.paths.runs)
        model = model.to(cfg.solver.device).eval().requires_grad_(False)
        cost = swm.planning.ShootingCostEvaluator(model, hydra.utils.instantiate(cfg.objective))
        solver = hydra.utils.instantiate(cfg.solver, cost=cost)
        image = transforms.Compose(
            [
                transforms.ToImage(),
                transforms.ToDtype(torch.float32, scale=True),
                transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            ]
        )
        # The training scalers: the action is planned in the space the model trained in.
        process = {"action": scalers(train.data, train.seed)["action"]}
        policy = swm.policy.WorldModelPolicy(
            solver=solver, config=plan, process=process, transform={"pixels": image, "goal": image}
        )
    world.set_policy(policy)

    start = time.perf_counter()
    metrics = world.evaluate(
        dataset=dataset,
        episodes_idx=episodes_idx.tolist(),
        start_steps=steps[picked].tolist(),
        goal_offset=cfg.goal_offset_steps,
        eval_budget=cfg.eval_budget,
    )
    seconds = time.perf_counter() - start
    world.close()

    print(f"success_rate {metrics['success_rate']} over {num_eval} episodes in {seconds:.0f} s")
    successes = metrics["episode_successes"].astype(int)
    # One record per task, keyed by the global episode id and the rows it spans: two arms pair by
    # (episode, start, goal). The goal is the row goal_offset_steps after the start.
    tasks = [
        {
            "episode": int(episodes[row]),
            "start": int(steps[row]),
            "goal": int(steps[row] + cfg.goal_offset_steps),
            "seed": cfg.seed,
            "success": bool(successes[i]),
        }
        for i, row in enumerate(picked)
    ]
    result = {
        "weights": cfg.weights,
        "provenance": {
            "source": revision(),
            "train_config": digest(run_dir / "config.yaml"),
            "inputs": input_hash(cfg.dataset or train.data.dataset.name, cfg.paths.data)
            if cfg.weights == "random"
            else dataset_hashes(
                train.data, cfg.paths.data, [cfg.dataset or train.data.dataset.name]
            ),
            "model_config": None if cfg.weights == "random" else digest(run_dir / "config.json"),
            "weights_sha256": None if cfg.weights == "random" else digest(run_dir / cfg.weights),
        },
        "seed": cfg.seed,
        "num_eval": num_eval,
        "success_rate": metrics["success_rate"],
        "episode_successes": successes.tolist(),
        "tasks": tasks,
        "eval_seconds": round(seconds, 1),
        "plan": dataclasses.asdict(plan),
        "config": OmegaConf.to_container(cfg, resolve=True),
    }
    append_record(output_path or run_dir / "eval_results.jsonl", result)


@hydra.main(version_base=None, config_path="../configs", config_name="eval")
def run(cfg):
    evaluate(cfg)


if __name__ == "__main__":
    run()
