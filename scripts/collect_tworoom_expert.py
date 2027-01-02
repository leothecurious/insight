"""Collect randomized-door TwoRoom states with the stable-worldmodel native expert."""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import h5py
import numpy as np
from stable_worldmodel.envs.two_room import ExpertPolicy

from insight.provenance import revision


def collect(path, episodes, steps, seed, first_episode=0):
    if episodes <= 0 or steps <= 0 or first_episode < 0 or first_episode + episodes >= 2**31:
        raise ValueError("positive episodes and steps and int32 episode ids are required")
    rng = np.random.default_rng([seed, 0])
    door_rng = np.random.default_rng([seed, 1])
    policy_rng = np.random.default_rng([seed, 2])
    env = gym.make("swm/TwoRoom-v1", disable_env_checker=True)
    try:
        with h5py.File(path, "x") as f:
            columns = {
                "pos_agent": ((2,), "f4"),
                "goal_pos_agent": ((2,), "f4"),
                "door_position": ((3,), "f4"),
                "action": ((2,), "f4"),
                "ep_idx": ((), "i4"),
                "step_idx": ((), "i4"),
            }
            for name, (shape, dtype) in columns.items():
                f.create_dataset(name, shape=(0, *shape), maxshape=(None, *shape), dtype=dtype)
            f.create_dataset("ep_len", shape=(episodes,), dtype="i4")
            f.create_dataset("ep_offset", shape=(episodes,), dtype="i8")
            f.create_dataset("episode_seed", shape=(episodes,), dtype="u4")
            offset = 0
            for i in range(episodes):
                left, right = rng.uniform(28, 89), rng.uniform(135, 196)
                start_y, goal_y = rng.uniform(28, 196, size=2)
                start_x, goal_x = (left, right) if i % 2 == 0 else (right, left)
                start = np.array([start_x, start_y], dtype=np.float32)
                goal = np.array([goal_x, goal_y], dtype=np.float32)
                door = np.array([door_rng.integers(35, 190), 49, 49], dtype=np.int64)
                episode_seed = int(policy_rng.integers(0, 2**32, dtype=np.uint32))
                options = {
                    "variation": [],
                    "variation_values": {"door.position": door},
                    "state": start,
                    "target_state": goal,
                }
                _, info = env.reset(seed=episode_seed, options=options)
                expert = ExpertPolicy(action_noise=2.0, action_repeat_prob=0.05, seed=episode_seed)
                expert.set_env(env)
                positions, actions = [np.asarray(info["state"]).copy()], []
                for _ in range(steps):
                    action = expert.get_action(info)
                    _, _, terminated, truncated, info = env.step(action)
                    actions.append(action)
                    positions.append(np.asarray(info["state"]).copy())
                    if terminated or truncated:
                        break
                length = len(positions)
                actions.append(np.full(2, np.nan, dtype=np.float32))
                data = {
                    "pos_agent": positions,
                    "goal_pos_agent": np.broadcast_to(goal, (length, 2)),
                    "door_position": np.broadcast_to(door, (length, 3)),
                    "action": actions,
                    "ep_idx": np.full(length, first_episode + i),
                    "step_idx": np.arange(length),
                }
                for name, values in data.items():
                    f[name].resize(offset + length, axis=0)
                    f[name][offset : offset + length] = values
                f["ep_len"][i], f["ep_offset"][i], f["episode_seed"][i] = (
                    length,
                    offset,
                    episode_seed,
                )
                offset += length
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--first-episode", type=int, default=0)
    args = parser.parse_args()
    collect(args.path, args.episodes, args.steps, args.seed, args.first_episode)
    with args.path.with_suffix(".provenance.json").open("x") as f:
        json.dump(
            {
                "source": revision(),
                "episodes": args.episodes,
                "steps": args.steps,
                "seed": args.seed,
                "first_episode": args.first_episode,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
