"""Simulator-verified paired TwoRoom door and route development cases."""

import numpy as np
import stable_envs as snv
import torch

BLOCK = 5
WALL = 112.0
FAR_FACE = 124.0


def _simulate(door, start, goal, commands):
    """Replay one complete sequence and reject any hidden episode termination."""
    with snv.TwoRoom(num_envs=1, device="cpu", simulation_backend="torch") as env:
        env.set_variation({"door.position": np.full((1, 3), door, dtype=np.float32)})
        state = env.reset(options={"state": start, "target_state": goal})
        positions = [snv.get_field(state, "agent.position")[0].numpy().copy()]
        for command in commands:
            out = env.step(torch.as_tensor(command, dtype=torch.float32)[None], frames=None)
            if bool(out["terminated"][0]) or bool(out["truncated"][0]):
                raise ValueError("sequence terminates before the common endpoint")
            positions.append(snv.get_field(out["state"], "agent.position")[0].numpy().copy())
    return np.asarray(positions)


def development_bank():
    """Return paired histories, commands and paths with simulator-verified strict reversals.

    The two layouts share physical histories and commands. Each physical family is evaluated in both route orders. Each
    route first approaches one door, crosses the wall, then turns toward the shared hidden goal.
    """
    doors = np.array([70.0, 150.0], dtype=np.float32)
    goal = np.array([170.0, 110.0], dtype=np.float32)
    history_commands = np.zeros((10, 2), dtype=np.float32)
    routes = np.zeros((2, 35, 2), dtype=np.float32)
    for route, sign in enumerate((-1.0, 1.0)):
        routes[route, :8, 1] = sign
        routes[route, 10:24, 0] = 1
        routes[route, 25:33, 1] = -sign
    histories, paths, commands, winners = [], [], [], []
    for index, x in enumerate((70.0, 70.0, 75.0, 75.0, 80.0, 80.0)):
        start = np.array([x, 110.0], dtype=np.float32)
        order = np.array([index % 2, 1 - index % 2])
        plans = routes[order]
        histories_by_door, paths_by_door = [], []
        for door in doors:
            history = _simulate(door, start, goal, history_commands)
            histories_by_door.append(history[[0, 5, 10]])
            paths_by_door.append([_simulate(door, history[-1], goal, plan) for plan in plans])
        history = np.asarray(histories_by_door)
        path = np.asarray(paths_by_door)
        if not np.array_equal(history[0], history[1]) or np.max(history[..., 0]) >= 100:
            raise ValueError("physical history must be shared and clear of the wall")
        distance = np.linalg.norm(path[:, :, -1] - goal, axis=-1)
        difference = distance[:, 0] - distance[:, 1]
        if not (difference[0] * difference[1] < 0):
            raise ValueError("the simulator did not give a strict winner reversal")
        clear = np.max(path[..., 0], axis=-1) >= FAR_FACE
        best = distance.argmin(axis=-1)
        if not (clear[np.arange(2), best].all() and not clear[np.arange(2), 1 - best].any()):
            raise ValueError("route winner must pass the far face and its rival must not")
        histories.append(history)
        paths.append(path)
        commands.append(plans)
        winners.append(best)
    return {
        "family": np.repeat(np.arange(3), 2),
        "doors": doors,
        "goal": goal,
        "history": np.asarray(histories),
        "history_commands": np.broadcast_to(
            history_commands.reshape(2, BLOCK, 2), (6, 2, BLOCK, 2)
        ).copy(),
        "commands": np.asarray(commands).reshape(6, 2, 7, BLOCK, 2),
        "paths": np.asarray(paths),
        "winner": np.asarray(winners),
    }


def effect_cases(bank):
    """Make matched advance/wait forks at the first approach to the wall.

    The first two route blocks lead from the original history to the fresh context. The next
    block either advances or waits. A second advance block tests passage through the far face.
    """
    contexts, outcomes = [], []
    advance = np.tile(np.array([1, 0], np.float32), (10, 1))
    wait = np.zeros_like(advance)
    for family in range(len(bank["commands"])):
        family_context, family_outcomes = [], []
        for world, door in enumerate(bank["doors"]):
            world_context, world_outcomes = [], []
            for route in range(2):
                path = bank["paths"][family, world, route]
                context = path[[0, 5, 10]]
                if np.max(context[:, 0]) >= 100:
                    raise ValueError("effect context touches the wall")
                out = np.stack(
                    [_simulate(door, context[-1], bank["goal"], plan) for plan in (advance, wait)]
                )
                np.testing.assert_allclose(out[0], path[10:21], atol=1e-5)
                world_context.append(context)
                world_outcomes.append(out[:, [5, 10]])
            family_context.append(world_context)
            family_outcomes.append(world_outcomes)
        contexts.append(family_context)
        outcomes.append(family_outcomes)
    return {"context": np.asarray(contexts), "outcomes": np.asarray(outcomes)}


def away_control():
    """Replay the same advance/wait fork well inside the starting room in both layouts."""
    start = np.array([40.0, 110.0], dtype=np.float32)
    goal = np.array([170.0, 110.0], dtype=np.float32)
    plans = np.zeros((2, 10, 2), dtype=np.float32)
    plans[0, :, 0] = 1
    paths = np.array([[_simulate(door, start, goal, plan) for plan in plans] for door in (70, 150)])
    if not np.array_equal(paths[0], paths[1]) or np.max(paths[..., 0]) >= 100:
        raise ValueError("away control must be identical and clear of the wall")
    return paths


def rank_positions(positions, goal):
    """Distances and strict route choices, with -1 for ties."""
    distances = np.linalg.norm(positions - goal, axis=-1)
    delta = distances[..., 1] - distances[..., 0]
    return distances, np.where(delta > 0, 0, np.where(delta < 0, 1, -1))


def summarize_scores(bank, prediction, real):
    """Report strict paired rankings for predicted, real-readout and simulator endpoints."""
    truth = bank["paths"][:, :, :, -1]
    report = {}
    for name, values in (
        ("forecast", prediction),
        ("real", real),
        ("door_blind", np.repeat(prediction[:, :1], 2, axis=1)),
        ("truth", truth),
    ):
        distances, choice = rank_positions(values, bank["goal"])
        report[name] = {
            "distances": distances,
            "choice": choice,
            "strict_paired": (choice == bank["winner"]).all(axis=1).reshape(-1, 2).all(axis=1),
            "ties": choice == -1,
            "response": (
                distances[:, 0, 1] - distances[:, 0, 0] - distances[:, 1, 1] + distances[:, 1, 0]
            )
            * np.where(bank["winner"][:, 0] == 0, 1, -1),
        }
    return report


class Forecast:
    """Draw TwoRoom rows and use LeWM's native three-frame rollout interface."""

    def __init__(self, model, frames, action_scaler, device="cpu"):
        import stable_pretraining as spt
        from stable_pretraining.data import dataset_stats, gpu_transforms

        if (
            frames.spec["env"] != "TwoRoom"
            or frames.spec.get("nuisance")
            or frames.spec.get("kwargs")
        ):
            raise ValueError("the bank requires the default clean TwoRoom frame spec")
        if frames.spec.get("variation_columns") != {"door.position": "door_position"}:
            raise ValueError("the frame spec must draw the recorded door")
        if frames.spec.get("render_size") != 224:
            raise ValueError("the bank requires native 224 px rendering")
        if frames.spec["size"] != 112 or frames.spec.get("float"):
            raise ValueError("the bank requires 112 px uint8 frames")
        if getattr(model.predictor, "num_frames", None) != 3:
            raise ValueError("the bank requires a three-frame predictor")
        self.model = model.to(device).eval().requires_grad_(False)
        self.device = device
        self.scaler = action_scaler
        self.transform = spt.data.GPUCompose(
            [
                frames,
                gpu_transforms.GPUNormalize(
                    **dataset_stats.ImageNet, source="pixels", target="pixels"
                ),
            ],
            compile=False,
        ).to(device)
        self.ids = frames.ids

    def pixels(self, position, door):
        position = np.asarray(position, dtype=np.float32)
        door = np.broadcast_to(np.asarray(door, dtype=np.float32), position.shape[:-1])
        rows = {
            "pos_agent": torch.as_tensor(position, device=self.device),
            "door_position": torch.as_tensor(np.repeat(door[..., None], 3, -1), device=self.device),
        }
        for column in self.ids.values():
            rows[column] = torch.zeros(position.shape[:-1], dtype=torch.long, device=self.device)
        return self.transform(rows)["pixels"]

    def actions(self, commands):
        raw = torch.as_tensor(commands, dtype=torch.float32, device=self.device)
        if raw.shape[-2:] != (BLOCK, 2):
            raise ValueError("expected five 2-D commands per action block")
        return self.scaler(raw.reshape(-1, 2)).reshape(*raw.shape[:-2], BLOCK * 2)

    @torch.inference_mode()
    def encode(self, position, door):
        position = np.asarray(position, dtype=np.float32)
        shape = position.shape[:-1]
        door = np.broadcast_to(door, shape)
        positions = position.reshape(-1, 2)
        doors = door.reshape(-1)
        out = []
        for start in range(0, len(positions), 16):
            part = slice(start, start + 16)
            pixels = self.pixels(positions[part, None], doors[part, None])
            out.append(self.model.encode({"pixels": pixels})["emb"][:, 0].cpu())
        return torch.cat(out).float().numpy().reshape(*shape, -1)

    @torch.inference_mode()
    def rollout(self, history, door, own, plans):
        """Roll one context and K candidate plans; every command is scaled before flattening."""
        history = np.asarray(history, dtype=np.float32)
        plans = np.asarray(plans, dtype=np.float32)
        if history.shape != (3, 2) or plans.ndim != 4 or plans.shape[-2:] != (5, 2):
            raise ValueError("expected three positions and K plans of five-command blocks")
        if np.asarray(own).shape != (2, 5, 2):
            raise ValueError("expected two executed history blocks")
        candidates = self.actions(plans)[None]
        executed = self.actions(own)[None, None].expand(1, len(plans), -1, -1)
        pixels = self.pixels(history[None], np.full((1, 3), door, dtype=np.float32))[:, None]
        info = {"pixels": pixels, "action_history": executed}
        return self.model.rollout(info, candidates)["predicted_emb"][0].float().cpu().numpy()


def evaluate(forecast, fit, held):
    """Fit on independent real frames and return raw development diagnostics.

    ``fit`` and ``held`` each contain ``position`` (N, 2), ``door`` (N,) and ``episode`` (N,).
    They must be independent episodes, separate from the generated development bank. No eligibility
    threshold is assumed; the returned real-frame errors must be assessed before interpretation.
    """
    from insight.metrics.probes import fit_probe

    if np.intersect1d(fit["episode"], held["episode"]).size:
        raise ValueError("fit and held-out readout episodes overlap")
    bank = development_bank()
    effect = effect_cases(bank)
    away = away_control()
    fit_z = forecast.encode(fit["position"], fit["door"])
    head = fit_probe("linear", fit_z, np.asarray(fit["position"]))

    def read(z):
        shape = z.shape[:-1]
        return head.predict(z.reshape(-1, z.shape[-1])).reshape(*shape, 2)

    held_z = forecast.encode(held["position"], held["door"])
    held_rmse = np.sqrt(np.mean((read(held_z) - held["position"]) ** 2, axis=0))
    endpoints = bank["paths"][:, :, :, -1]
    door = np.broadcast_to(bank["doors"][None, :, None], endpoints.shape[:-1])
    real = read(forecast.encode(endpoints, door))
    predicted = np.empty_like(endpoints)
    fresh = np.empty((len(bank["family"]), 2, 2, 2, 2, 2), dtype=np.float64)
    autonomous = np.empty_like(fresh)
    for family in range(len(bank["family"])):
        plans = bank["commands"][family]
        for world in range(2):
            d = bank["doors"][world]
            ctx = bank["history"][family, world]
            own = bank["history_commands"][family]
            predicted[family, world] = read(forecast.rollout(ctx, d, own, plans)[:, -1])
            for route in range(2):
                prefix = plans[route, :2]
                future = np.zeros((2, 2, 5, 2), dtype=np.float32)
                future[0, :, :, 0] = 1
                fresh_z = forecast.rollout(
                    effect["context"][family, world, route], d, prefix, future
                )
                fresh[family, world, route, :, 0] = read(fresh_z[:, 3])
                for branch in range(2):
                    real_context = np.concatenate(
                        (
                            effect["context"][family, world, route, 1:],
                            effect["outcomes"][family, world, route, branch, 0, None],
                        ),
                        axis=0,
                    )
                    real_own = np.stack((prefix[1], future[branch, 0]))
                    step = forecast.rollout(
                        real_context, d, real_own, future[branch : branch + 1, 1:2]
                    )
                    fresh[family, world, route, branch, 1] = read(step[0, 3])
                joined = np.concatenate(
                    (np.broadcast_to(prefix, (2, *prefix.shape)), future), axis=1
                )
                auto_z = forecast.rollout(ctx, d, own, joined)
                autonomous[family, world, route] = read(auto_z[:, 5:7])
    away_plans = np.zeros((2, 2, 5, 2), dtype=np.float32)
    away_plans[0, :, :, 0] = 1
    away_history = np.broadcast_to(away[0, 0, 0], (3, 2)).copy()
    away_own = np.zeros((2, 5, 2), dtype=np.float32)
    away_forecast = np.stack(
        [
            read(forecast.rollout(away_history, d, away_own, away_plans)[:, 3:])
            for d in bank["doors"]
        ]
    )
    away_outcomes = away[:, :, [5, 10]]
    away_doors = np.broadcast_to(bank["doors"][:, None, None], away_outcomes.shape[:-1])
    away_real = read(forecast.encode(away_outcomes, away_doors))
    outcomes = effect["outcomes"]
    effect_doors = np.broadcast_to(bank["doors"][None, :, None, None, None], outcomes.shape[:-1])
    real_effect = read(forecast.encode(outcomes, effect_doors))
    effects = {}
    for name, values in (
        ("truth", outcomes),
        ("real", real_effect),
        ("fresh", fresh),
        ("autonomous", autonomous),
    ):
        displacement = values[..., 0, :, 0] - values[..., 1, :, 0]
        effects[name] = {
            "displacement": displacement,
            "interaction": displacement[:, 0] - displacement[:, 1],
            "passage": values[..., 0] >= FAR_FACE,
        }
    return {
        "effects": effects,
        "bank": bank,
        "away": {"truth": away_outcomes, "real": away_real, "forecast": away_forecast},
        "held_rmse_xy": held_rmse,
        "real_endpoint_rmse_xy": np.sqrt(np.mean((real - endpoints) ** 2, axis=(0, 1, 2))),
        "routes": summarize_scores(bank, predicted, real),
        "forecast_endpoints": predicted,
        "real_endpoints": real,
        "effect_truth": outcomes,
        "effect_real": real_effect,
        "effect_fresh": fresh,
        "effect_autonomous": autonomous,
    }
