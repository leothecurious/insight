"""Compare one image correction before the decisive press with latent and continuous image feedback."""

import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch

from insight.data import reversals as bank
from insight.envs import dino
from insight.metrics import action_timing, reversals
from insight.metrics.decoded_feedback import _decode, _encode
from insight.metrics.timing_calibration import heights

ARMS = ("latent", "single", "image")
STATES = (*ARMS, "latent_reencoded")


def _rollout_chunk(model, decoder, roller, context, own, plans, correct):
    b, s, t = plans.shape
    pixels = roller.pixels(context)[:, None].expand(-1, s, -1, -1, -1, -1)
    window = pixels.reshape(b * s, *pixels.shape[2:]).clone()
    info = {"pixels": window[:, None]}
    history = roller.actions(own)[:, None].expand(-1, s, -1, -1)
    encoded = [True] * 3
    predicted, entering = [], []
    for step in range(t):
        action = roller.actions(plans[:, :, step : step + 1])
        info["action_history"] = history.reshape(b * s, 1, *history.shape[2:])
        rolled = model.rollout(info, action.reshape(b * s, 1, 1, -1))["predicted_emb"]
        predicted.append(rolled[:, 0, -1].clone())
        emb = rolled[:, :, -3:].clone()
        window = torch.cat([window[:, 1:], decoder(emb[:, 0, -1]).float()[:, None]], 1)
        encoded = [*encoded[1:], bool(correct[step])]
        if correct[step]:
            # The whole window is encoded so that every arm keeps the same batch layout.
            emb[:, 0, encoded] = model.encode({"pixels": window})["emb"][:, encoded].to(emb.dtype)
        entering.append(emb[:, 0, -1].clone())
        info["emb"] = emb
        history = torch.cat([history[:, :, 1:], action], dim=2)
    return [
        torch.stack(x, 1).float().cpu().numpy().reshape(b, s, t, -1) for x in (predicted, entering)
    ]


@torch.inference_mode()
def corrected_rollout(model, decoder, roller, context, own, plans, correct):
    """Roll out, decoding and re-encoding prediction ``t`` wherever ``correct[t]``.

    Returns each prediction and the state that enters the next step, both ``(B, S, T, D)``.
    No correction gives latent feedback and a correction at every step gives image feedback.
    """
    size = roller.batch_size
    parts = [
        _rollout_chunk(
            model,
            decoder,
            roller,
            context[i : i + size],
            own[i : i + size],
            plans[i : i + size],
            correct,
        )
        for i in range(0, len(context), size)
    ]
    return tuple(np.concatenate(x) for x in zip(*parts, strict=True))


@torch.inference_mode()
def forecasts(roller, decoder, head, part):
    """Return press and wait heights of each arm and its state errors before every step.

    All arms decode and re-encode the last prediction. Only the first of the packet's three
    forks is forecast. ``distance`` is the squared distance to the true frame's encoding in
    units of those encodings' variance.
    """
    # Batch layout preserves the registered signed-interaction measurements.
    roller = reversals.Roller(
        roller.model, roller.transform, roller.normalize, roller.ids, roller.device, 2
    )
    env = bank.environment(True)
    shape = (len(part["family"]), 4, 2, int(part["step"].max()))
    endpoint = {arm: np.full(part["height"].shape, np.nan) for arm in ARMS}
    height_error = {state: np.full(shape, np.nan) for state in STATES}
    distance = {state: np.full(shape, np.nan) for state in STATES}
    encodings = []
    for i in range(len(part["family"])):
        steps, own, plans = action_timing.schedules(part, i)
        last = steps[0]
        if last != steps.max() or last < 2:
            raise ValueError("the decisive press must be the last of the three forks")
        start = torch.from_numpy(part["ctx"][i])[:, -1]
        branches = [bank.simulate(env, start, torch.from_numpy(plans[:, j])) for j in range(2)]
        rows = torch.stack(branches, 1).numpy()
        true_height, true_z = rows[..., dino.DINO_Y], roller.encode(rows)
        np.testing.assert_allclose(true_height[..., -1], part["height"][i][:, 0], atol=1e-6)
        encodings.append(true_z.reshape(-1, true_z.shape[-1]))
        correct = {
            "latent": np.zeros(last, bool),
            "single": np.arange(1, last + 1) == last - 1,
            "image": np.ones(last, bool),
        }
        states = {}
        for arm in ARMS:
            predicted, entering = corrected_rollout(
                roller.model, decoder, roller, part["ctx"][i], own, plans, correct[arm]
            )
            images = _decode(decoder, predicted[:, :2], roller.device, roller.batch_size)
            reencoded = _encode(roller.model, images)
            endpoint[arm][i, :, 0] = heights(head, reencoded[:, :, -1])
            states[arm] = entering[:, :2]
            if arm == "latent":
                states["latent_reencoded"] = reencoded
        for state, z in states.items():
            height_error[state][i, ..., :last] = np.abs(heights(head, z) - true_height)
            distance[state][i, ..., :last] = np.square(z - true_z).sum(-1)
    variance = np.concatenate(encodings).var(axis=0).sum()
    return {
        **endpoint,
        **{f"height_error_{k}": v for k, v in height_error.items()},
        **{f"distance_{k}": v / variance for k, v in distance.items()},
    }


measure = partial(action_timing.measure, forecast=forecasts)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    measure(**json.loads(Path(sys.argv[1]).read_text()))
