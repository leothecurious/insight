"""Measure the development graded press effect with the frozen height readout."""

from pathlib import Path

import numpy as np
import torch

from insight.envs.dino import CEILING, DINO_Y, HEARTS
from insight.metrics.decision import DATA_HASHES, prepare_projector
from insight.provenance import digest

CASE_HASH = "0aea3699dd6d29ccc4aa5cbe150f005d275e29a749dd12446d85cd86fe8843f8"


def preflight(data_root, *, preview=False, **_):
    root = Path(data_root)
    files = [root / "prediction" / "cases.npz"] + [
        root / "datasets" / f"{name}_off.h5" for name in ("fit", "held")
    ]
    if preview:
        return files
    if tuple(map(digest, files)) != (CASE_HASH, *DATA_HASHES):
        raise ValueError("graded development inputs do not match their registered hashes")


def _read(head, values):
    return head.predict(values.reshape(-1, values.shape[-1]).astype(float)).reshape(
        values.shape[:-1]
    )


def _gate(real, truth, mask):
    effect = real[..., 0, :] - real[..., 1, :]
    target = truth[..., 0, :] - truth[..., 1, :]
    observed = effect[mask, 2, 3] - effect[mask, 1, 3]
    expected = target[mask, 2, 3] - target[mask, 1, 3]
    mean, true_mean = float(observed.mean()), float(expected.mean())
    rmse = float(np.sqrt(np.mean((observed - expected) ** 2)))
    return mean * true_mean > 0 and rmse < abs(true_mean) / 2


@torch.inference_mode()
def measure(*, run_dir, checkpoint, data_root, output_dir):
    run_dir, checkpoint, data_root, output_dir = map(
        Path, (run_dir, checkpoint, data_root, output_dir)
    )
    preflight(data_root)
    with np.load(data_root / "prediction" / "cases.npz", allow_pickle=False) as data:
        ctx, own, future, episodes = (
            data[k].copy()
            for k in ("grades_context", "grades_own", "grades_future", "grades_episode")
        )
    if future.shape[:4] != (110, 4, 2, 4) or len(np.unique(episodes)) != 110:
        raise ValueError("invalid graded histories")
    if not np.allclose(ctx[:, :, -1, CEILING], [0.8, 0.86, 0.95, 0.995]):
        raise ValueError("unexpected ceiling order")
    intact = np.ptp(ctx[..., HEARTS], axis=(1, 2)) == 0
    if intact.sum() != 87 or not np.all(future[..., HEARTS] == ctx[:, :, None, -1:, HEARTS]):
        raise ValueError("invalid unchanged-heart histories")
    roller, heads, _ = prepare_projector(run_dir, checkpoint, data_root, batch_size=8)
    head = heads["dino_y"]
    truth = future[..., DINO_Y]
    real = _read(head, roller.encode(future))
    fields = {"episodes": episodes, "intact": intact, "truth": truth, "real": real}
    if _gate(real, truth, np.ones(110, dtype=bool)):
        flat = ctx.reshape(440, 3, 14)
        plans = np.broadcast_to(
            np.array([[1, 0, 0, 0], [0, 0, 0, 0]], dtype="float32"), (440, 2, 4)
        ).copy()
        actions = own.repeat(4, axis=0)
        prediction = _read(head, roller.rollout(flat, actions, plans)[:, :, 3:]).reshape(
            110, 4, 2, 4
        )
        if not np.isfinite(prediction).all():
            raise ValueError("nonfinite forecasts")
        fields["forecast"] = prediction
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "graded.npz", **fields)
    return {"artifacts": {"graded": "graded.npz"}}
