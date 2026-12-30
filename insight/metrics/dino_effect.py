"""Measure the registered capped-Dino press effect on fixed independent histories."""

import shutil
from pathlib import Path

import numpy as np

from insight.envs.dino import DINO_Y
from insight.metrics.decision import prepare_projector
from insight.provenance import digest

CASE_HASH = "05165470be27c0ba20263451fe8a2787850319fa1a2923533c97c3972f40ba87"
FOLDS_HASH = "94c98f8f44856f7cabb7e91375ce3810c0a0a746634209fe284026e09d20d70d"


def measure(*, run_dir, checkpoint, data_root, output_dir, device="cpu"):
    run_dir, checkpoint, data_root, output_dir = map(
        Path, (run_dir, checkpoint, data_root, output_dir)
    )
    path = data_root / "e5" / "cases.npz"
    preflight(data_root)
    with np.load(path, allow_pickle=False) as archive:
        cases = dict(archive)
    roller, heads, _ = prepare_projector(
        run_dir, checkpoint, data_root, batch_size=64, device=device
    )
    head = heads["dino_y"]

    def read(z):
        return head.predict(z.reshape(-1, z.shape[-1]).astype(float)).reshape(z.shape[:-1])

    ctx = cases["grades_context"].reshape(-1, 3, 14)
    plans = np.broadcast_to(
        np.array([[1, 0, 0, 0], [0, 0, 0, 0]], dtype="float32"), (len(ctx), 2, 4)
    ).copy()
    predicted = roller.rollout(ctx, cases["grades_own"].repeat(4, axis=0), plans)[:, :, 3:]
    future = cases["grades_future"]
    forecast = read(predicted).reshape(-1, 4, 2, 4)
    real = read(roller.encode(future))
    binary = roller.rollout(
        cases["context"],
        cases["own"],
        np.broadcast_to(cases["plans"], (len(cases["own"]), 2, 3)).copy(),
    )[:, :, 3:]
    norm = np.linalg.norm(binary[:, 0].astype(float) - binary[:, 1], axis=-1)
    if not all(np.isfinite(x).all() for x in (forecast, real, norm)):
        raise ValueError("nonfinite E5 predictions")
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "predictions.npz",
        ids=cases["grades_episode"],
        forecast=forecast,
        real=real,
        truth=future[..., DINO_Y],
        norm=norm,
        active=cases["active"],
        episode=cases["episode"],
    )
    shutil.copyfile(path, output_dir / "cases.npz")
    shutil.copyfile(data_root / "e5" / "folds.txt", output_dir / "folds.txt")
    return {
        "artifacts": {"predictions": "predictions.npz", "cases": "cases.npz", "folds": "folds.txt"}
    }


def preflight(data_root, *, preview=False, **_):
    """Verify the effect cases and lamp-off calibration files."""
    from insight.metrics.decision import DATA_HASHES

    files = [data_root / "datasets" / f"{name}_off.h5" for name in ("fit", "held")]
    if preview:
        return [data_root / "e5" / "cases.npz", data_root / "e5" / "folds.txt", *files]
    if (
        digest(data_root / "e5" / "cases.npz") != CASE_HASH
        or digest(data_root / "e5" / "folds.txt") != FOLDS_HASH
        or tuple(map(digest, files)) != DATA_HASHES
    ):
        raise ValueError("effect development inputs do not match their registered hashes")
