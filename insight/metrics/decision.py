"""Measure the native decision readout on the fixed development bank."""

import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from insight.data import reversals as bank
from insight.envs import dino
from insight.metrics import reversals
from insight.metrics.dino_readout import extract_windows
from insight.provenance import digest

CASE_HASH = "55fe31a67b4575d58de1c1b35e9531bbf48aafc700aded1064ebbf84c12dc1fa"
WINDOW_HASH = "1e2a660ee0da6d4f51cadee90ea0fcc62c8e18a59e5875aace0bd9a5e5246d70"
DATA_HASHES = (
    "5c29977adcae67daaaacad937b75990d7c2e408425b408644402b87b7b937fef",
    "e7cad088f637faf09ee3ebb9b41ccd39e50c6af326b6c124b3b8506e7344e0a8",
)
CEILINGS = (0.8, 0.86, 0.95, 0.995)


def projector_inputs(run_dir, data_root):
    """Verify the readout data and the capped lamp-off configuration."""
    files = [data_root / "datasets" / f"{name}_off.h5" for name in ("fit", "held")]
    if tuple(map(digest, files)) != DATA_HASHES:
        raise ValueError("incorrect calibration inputs")
    cfg = OmegaConf.load(run_dir / "config.yaml")
    kwargs = cfg.data.frames.kwargs
    if (
        kwargs.lamp is not None
        or cfg.wm.history_size != 3
        or cfg.data.frames.size != 112
        or cfg.data.frames.get("nuisance")
        or kwargs.get("decoy")
        or not np.allclose(kwargs.ceiling_levels, CEILINGS)
    ):
        raise ValueError("checkpoint does not use the registered capped lamp-off configuration")
    cfg.data.dataset.cache_dir = str(data_root)
    return cfg, files


def projector_windows(cfg, run_dir, checkpoint, files, *, batch_size, roller_batch, device="cpu"):
    """Extract the registered projector windows and their roller."""
    lat, _, roller = extract_windows(
        cfg,
        run_dir,
        checkpoint,
        files,
        device=device,
        batch_size=batch_size,
        roller_batch=roller_batch,
        embedding="projector",
        windows_sha256=WINDOW_HASH,
    )
    return lat, roller


def prepare_projector(run_dir, checkpoint, data_root, *, batch_size=8, device="cpu"):
    """Fit the registered lamp-off projector readouts."""
    cfg, files = projector_inputs(run_dir, data_root)
    lat, roller = projector_windows(
        cfg, run_dir, checkpoint, files, batch_size=batch_size, roller_batch=16, device=device
    )
    heads, r2 = reversals.fit_readouts(lat, 2000, seed=0)
    return roller, heads, r2


def measure(*, run_dir, checkpoint, data_root, output_dir):
    """Fit the fixed readout and save risks on the development cases only."""
    run_dir, checkpoint, data_root, output_dir = map(
        Path, (run_dir, checkpoint, data_root, output_dir)
    )
    case_path = data_root / "dev.npz"
    preflight(data_root)
    with np.load(case_path, allow_pickle=False) as archive:
        part = dict(archive)
    crossed = part["kind"] == 0
    if (
        len(crossed) != 255
        or crossed.sum() != 56
        or len(np.unique(part["template"][crossed])) != 39
        or not (part["split"] == 0).all()
    ):
        raise ValueError("invalid development decision bank")
    if not np.all(part["ctx"][crossed, :, -1, dino.CEILING] == np.float32(0.95)):
        raise ValueError("unexpected crossed-family ceilings")
    roller, heads, r2 = prepare_projector(run_dir, checkpoint, data_root)
    window_hash = WINDOW_HASH
    head = heads["classifier"]
    start = bank.hearts_of(torch.tensor(part["ctx"][:, :, -1])).numpy()[..., None]
    hits = part["first_hit"] > 0
    if not np.array_equal(start - bank.hearts_of(torch.tensor(part["end"])).numpy(), hits):
        raise ValueError("simulator heart labels do not match decision outcomes")
    real = reversals.loss_probability(head, roller.encode(part["end"]), start)
    recall = [float((real[hits] > 0.5).mean()), float((real[~hits] <= 0.5).mean())]
    n = len(part["family"])
    ctx = part["ctx"].reshape(n * 4, 3, 14)
    own, plans = (np.repeat(part[k], 4, axis=0) for k in ("ctx_actions", "schedules"))
    emb = roller.rollout(ctx, own, plans)
    end = emb[np.arange(n * 4), :, 2 + np.repeat(part["endpoint"], 4)].reshape(n, 4, 2, -1)
    model_risk = reversals.loss_probability(head, end, start)
    copy = reversals.loss_probability(
        head, np.repeat(emb[:, :1, 2], 2, axis=1).reshape(n, 4, 2, -1), start
    )
    if (
        not all(np.isfinite(x).all() for x in (real, model_risk, copy))
        or not reversals.correct(copy[crossed], hits[crossed])[1].all()
    ):
        raise ValueError("invalid risks or copy control")
    reverse = roller.rollout(ctx[:4], own[:4], plans[:4, ::-1].copy())
    np.testing.assert_allclose(reverse[:, ::-1], emb[:4], atol=2e-5, rtol=1e-5)
    rules, chosen = reversals.frozen_rules(part)
    passed = r2["hearts"] >= 0.5 and min(recall) >= 0.9
    sources = {"real": real, **({"model": model_risk, "copy": copy} if passed else {})}
    receipt = {
        "model": run_dir.name,
        "sample": "dev",
        "cases": CASE_HASH,
        "windows": window_hash,
        "weights": digest(checkpoint),
        "config": digest(run_dir / "config.yaml"),
        "classifier": reversals.head_identity(head),
        "labels": head.n_labels,
        "r2": r2["hearts"],
        "recall": recall,
        "passes": passed,
        "frozen_rules": chosen,
        "scores": reversals.score_decisions(part, {**rules, **sources}),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "predictions.npz"
    np.savez_compressed(
        path,
        **{k: part[k] for k in ("index", "family", "template", "kind")},
        hits=hits,
        real=real,
        **({"model": model_risk} if passed else {}),
    )
    np.savez_compressed(output_dir / "sensitivity.npz", model=model_risk)
    np.savez_compressed(output_dir / "endpoints.npz", end=end, start_hearts=start)
    np.savez_compressed(
        output_dir / "classifier.npz",
        mean=head[0].mean_,
        scale=head[0].scale_,
        coef=head[-1].coef_,
        intercept=head[-1].intercept_,
        classes=head[-1].classes_,
        identity=reversals.head_identity(head),
    )
    receipt["raw"] = digest(path)
    (output_dir / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    return {
        "artifacts": {
            "predictions": path.name,
            "receipt": "receipt.json",
            "sensitivity": "sensitivity.npz",
            "endpoints": "endpoints.npz",
            "classifier": "classifier.npz",
        }
    }


def preflight(data_root, *, preview=False, **_):
    """Verify the development cases and lamp-off calibration files."""
    files = [data_root / "datasets" / f"{name}_off.h5" for name in ("fit", "held")]
    if preview:
        return [data_root / "dev.npz", *files]
    if digest(data_root / "dev.npz") != CASE_HASH or tuple(map(digest, files)) != DATA_HASHES:
        raise ValueError("decision development inputs do not match their registered hashes")
