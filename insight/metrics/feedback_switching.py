"""Measure matched feedback routes with a fixed image endpoint and readout."""

import json
from pathlib import Path

import numpy as np
import stable_worldmodel as swm
import torch

from insight.data import reversals as bank
from insight.metrics import reversals
from insight.metrics.decision import CASE_HASH, WINDOW_HASH, preflight, prepare_projector
from insight.metrics.decoded_feedback import _decode, decoded_feedback_rollout
from insight.provenance import digest


def measure(*, run_dir, checkpoint, data_root, output_dir, routes=("latent", "image")):
    run_dir, checkpoint, data_root, output_dir = map(
        Path, (run_dir, checkpoint, data_root, output_dir)
    )
    preflight(data_root)
    with np.load(data_root / "dev.npz", allow_pickle=False) as archive:
        part = dict(archive)
    crossed = np.flatnonzero(part["kind"] == 0)
    if (
        len(part["kind"]) != 255
        or len(crossed) != 56
        or len(np.unique(part["template"][crossed])) != 39
        or not (part["split"] == 0).all()
    ):
        raise ValueError("invalid development decision bank")
    roller, heads, r2 = prepare_projector(run_dir, checkpoint, data_root)
    head = heads["classifier"]
    start = bank.hearts_of(torch.tensor(part["ctx"][:, :, -1])).numpy()[..., None]
    hits = part["first_hit"] > 0
    if not np.array_equal(start - bank.hearts_of(torch.tensor(part["end"])).numpy(), hits):
        raise ValueError("simulator heart labels do not match decision outcomes")
    real = reversals.loss_probability(head, roller.encode(part["end"]), start)
    recall = [float((real[hits] > 0.5).mean()), float((real[~hits] <= 0.5).mean())]
    passed = r2["hearts"] >= 0.5 and min(recall) >= 0.9
    decoder_file = run_dir / "decoder" / checkpoint.name
    decoder = (
        swm.wm.utils.load_pretrained(
            f"{run_dir.name}/decoder/{checkpoint.name}", cache_dir=str(run_dir.parent.parent)
        )
        .cpu()
        .eval()
        .requires_grad_(False)
    )
    paths = {route: [] for route in routes}
    if passed:
        for i in crossed:
            step = int(part["endpoint"][i])
            own = np.repeat(part["ctx_actions"][i][None], 4, axis=0)
            plans = np.repeat(part["schedules"][i, :, :step][None], 4, axis=0)
            native, _, images = decoded_feedback_rollout(
                roller.model, decoder, roller, part["ctx"][i], own, plans
            )
            endpoints = {"image": images[:, :, -1]}
            if "latent" in routes:
                endpoints["latent"] = _decode(
                    decoder, native[:, :, 2 + step], "cpu", roller.batch_size
                )
            for name in routes:
                image = endpoints[name]
                shape = image.shape[:-3]
                pixels = torch.from_numpy(image.reshape(-1, 1, *image.shape[-3:]))
                with torch.inference_mode():
                    z = np.concatenate(
                        [
                            roller.model.encode({"pixels": chunk})["emb"].float().cpu().numpy()
                            for chunk in pixels.split(8)
                        ]
                    ).reshape(*shape, -1)
                paths[name].append(reversals.loss_probability(head, z, start[i]))
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "predictions.npz"
    np.savez_compressed(
        path,
        **{k: part[k][crossed] for k in ("index", "family", "template")},
        hits=hits[crossed],
        real=real[crossed],
        gate_real=real,
        gate_hits=hits,
        **{k: np.stack(v) for k, v in paths.items()} if passed else {},
    )
    classifier_path = output_dir / "classifier.npz"
    np.savez_compressed(
        classifier_path,
        mean=head[0].mean_,
        scale=head[0].scale_,
        coef=head[-1].coef_,
        intercept=head[-1].intercept_,
        classes=head[-1].classes_,
        identity=reversals.head_identity(head),
    )
    receipt = {
        "cases": CASE_HASH,
        "windows": WINDOW_HASH,
        "weights": digest(checkpoint),
        "decoder": digest(decoder_file),
        "classifier": reversals.head_identity(head),
        "r2": r2["hearts"],
        "recall": recall,
        "passes": passed,
        "raw": digest(path),
    }
    (output_dir / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    return {
        "artifacts": {
            "predictions": path.name,
            "receipt": "receipt.json",
            "classifier": classifier_path.name,
        }
    }
