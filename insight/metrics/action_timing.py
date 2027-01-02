"""Forecast signed press timing using aligned latent and decoded feedback paths."""

import argparse
import json
from pathlib import Path

import numpy as np
import stable_worldmodel as swm
import torch

from insight.data import reversals as bank
from insight.envs import dino
from insight.metrics import reversals
from insight.metrics import timing_calibration as calibration
from insight.metrics.decoded_feedback import _decode, _encode, decoded_feedback_rollout
from insight.provenance import digest

CASE_SHA256 = "7be5c7bc2dcfc6065e1d2588130a3cf1bb715222f7b3b2accad8d18d2bda493b"
CASE_FIELDS = ("family", "template", "step", "ceilings", "height")
IMAGE = "decoded_feedback_pixel_endpoint_original"
LATENT = "native_projector_original"
ENDPOINT = "native_feedback_pixel_endpoint_original"


def interaction(height):
    effect = height[..., 0, 0] - height[..., 0, 1]
    return effect[:, ::2] - effect[:, 1::2]


def check_signs(height):
    effect = interaction(height)
    if not np.all(effect[:, 0] * effect[:, 1] < 0):
        raise ValueError("timing cases do not contain both signs")


def signed_errors(truth_height, height):
    """Return true and forecast interactions, sign matches and squared errors."""
    truth, guess = interaction(truth_height), interaction(height)
    return truth, guess, np.sign(guess) == np.sign(truth), (guess - truth) ** 2


def balanced_rmse(positive, negative):
    """Average the RMSE of the two interaction signs over the last axis."""
    return np.mean([np.sqrt(positive.mean(axis=-1)), np.sqrt(negative.mean(axis=-1))], axis=0)


def load_packet(path, fields=None):
    """Load and check the frozen fresh development cases without opening any other split."""
    if digest(path) != CASE_SHA256:
        raise ValueError("timing case packet checksum mismatch")
    with np.load(path, allow_pickle=False) as data:
        cases = {key: data[key] for key in fields or data.files}
    groups, counts = np.unique(cases["template"], return_counts=True)
    if (
        cases["height"].shape != (120, 4, 3, 2)
        or len(np.unique(cases["family"])) != 120
        or len(groups) != 30
        or not np.all(counts == 4)
        or not np.isfinite(cases["height"]).all()
    ):
        raise ValueError("invalid timing case packet")
    check_signs(cases["height"])
    return cases


@torch.inference_mode()
def forecasts(roller, decoder, head, part):
    """Return matched height forecasts for an already verified development packet.

    Calibration and packet identity must be checked by the caller before scoring.
    """
    actual = reversals.real_press_rows(part, True)
    np.testing.assert_array_equal(actual[..., dino.DINO_Y], part["height"])
    check_signs(part["height"])
    result = {"real": calibration.heights(head, roller.encode(actual))}
    # Batch layout preserves the registered signed-interaction measurements.
    path_roller = reversals.Roller(
        roller.model, roller.transform, roller.normalize, roller.ids, roller.device, 2
    )
    paths = {name: [] for name in (LATENT, ENDPOINT, IMAGE)}
    for i in range(len(part["family"])):
        steps = part["step"][i].astype(int)
        jump = part["base"][i].copy()
        jump[np.arange(3), steps - 1] = 1
        schedules = np.stack((jump, part["base"][i]), axis=1)[:, :, : steps.max()]
        own = np.repeat(part["ctx_actions"][i][None], 4, axis=0)
        plans = np.broadcast_to(schedules.reshape(1, 6, -1), (4, 6, steps.max())).copy()
        native, _, decoded = decoded_feedback_rollout(
            roller.model, decoder, path_roller, part["ctx"][i], own, plans
        )
        first = _decode(decoder, native[:, :, 3], "cpu", path_roller.batch_size)
        np.testing.assert_allclose(first, decoded[:, :, 0], atol=1e-5, rtol=0)
        native = native.reshape(4, 3, 2, native.shape[2], -1)
        selected = np.stack([native[:, j, :, steps[j] + 2] for j in range(3)], axis=1)
        image = np.stack([decoded[:, j * 2 : j * 2 + 2, steps[j] - 1] for j in range(3)], axis=1)
        native_image = _decode(decoder, selected, "cpu", path_roller.batch_size)
        paths[LATENT].append(calibration.heights(head, selected))
        paths[ENDPOINT].append(calibration.heights(head, _encode(roller.model, native_image)))
        paths[IMAGE].append(calibration.heights(head, _encode(roller.model, image)))
    result.update({k: np.stack(v) for k, v in paths.items()})
    if any(x.shape != part["height"].shape or not np.isfinite(x).all() for x in result.values()):
        raise ValueError("invalid timing forecasts")
    return result


def load_cases(path):
    """Verify the frozen fresh-development packet and replay its simulator labels."""
    part = load_packet(path)
    ctx = part["ctx"]
    if ctx.shape != (120, 4, 3, 14) or ctx.dtype != np.float32 or not np.isfinite(ctx).all():
        raise ValueError("invalid timing contexts")
    env = bank.environment(True)
    x = torch.from_numpy(ctx)
    np.testing.assert_array_equal(
        ctx[..., dino.CEILING], np.broadcast_to(part["ceilings"][..., None], (120, 4, 3))
    )
    own = torch.from_numpy(part["ctx_actions"]).repeat_interleave(4, 0)
    np.testing.assert_array_equal(
        bank.context(env, x[:, :, 0].reshape(-1, 14), own), x.reshape(-1, 3, 14)
    )
    hearts = bank.hearts_of(x)
    if not ((hearts == hearts[:, 0, 0, None, None]).all() and (hearts > 0).all()):
        raise ValueError("invalid timing hearts")
    fresh = torch.empty((120, 4, 3, 3, 14))
    actions = torch.empty((120, 3, 2), dtype=torch.uint8)
    height = torch.empty((120, 4, 3, 2))
    for j in range(3):
        for step in np.unique(part["step"][:, j]):
            idx = np.flatnonzero(part["step"][:, j] == step)
            base = torch.from_numpy(part["base"][idx, j, :step])
            initial = x[idx].reshape(-1, 3, 14)
            commands = base.repeat_interleave(4, 0)
            wait = bank.simulate(env, initial[:, -1], commands)
            commands[:, -1] = 1
            press = bank.simulate(env, initial[:, -1], commands)
            if not torch.equal(wait[:, :-1], press[:, :-1]):
                raise ValueError("timing branches do not share a prefix")
            if not (
                (bank.hearts_of(wait) == bank.hearts_of(initial)[:, :1]).all()
                and (bank.hearts_of(press) == bank.hearts_of(initial)[:, :1]).all()
            ):
                raise ValueError("timing branches change hearts")
            history = torch.cat([initial, wait], 1)[:, step - 1 : step + 2]
            a = torch.cat([torch.from_numpy(part["ctx_actions"][idx]), base], 1)[
                :, step - 1 : step + 1
            ]
            if not torch.equal(
                history, bank.context(env, history[:, 0], a.repeat_interleave(4, 0))
            ):
                raise ValueError("fresh timing history differs")
            fresh[idx, :, j] = history.reshape(-1, 4, 3, 14)
            actions[idx, j] = a
            height[idx, :, j] = torch.stack(
                [press[:, -1, dino.DINO_Y], wait[:, -1, dino.DINO_Y]], -1
            ).reshape(-1, 4, 2)
    np.testing.assert_array_equal(height, part["height"])
    diff = height[..., 0] - height[..., 1]
    effect = diff[:, ::2, :] - diff[:, 1::2, :]
    if not (
        (effect[:, :, 0].abs() > bank.ACTS / 2).all()
        and (diff[:, :, 1] == 0).all()
        and (diff[:, :, 2] > 0).all()
        and (effect[:, :, 2] == 0).all()
    ):
        raise ValueError("timing interaction signs or controls differ")
    for key, value in {"fresh": fresh.numpy(), "fresh_actions": actions.numpy()}.items():
        np.testing.assert_array_equal(part[key], value)
    return part


def summarize(part, height):
    """Count both-sign families and calculate the registered balanced RMSE."""
    truth, _, correct, square = signed_errors(part["height"], height)
    return {
        "both": int(correct.all(axis=1).sum()),
        "rmse": float(balanced_rmse(square[truth > 0], square[truth < 0])),
    }


def write_record(output_dir, info, source, script, calibration_arrays, arrays):
    """Write one fit's development record; the folder name is the fit identifier."""
    record = {
        **info,
        "fit": output_dir.name,
        "split": "development",
        "device": "cpu",
        "source": source,
        "script": script,
        "cases": CASE_SHA256,
        "packets": ["new"],
        "families": 120,
        "scores": {"new": info["scores"]},
    }
    output_dir.mkdir(parents=True)
    (output_dir / "result.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(output_dir / "calibration.npz", **calibration_arrays)
    if arrays is not None:
        np.savez_compressed(output_dir / "new.npz", **arrays)
    ledger = "".join(f"{digest(p)}  {p.name}\n" for p in sorted(output_dir.iterdir()))
    (output_dir / "complete.sha256").write_text(ledger)


def measure(
    *,
    run_dir,
    checkpoint,
    data_root,
    cases,
    indices,
    coupled,
    replay,
    expected,
    output_dir,
    source,
    script,
    features=None,
    feature_receipt=None,
    feature_receipt_sha256=None,
):
    """Measure a hash-identified checkpoint on the fixed fresh development packet.

    The caller supplies the expected weight, decoder and configuration digests and
    verifies the training cell, ``source`` revision and ``script`` identity.
    """
    run_dir, checkpoint, output_dir = map(Path, (run_dir, checkpoint, output_dir))
    decoder_path = run_dir / "decoder" / checkpoint.name
    if run_dir.parent.name != "checkpoints" or checkpoint.parent != run_dir:
        raise ValueError("checkpoint must be in the loader checkpoint layout")
    files = {
        "weights": checkpoint,
        "decoder": decoder_path,
        "config": run_dir / "config.yaml",
        "model_sidecar": run_dir / "config.json",
        "decoder_sidecar": run_dir / "decoder" / "config.json",
    }
    identity = {key: digest(path) for key, path in files.items()}
    if set(expected) != set(identity) or identity != dict(expected):
        raise ValueError("checkpoint identity mismatch")
    if output_dir.exists():
        raise ValueError("timing record already exists")
    part = load_cases(cases)
    roller, head, ordinary_r2, readout_files = calibration.prepare(run_dir, checkpoint, data_root)
    supplied = (
        features is not None,
        feature_receipt is not None,
        feature_receipt_sha256 is not None,
    )
    if any(supplied) and not all(supplied):
        raise ValueError("feature export requires its receipt and expected checksum")
    if all(supplied):
        head, ordinary_r2 = calibration.frozen_head(
            features,
            feature_receipt,
            weights=identity["weights"],
            config=identity["config"],
            receipt_sha256=feature_receipt_sha256,
        )
    inputs = calibration.starts(indices, coupled, replay, readout_files)
    gate, calibration_arrays = calibration.calibrate(roller, head, ordinary_r2, inputs)
    info = {
        **identity,
        "head": reversals.head_identity(head),
        "inputs": {
            "cases": digest(cases),
            "indices": digest(indices),
            "coupled": digest(coupled),
            "replay": digest(replay),
            "fit": digest(readout_files[0]),
            "held": digest(readout_files[1]),
        },
        "gate": gate,
        "scores": {},
    }
    if all(supplied):
        info["inputs"].update(features=digest(features), feature_receipt=digest(feature_receipt))
    arrays = None
    if gate["eligible"]:
        decoder = (
            swm.wm.utils.load_pretrained(
                f"{run_dir.name}/decoder/{checkpoint.name}", cache_dir=str(run_dir.parent.parent)
            )
            .cpu()
            .eval()
            .requires_grad_(False)
        )
        values = forecasts(roller, decoder, head, part)
        info["scores"] = {key: summarize(part, value) for key, value in values.items()}
        arrays = {f"case_{key}": part[key] for key in CASE_FIELDS}
        arrays.update(values)
    write_record(output_dir, info, source, script, calibration_arrays, arrays)
    return info, calibration_arrays, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path, help="JSON file of measure's arguments")
    request = json.loads(parser.parse_args().request.read_text())
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    measure(**request)


if __name__ == "__main__":
    main()
