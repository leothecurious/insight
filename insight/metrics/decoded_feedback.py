"""Export aligned native and decoded-image feedback for capped Dino cases."""

import itertools
import json
from pathlib import Path

import numpy as np
import torch

from insight.data import reversals as bank_lib
from insight.envs import dino as d
from insight.metrics.reversals import Roller, display, fresh_press_context


def _decode(decoder, latent, device, batch_size):
    latent = torch.as_tensor(latent, device=device)
    images = []
    for part in latent.split(batch_size):
        decoded = decoder(part.reshape(-1, part.shape[-1])).float().cpu().numpy()
        images.append(decoded.reshape(*part.shape[:-1], *decoded.shape[1:]))
    return np.concatenate(images, axis=0)


def _render(roller, rows):
    rows = torch.as_tensor(rows)
    images = roller.pixels(rows.reshape(-1, 1, rows.shape[-1])).cpu().numpy()[:, 0]
    return images.reshape(*rows.shape[:-1], *images.shape[1:])


@torch.inference_mode()
def _decoded_feedback_rollout_chunk(model, decoder, roller, context, own, candidates):
    """Return native and decoded-image feedback embeddings for one aligned rollout.

    ``context`` is ``(B, 3, state)`` and ``candidates`` is ``(B, S, T)``. The
    first candidate action leaves the last observed frame, matching
    :meth:`Roller.rollout`. The decoder output is re-encoded before the next
    action, so the returned tensors have the same ``(B, S, 3 + T, D)`` layout.
    """
    _, s, t = candidates.shape
    current = roller.pixels(context)[:, None].expand(-1, s, -1, -1, -1, -1).clone()
    own_actions = roller.actions(own)[:, None].expand(-1, s, -1, -1)
    native_info = {
        "pixels": current.reshape(context.shape[0] * s, 1, *current.shape[2:]),
    }
    native = []
    feedback = []
    decoded_images = []
    for step in range(t):
        # LeWM encodes only sample zero before expanding its initial embedding.  Flattening
        # here gives every candidate its own one-sample rollout and preserves its decoded history.
        flat_pixels = current.reshape(current.shape[0] * s, 1, *current.shape[2:])
        flat_history = own_actions.reshape(own_actions.shape[0] * s, 1, *own_actions.shape[2:])
        flat_action = roller.actions(candidates[:, :, step : step + 1]).reshape(
            candidates.shape[0] * s, 1, 1, -1
        )
        native_info["action_history"] = flat_history
        native_prediction = model.rollout(native_info, flat_action)["predicted_emb"]
        predicted = model.rollout(
            {"pixels": flat_pixels, "action_history": flat_history}, flat_action
        )["predicted_emb"]
        if step == 0:
            native.append(native_prediction[:, 0, :3].reshape(context.shape[0], s, 3, -1))
            feedback.append(predicted[:, 0, :3].reshape(context.shape[0], s, 3, -1))
        native.append(native_prediction[:, 0, -1:].reshape(context.shape[0], s, 1, -1))
        native_info["emb"] = native_prediction[:, :, -3:]
        latent = predicted[:, 0, -1].reshape(context.shape[0], s, -1)
        image = decoder(latent.reshape(-1, latent.shape[-1])).float()
        image = image.reshape(latent.shape[0], latent.shape[1], *image.shape[1:])
        decoded_images.append(image.cpu().numpy()[:, :, None])
        feedback.append(latent[:, :, None])
        current = torch.cat([current[:, :, 1:], image[:, :, None]], dim=2)
        own_actions = torch.cat(
            [own_actions[:, :, 1:], roller.actions(candidates[:, :, step : step + 1])], dim=2
        )
    return (
        torch.cat(native, dim=2).float().cpu().numpy(),
        torch.cat(feedback, dim=2).float().cpu().numpy(),
        np.concatenate(decoded_images, axis=2),
    )


def decoded_feedback_rollout(model, decoder, roller, context, own, candidates):
    """Run decoded feedback in bounded context batches."""
    outputs = []
    for start in range(0, len(context), roller.batch_size):
        outputs.append(
            _decoded_feedback_rollout_chunk(
                model,
                decoder,
                roller,
                context[start : start + roller.batch_size],
                own[start : start + roller.batch_size],
                candidates[start : start + roller.batch_size],
            )
        )
    return tuple(np.concatenate([part[i] for part in outputs], axis=0) for i in range(3))


def validate_sections(sections):
    if sections not in ("joint", "choice"):
        raise ValueError(f"unknown decoded feedback sections {sections}")
    return sections


def measure_decoded_feedback(
    model,
    decoder,
    bank,
    transform,
    normalize,
    ids,
    *,
    split="development",
    sections="joint",
    families=None,
    device="cuda",
    batch_size=32,
    output=None,
    unique_output=False,
    provenance=None,
    lamp="off",
):
    """Save aligned native and image-feedback embeddings for capped Dino cases.

    This is an evidence export used by the grounding comparison. It deliberately
    leaves readout fitting and model-to-model analysis to downstream scripts.
    The export stores exact bank labels and the two rollout paths in one NPZ per
    selected family, with a JSON manifest recording source identities.
    """
    if output is None:
        raise ValueError("decoded feedback requires an output directory")
    if split not in bank_lib.SPLITS:
        raise ValueError(f"unknown split {split}")
    validate_sections(sections)
    if sections == "choice" and any(
        k != "meta" and not k.startswith("decision_capped.") for k in bank
    ):
        raise ValueError("choice export requires a decision-only bank")
    if families is not None and families <= 0:
        raise ValueError("decoded feedback families must be positive")
    if batch_size <= 0:
        raise ValueError("decoded feedback batch_size must be positive")
    if lamp not in ("off", "coupled", "replay"):
        raise ValueError(f"unknown lamp {lamp}")
    part = bank_lib.section(bank, "decision_capped")
    split_id = bank_lib.SPLITS.index(split)
    keep = (part["split"] == split_id) & (part["kind"] == bank_lib.KINDS.index("crossed"))
    selected = np.unique(part["family"][keep])[:families]
    keep &= np.isin(part["family"], selected)
    if sections == "joint":
        press = bank_lib.section(bank, "press_capped")
        pkeep = press["split"] == split_id
        selected_press = np.unique(press["family"][pkeep])[:families]
        pkeep &= np.isin(press["family"], selected_press)
        press_indices = np.flatnonzero(pkeep)
        if not len(press_indices):
            raise ValueError("no capped press families match the requested split")
    if not keep.any():
        raise ValueError("no capped decision families match the requested split")
    condition_roller = Roller(model, transform, normalize, ids, device, batch_size).for_condition(
        lamp
    )
    decoder = decoder.to(device).eval().requires_grad_(False)
    model = model.to(device).eval().requires_grad_(False)
    root = Path(output)
    base = root
    for i in itertools.count():
        root = base if i == 0 else base.with_name(f"{base.name}_{i}")
        try:
            root.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            if not unique_output:
                raise
    records = []

    def save_case(kind, index, context, own, candidates, labels, steps, evidence):
        native, feedback, feedback_images = decoded_feedback_rollout(
            model, decoder, condition_roller, context, own, candidates
        )
        native_first = _decode(decoder, native[:, :, 3], device, batch_size)
        first_step_error = float(np.max(np.abs(native_first - feedback_images[:, :, 0])))
        if kind == "decision":
            selected_step = int(np.asarray(steps)) - 1
            native_selected = _decode(decoder, native[:, :, 3 + selected_step], device, batch_size)
            feedback_selected = feedback_images[:, :, selected_step]
        else:
            selected_steps = np.asarray(steps).astype(int) - 1
            native_grid = native.reshape(context.shape[0], 3, 2, native.shape[2], -1)
            native_selected = _decode(
                decoder,
                np.stack([native_grid[:, j, :, 3 + selected_steps[j]] for j in range(3)], axis=1),
                device,
                batch_size,
            )
            feedback_grid = feedback_images.reshape(
                context.shape[0], 3, 2, feedback_images.shape[2], *feedback_images.shape[3:]
            )
            feedback_selected = np.stack(
                [feedback_grid[:, j, :, selected_steps[j]] for j in range(3)], axis=1
            )
        stem = f"{kind}_{int(index):06d}"
        np.savez_compressed(
            root / f"{stem}.npz",
            native=native,
            feedback=feedback,
            first_step_max_abs=np.float32(first_step_error),
            first_step_equal=np.bool_(np.isclose(first_step_error, 0.0, atol=1e-5)),
            **labels,
            **evidence,
            native_selected=native_selected,
            feedback_selected=feedback_selected,
        )
        records.append(
            {
                "kind": kind,
                "index": int(index),
                "family": int(labels["family"]),
                "template": str(labels["template"]),
                "steps": np.asarray(steps).tolist(),
                "candidate_shape": list(candidates.shape),
                "artifact": f"{stem}.npz",
            }
        )

    for i in np.flatnonzero(keep):
        context = torch.as_tensor(part["ctx"][i])
        own = np.repeat(part["ctx_actions"][i][None], context.shape[0], axis=0)
        donor = np.repeat(part["donor"][i, :2][None], context.shape[0], axis=0)
        context = display(context, own, donor, lamp)
        endpoint = np.asarray(part["endpoint"][i])
        candidates = torch.as_tensor(
            np.repeat(part["schedules"][i, :, : int(endpoint)][None], context.shape[0], axis=0)
        )
        actual = _render(condition_roller, part["end"][i])
        if lamp != "off":
            end = torch.as_tensor(part["end"][i])
            before = torch.zeros_like(end)
            rows = torch.stack((before, end), dim=-2)
            shown = part["schedules"][i, :, int(endpoint) - 1]
            donor_end = part["donor"][i, int(endpoint) + 1]
            actual = _render(
                condition_roller,
                display(rows, shown[..., None], np.full((*shown.shape, 1), donor_end), lamp)[
                    ..., 1, :
                ],
            )
        save_case(
            "decision",
            i,
            context,
            own,
            candidates,
            {
                "family": part["family"][i],
                "template": part["template"][i],
                "endpoint": endpoint,
                "endpoint_index": endpoint,
                "true_height": part["end"][i, ..., d.DINO_Y],
                "true_hearts": bank_lib.hearts_of(torch.as_tensor(part["end"][i])).numpy(),
            },
            endpoint,
            {
                "actual_selected": actual,
                "candidate_actions": part["schedules"][i, :, : int(endpoint)],
                "context_actions": part["ctx_actions"][i],
                "world_order": np.arange(context.shape[0]),
                "initial_hearts": bank_lib.hearts_of(
                    torch.as_tensor(part["ctx"][i, :, -1])
                ).numpy(),
            },
        )
    manifest = {
        "bank_digest": bank_lib.digest(bank),
        "split": split,
        "families": selected.tolist(),
        "decision_kind": "crossed",
        "lamp": lamp,
        "records": records,
    }
    if sections == "choice":
        manifest["bank_digest_scope"] = ["decision_capped", "meta"]
        manifest["sections"] = "choice"
    else:
        for i in press_indices:
            context = torch.as_tensor(press["ctx"][i])
            own = np.repeat(press["ctx_actions"][i][None], context.shape[0], axis=0)
            donor = np.repeat(press["donor"][i, :2][None], context.shape[0], axis=0)
            context = display(context, own, donor, lamp)
            step = int(np.max(press["step"][i]))
            jump = press["base"][i].copy()
            jump[np.arange(jump.shape[0]), press["step"][i] - 1] = 1
            candidate_actions = np.stack([jump, press["base"][i]], axis=1)
            candidates = torch.as_tensor(
                np.repeat(
                    candidate_actions.reshape(-1, jump.shape[-1])[None, ..., :step],
                    context.shape[0],
                    axis=0,
                )
            )
            fresh = torch.as_tensor(press["fresh"][i])
            fresh_last = fresh[:, :, -1].reshape(-1, fresh.shape[-1])
            fresh_actual = _render(condition_roller, fresh)
            before = fresh_last.repeat_interleave(2, dim=0)
            action = torch.zeros((before.shape[0], 1), dtype=before.dtype)
            action[::2, 0] = 1.0
            after = bank_lib.simulate(bank_lib.environment(True), before, action)[:, 0]
            simulated_height = after[:, d.DINO_Y].numpy().reshape(fresh.shape[0], fresh.shape[1], 2)
            np.testing.assert_allclose(simulated_height, press["height"][i], rtol=0, atol=1e-6)
            actual_hearts = bank_lib.hearts_of(after).numpy().reshape(*fresh.shape[:2], 2)
            after_actual = _render(condition_roller, after).reshape(
                *fresh.shape[:2], 2, *fresh_actual.shape[3:]
            )
            fresh_context = fresh.reshape(-1, *fresh.shape[2:])
            fresh_own = torch.as_tensor(press["fresh_actions"][i]).repeat(fresh.shape[0], 1)
            if lamp != "off":
                one = {key: value[i : i + 1] for key, value in press.items()}
                fresh_context, fresh_own = fresh_press_context(one, lamp)
                fresh_actual = _render(condition_roller, fresh_context).reshape(
                    *fresh.shape[:2], *fresh_actual.shape[2:]
                )
                actions = np.tile(np.array([1, 0]), fresh.shape[0] * fresh.shape[1])
                donor_steps = press["donor"][i, press["step"][i] + 1]
                donor_end = np.tile(np.repeat(donor_steps, 2), fresh.shape[0])
                rows = torch.stack((before, after), dim=1)
                after_actual = _render(
                    condition_roller,
                    display(rows, actions[:, None], donor_end[:, None], lamp)[:, 1],
                ).reshape(*fresh.shape[:2], 2, *fresh_actual.shape[3:])
            fresh_candidates = torch.tensor([[[1], [0]]], dtype=torch.long).repeat(
                fresh_context.shape[0], 1, 1
            )
            fresh_native, fresh_feedback, fresh_images = decoded_feedback_rollout(
                model, decoder, condition_roller, fresh_context, fresh_own, fresh_candidates
            )
            fresh_native_images = _decode(
                decoder, fresh_native[:, :, 3], device, batch_size
            ).reshape(*fresh.shape[:2], 2, *fresh_images.shape[3:])
            fresh_feedback_images = fresh_images.reshape(
                *fresh.shape[:2], 2, *fresh_images.shape[3:]
            )
            save_case(
                "press",
                i,
                context,
                own,
                candidates,
                {
                    "family": press["family"][i],
                    "template": press["template"][i],
                    "step": press["step"][i],
                    "fork_index": press["step"][i],
                    "true_height": press["height"][i],
                },
                press["step"][i],
                {
                    "fresh_actual": fresh_actual,
                    "actual_selected": after_actual,
                    "actual_hearts": actual_hearts,
                    "candidate_actions": candidate_actions[:, :, :step],
                    "context_actions": press["ctx_actions"][i],
                    "fresh_actions": press["fresh_actions"][i],
                    "stratum": press["stratum"][i],
                    "ceilings": press["ceilings"][i],
                    "world_order": np.arange(fresh.shape[0]),
                    "initial_hearts": bank_lib.hearts_of(fresh[:, :, -1]).numpy(),
                    "fresh_native": fresh_native.reshape(*fresh.shape[:2], 2, 4, -1),
                    "fresh_feedback": fresh_feedback.reshape(*fresh.shape[:2], 2, 4, -1),
                    "fresh_native_images": fresh_native_images,
                    "fresh_feedback_images": fresh_feedback_images,
                },
            )
        manifest["press_families"] = selected_press.tolist()
    if provenance:
        manifest["provenance"] = provenance
    manifest_path = root / "decoded_feedback_manifest.json"
    manifest["manifest"] = str(manifest_path)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
