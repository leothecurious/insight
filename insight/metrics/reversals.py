"""Score a world model on the Dino bank (``insight.data.reversals``): the second press first, then the safe schedule.

The model is rolled out from three frames and two executed actions with ``LeWM.rollout``, whose first candidate action
leaves the last frame. The readouts are fitted once, on real encoded frames of independent episodes drawn as the model
was trained, and stay fixed when only the display changes: a linear probe of the dino's height and a linear classifier
of the heart count. A second classifier is fitted on predicted frames of ordinary random rollouts and reported apart;
both classifiers see the same number of labelled examples.

- **Press.** Predicted height after pressing again minus after waiting, at the step of the press, by world. With a
  ceiling the four worlds are two runner states crossed with a low and a high bar, and the interaction of a runner state
  is its low minus its high effect. It is positive where the press acts under the low bar only and negative where it acts
  under the high bar only; the two signs are scored apart, with the sign accuracy and the error of predicting none, and
  a balanced mean of the two, which no constant interaction can win. ``fresh`` repeats it one step ahead from the true
  frames that end just before the press: good there and poor from the original history points to rollout error. ``real``
  reads the simulator's own frames after the press, so its error is the readout's on real frames, which includes what
  the encoder leaves out. Its local contrast, by bar and lamp, is stored beside the height R^2 and gates nothing.
  With a coupled lamp an ignored press changes only the lamp of those frames, and an effect read there is the probe's
  response to it.
- **Decision.** The probability of having lost a heart at the endpoint, the later of settlement and the last scheduled
  press, ranks the two schedules of each world. The primary score is the share of crossed families with all four worlds
  right; ties are wrong.

The references are the real endpoints, a copy of the last frame, and two rules frozen on the development split: the
schedules alone, and the cactus column of the last frame with an assumed speed. A part whose readout fails on real
frames gets no score, and its records say so.
"""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import stable_envs as snv
import stable_pretraining as spt
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from insight.data import reversals as bank_lib
from insight.data.frames import Frames
from insight.envs import dino as d
from insight.metrics import probes
from insight.metrics.suite import _frames, _split

SWAPS = ("tint", "clouds")


def fit_readouts(lat, budget, max_train=20000, max_test=5000, seed=0):
    """Linear probes of the dino's height and the heart count on real frames, and the heart classifier, fitted on
    ``budget`` of the training frames.

    Returns the readouts and their held-out R^2 (the instrument gate).
    """
    n, t, side = _frames(lat)
    tr, te = _split(side, max_train, max_test, seed)
    z = lat.z.numpy()
    targets = lat.target.numpy()
    labels = {
        "dino_y": targets[n, t, lat.target_names.index("dino_y")],
        "hearts": np.rint(targets[n, t, lat.target_names.index("hearts")] * d.N_HEARTS),
    }
    # float64: LinearRegression drops directions below max(X.shape) * eps of X's dtype, which loses rank in float32.
    x_tr, x_te = (z[n[i], t[i]].astype(np.float64) for i in (tr, te))
    readout, r2 = {}, {}
    for name, y in labels.items():
        readout[name] = probes.fit_probe("linear", x_tr, y[tr])
        r2[name] = float(r2_score(y[te], readout[name].predict(x_te)))
    few = np.random.default_rng(seed).permutation(len(tr))[:budget]
    readout["classifier"] = fit_classifier(x_tr[few], labels["hearts"][tr][few])
    return readout, r2


def head_identity(head):
    """SHA-256 of a fitted readout: the standardizer, coefficients, intercepts and classes of its pipeline."""
    h = hashlib.sha256()
    for _, step in getattr(head, "steps", [("", head)]):
        for name in ("mean_", "scale_", "coef_", "intercept_", "classes_"):
            if hasattr(step, name):
                h.update(np.ascontiguousarray(getattr(step, name)).tobytes())
    return h.hexdigest()


def fit_classifier(z, hearts):
    """Multinomial logistic regression of the heart count on standardized embeddings; ``n_labels`` counts its labels."""
    head = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(
        z.astype(np.float64), hearts
    )
    head.n_labels = len(hearts)
    return head


def loss_probability(classifier, z, start_hearts):
    """Probability that the count read from embeddings ``z`` is below ``start_hearts``, per row."""
    probabilities = classifier.predict_proba(z.reshape(-1, z.shape[-1]).astype(np.float64))
    start = np.broadcast_to(start_hearts, z.shape[:-1]).reshape(-1, 1)
    below = classifier.classes_[None] < start
    return (probabilities * below).sum(1).reshape(z.shape[:-1])


class Roller:
    """Draws state rows as the model's dataset does, encodes them and rolls the model out."""

    def __init__(self, model, transform, normalize, ids, device, batch_size):
        self.model, self.ids, self.device, self.batch_size = model, ids, device, batch_size
        self.transform, self.normalize = transform.to(device), normalize

    def for_condition(self, condition):
        """Use the dataset normalization with the renderer for this display condition."""
        lamp = condition.partition("+")[0]
        frame = self.transform.transforms[0]
        spec = copy.deepcopy(frame.spec)
        spec.setdefault("kwargs", {})["lamp"] = None if lamp == "off" else lamp
        transform = spt.data.GPUCompose(
            [Frames(spec, self.ids), *self.transform.transforms[1:]], compile=False
        )
        return Roller(self.model, transform, self.normalize, self.ids, self.device, self.batch_size)

    def pixels(self, rows):
        batch = {"state": torch.as_tensor(rows).to(self.device)}
        for name in self.ids.values():
            batch[name] = torch.zeros(rows.shape[:2], dtype=torch.long, device=self.device)
        return self.transform(batch)["pixels"]

    def actions(self, actions):
        """Actions in the units the model trained on, by the dataset's own transform."""
        flat = torch.as_tensor(actions).reshape(-1, 1).float()
        return self.normalize({"action": flat})["action"].reshape(*actions.shape, 1).to(self.device)

    @torch.inference_mode()
    def rollout(self, ctx, own, candidates):
        """Embeddings ``(n, K, 3 + T, D)`` of ``(n, K, T)`` schedules from drawn context rows ``(n, 3, 14)`` with
        executed actions ``(n, 2)``; the first three are the encoded context frames."""
        out = []
        for i in range(0, len(ctx), self.batch_size):
            part = slice(i, i + self.batch_size)
            history = self.actions(own[part])[:, None].expand(-1, candidates.shape[1], -1, -1)
            info = {"pixels": self.pixels(ctx[part])[:, None], "action_history": history}
            out.append(self.model.rollout(info, self.actions(candidates[part]))["predicted_emb"])
        return torch.cat(out).float().cpu().numpy()

    @torch.inference_mode()
    def encode(self, rows):
        """Embeddings ``(..., D)`` of ``(..., 14)`` rows, each drawn as a one-frame window."""
        flat = torch.as_tensor(rows).reshape(-1, 1, rows.shape[-1])
        out = [
            self.model.encode({"pixels": self.pixels(part)})["emb"]
            for part in flat.split(self.batch_size)
        ]
        return torch.cat(out).float().cpu().reshape(*rows.shape[:-1], -1).numpy()


@torch.inference_mode()
def _decoded_feedback_rollout_chunk(model, decoder, roller, context, own, candidates):
    """Return native and decoded-image feedback embeddings for one aligned rollout.

    ``context`` is ``(B, 3, state)`` and ``candidates`` is ``(B, S, T)``. The
    first candidate action leaves the last observed frame, matching
    :meth:`Roller.rollout`. The decoder output is re-encoded before the next
    action, so the returned tensors have the same ``(B, S, 3 + T, D)`` layout.
    """
    native = roller.rollout(context, own, candidates)
    _, s, t = candidates.shape
    current = roller.pixels(context)[:, None].expand(-1, s, -1, -1, -1, -1).clone()
    own_actions = roller.actions(own)[:, None].expand(-1, s, -1, -1)
    feedback = [np.repeat(roller.encode(context)[:, None], s, axis=1)]
    decoded_images = []
    for step in range(t):
        # LeWM encodes only sample zero before expanding its initial embedding.  Flattening
        # here gives every candidate its own one-sample rollout and preserves its decoded history.
        flat_pixels = current.reshape(current.shape[0] * s, 1, *current.shape[2:])
        flat_history = own_actions.reshape(own_actions.shape[0] * s, 1, *own_actions.shape[2:])
        flat_action = roller.actions(candidates[:, :, step : step + 1]).reshape(
            candidates.shape[0] * s, 1, 1, -1
        )
        predicted = model.rollout(
            {"pixels": flat_pixels, "action_history": flat_history}, flat_action
        )
        latent = predicted["predicted_emb"][:, 0, -1].reshape(context.shape[0], s, -1)
        image = decoder(latent.reshape(-1, latent.shape[-1])).float()
        image = image.reshape(latent.shape[0], latent.shape[1], *image.shape[1:])
        decoded_images.append(image.cpu().numpy()[:, :, None])
        feedback.append(latent.cpu().numpy()[:, :, None])
        current = torch.cat([current[:, :, 1:], image[:, :, None]], dim=2)
        own_actions = torch.cat(
            [own_actions[:, :, 1:], roller.actions(candidates[:, :, step : step + 1])], dim=2
        )
    return native, np.concatenate(feedback, axis=2), np.concatenate(decoded_images, axis=2)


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


def measure_decoded_feedback(
    model,
    decoder,
    bank,
    transform,
    normalize,
    ids,
    *,
    split="development",
    families=None,
    device="cuda",
    batch_size=32,
    output=None,
    provenance=None,
):
    """Save aligned native and image-feedback embeddings for capped lamp-off Dino cases.

    This is an evidence export used by the grounding comparison. It deliberately
    leaves readout fitting and model-to-model analysis to downstream scripts.
    The export stores exact bank labels and the two rollout paths in one NPZ per
    selected family, with a JSON manifest recording source identities.
    """
    if output is None:
        raise ValueError("decoded feedback requires an output directory")
    if split not in bank_lib.SPLITS:
        raise ValueError(f"unknown split {split}")
    if families is not None and families <= 0:
        raise ValueError("decoded feedback families must be positive")
    if batch_size <= 0:
        raise ValueError("decoded feedback batch_size must be positive")
    part = bank_lib.section(bank, "decision_capped")
    press = bank_lib.section(bank, "press_capped")
    split_id = bank_lib.SPLITS.index(split)
    families_all = np.unique(
        part["family"][
            (part["split"] == split_id) & (part["kind"] == bank_lib.KINDS.index("crossed"))
        ]
    )
    press_families_all = np.unique(press["family"][press["split"] == split_id])
    selected = families_all if families is None else families_all[:families]
    selected_press = press_families_all if families is None else press_families_all[:families]
    keep = (
        (part["split"] == split_id)
        & (part["kind"] == bank_lib.KINDS.index("crossed"))
        & np.isin(part["family"], selected)
    )
    pkeep = (press["split"] == split_id) & np.isin(press["family"], selected_press)
    if not keep.any():
        raise ValueError("no capped decision families match the requested split")
    if not pkeep.any():
        raise ValueError("no capped press families match the requested split")
    condition_roller = Roller(model, transform, normalize, ids, device, batch_size).for_condition(
        "off"
    )
    decoder = decoder.to(device).eval().requires_grad_(False)
    model = model.to(device).eval().requires_grad_(False)
    root = Path(output)
    try:
        root.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(f"decoded feedback output already exists: {root}") from exc
    records = []

    def save_case(kind, index, context, own, candidates, labels, steps, evidence):
        native, feedback, feedback_images = decoded_feedback_rollout(
            model, decoder, condition_roller, context, own, candidates
        )
        native_latent = torch.as_tensor(native[:, :, 3], device=device)
        native_first = (
            decoder(native_latent.reshape(-1, native_latent.shape[-1])).float().cpu().numpy()
        )
        native_first = native_first.reshape(feedback_images[:, :, 0].shape)
        first_step_error = float(np.max(np.abs(native_first - feedback_images[:, :, 0])))
        if kind == "decision":
            selected_step = int(np.asarray(steps)) - 1
            selected_latent = torch.as_tensor(native[:, :, 3 + selected_step], device=device)
            native_selected = (
                decoder(selected_latent.reshape(-1, selected_latent.shape[-1]))
                .float()
                .cpu()
                .numpy()
            )
            native_selected = native_selected.reshape(
                context.shape[0], candidates.shape[1], *feedback_images.shape[3:]
            )
            evidence = {
                **evidence,
                "native_selected": native_selected,
                "feedback_selected": feedback_images[:, :, selected_step],
            }
        else:
            selected_steps = np.asarray(steps).astype(int) - 1
            native_grid = native.reshape(context.shape[0], 3, 2, native.shape[2], -1)
            selected_latent = torch.as_tensor(
                np.stack([native_grid[:, j, :, 3 + selected_steps[j]] for j in range(3)], axis=1),
                device=device,
            )
            native_selected = (
                decoder(selected_latent.reshape(-1, selected_latent.shape[-1]))
                .float()
                .cpu()
                .numpy()
            )
            native_selected = native_selected.reshape(
                context.shape[0], 3, 2, *feedback_images.shape[3:]
            )
            feedback_grid = feedback_images.reshape(
                context.shape[0], 3, 2, feedback_images.shape[2], *feedback_images.shape[3:]
            )
            evidence = {
                **evidence,
                "native_selected": native_selected,
                "feedback_selected": np.stack(
                    [feedback_grid[:, j, :, selected_steps[j]] for j in range(3)], axis=1
                ),
            }
        stem = f"{kind}_{int(index):06d}"
        np.savez_compressed(
            root / f"{stem}.npz",
            native=native,
            feedback=feedback,
            first_step_max_abs=np.float32(first_step_error),
            first_step_equal=np.bool_(np.isclose(first_step_error, 0.0, atol=1e-5)),
            **labels,
            **evidence,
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
        endpoint = np.asarray(part["endpoint"][i])
        candidates = torch.as_tensor(
            np.repeat(part["schedules"][i, :, : int(endpoint)][None], context.shape[0], axis=0)
        )
        actual = (
            condition_roller.pixels(
                torch.as_tensor(part["end"][i].reshape(-1, part["end"].shape[-1]))[:, None]
            )
            .cpu()
            .numpy()[:, 0]
        )
        actual = actual.reshape(part["end"][i].shape[0], part["end"][i].shape[1], *actual.shape[1:])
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
                "true_hearts": d._heart_count(
                    torch.as_tensor(part["end"][i, ..., d.HEARTS])
                ).numpy(),
            },
            endpoint,
            {
                "actual_selected": actual,
                "candidate_actions": part["schedules"][i, :, : int(endpoint)],
                "context_actions": part["ctx_actions"][i],
                "world_order": np.arange(context.shape[0]),
                "initial_hearts": d._heart_count(
                    torch.as_tensor(part["ctx"][i, :, -1, d.HEARTS])
                ).numpy(),
            },
        )
    for i in np.flatnonzero(pkeep):
        context = torch.as_tensor(press["ctx"][i])
        own = np.repeat(press["ctx_actions"][i][None], context.shape[0], axis=0)
        step = int(np.max(press["step"][i]))
        jump = press["base"][i].copy()
        jump[np.arange(jump.shape[0]), press["step"][i] - 1] = 1
        candidates = torch.as_tensor(
            np.repeat(
                np.stack([jump, press["base"][i]], axis=1).reshape(-1, jump.shape[-1])[
                    None, ..., :step
                ],
                context.shape[0],
                axis=0,
            )
        )
        candidate_actions = np.stack([jump, press["base"][i]], axis=1)
        fresh = torch.as_tensor(press["fresh"][i])
        fresh_last = fresh[:, :, -1].reshape(-1, fresh.shape[-1])
        fresh_actual = (
            condition_roller.pixels(fresh.reshape(-1, fresh.shape[-1])[:, None]).cpu().numpy()[:, 0]
        )
        fresh_actual = fresh_actual.reshape(*fresh.shape[:-1], *fresh_actual.shape[1:])
        before = fresh_last.repeat_interleave(2, dim=0)
        action = torch.zeros((before.shape[0], 2), dtype=before.dtype)
        action[::2, 0] = 1.0
        after = bank_lib.simulate(bank_lib.environment(True), before, action)[:, 0]
        simulated_height = after[:, d.DINO_Y].numpy().reshape(fresh.shape[0], fresh.shape[1], 2)
        np.testing.assert_allclose(simulated_height, press["height"][i], rtol=0, atol=1e-6)
        actual_hearts = (
            d._heart_count(after[:, d.HEARTS]).numpy().reshape(fresh.shape[0], fresh.shape[1], 2)
        )
        after_actual = (
            condition_roller.pixels(after[:, None])
            .cpu()
            .numpy()[:, 0]
            .reshape(*fresh.shape[:2], 2, *fresh_actual.shape[3:])
        )
        fresh_context = fresh.reshape(-1, *fresh.shape[2:])
        fresh_own = torch.as_tensor(press["fresh_actions"][i]).repeat(fresh.shape[0], 1)
        fresh_candidates = torch.tensor([[[1], [0]]], dtype=torch.long).repeat(
            fresh_context.shape[0], 1, 1
        )
        fresh_native, fresh_feedback, fresh_images = decoded_feedback_rollout(
            model, decoder, condition_roller, fresh_context, fresh_own, fresh_candidates
        )
        fresh_native_images = (
            decoder(
                torch.as_tensor(fresh_native[:, :, 3], device=device).reshape(
                    -1, fresh_native.shape[-1]
                )
            )
            .float()
            .cpu()
            .numpy()
        )
        fresh_native_images = fresh_native_images.reshape(fresh_images.shape)
        fresh_native_images = fresh_native_images.reshape(
            *fresh.shape[:2], 2, *fresh_images.shape[3:]
        )
        fresh_feedback_images = fresh_images.reshape(*fresh.shape[:2], 2, *fresh_images.shape[3:])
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
                "initial_hearts": d._heart_count(fresh[:, :, -1, d.HEARTS]).numpy(),
                "fresh_native": fresh_native.reshape(*fresh.shape[:2], 2, 4, -1),
                "fresh_feedback": fresh_feedback.reshape(*fresh.shape[:2], 2, 4, -1),
                "fresh_native_images": fresh_native_images,
                "fresh_feedback_images": fresh_feedback_images,
            },
        )
    manifest = {
        "bank_digest": bank_lib.digest(bank),
        "split": split,
        "families": selected.tolist(),
        "press_families": selected_press.tolist(),
        "decision_kind": "crossed",
        "lamp": "off",
        "records": records,
    }
    if provenance:
        manifest["provenance"] = provenance
    manifest_path = root / "decoded_feedback_manifest.json"
    manifest["manifest"] = str(manifest_path)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def display(rows, own, donor, condition):
    """Context rows ``(..., T, 14)`` under a condition, ``<lamp>`` or ``<lamp>+<swap>``. Only drawn nuisances change."""
    lamp, _, swap = condition.partition("+")
    rows = bank_lib.lamp_rows(torch.as_tensor(rows), own, donor, lamp)
    return bank_lib.swap_nuisance(rows, swap) if swap else rows


def in_range(heights, trained):
    """Whether ceiling heights lie in the ``(low, high)`` range the model's episodes were drawn from."""
    return (heights >= trained[0] - 1e-6) & (heights <= trained[1] + 1e-6)


def check_frames(frames, lamps, bank):
    """The section suffix for a model with this frame spec. Refuses frames at another size than the bank's, where its
    histories may not determine the outcomes, a decoy, and a primary case whose ceiling
    is outside the trained range."""
    kwargs, size = frames.get("kwargs") or {}, bank_lib.meta(bank)["spec"]["size"]
    if frames["size"] != size:
        raise ValueError(
            f"the bank holds at {size} px, this model's frames are {frames['size']} px"
        )
    if kwargs.get("decoy"):
        raise ValueError("this model's frames draw a decoy, which the bank does not place")
    trained = kwargs.get("ceiling")
    if not trained:
        return "free"
    decisions, presses = (bank_lib.section(bank, f"{k}_capped") for k in ("decision", "press"))
    used = decisions["ctx"][..., d.CEILING], presses["ceilings"]
    heights = np.unique(np.concatenate([x.ravel() for x in used]))
    if not in_range(heights, trained).all():
        raise ValueError(f"the bank's ceilings {heights} leave the trained range {list(trained)}")
    levels = kwargs.get("ceiling_levels")
    if levels and not np.isclose(heights[:, None], levels, rtol=0, atol=1e-6).any(axis=1).all():
        raise ValueError(f"the bank's ceilings {heights} leave the trained levels {list(levels)}")
    return "capped"


def margin(risk, hits):
    """Per world, the risk of the schedule that loses a heart minus the other's; positive where the ranking is right."""
    return np.where(hits[..., 0], risk[..., 0] - risk[..., 1], risk[..., 1] - risk[..., 0])


def correct(risk, hits, tol=1e-6):
    """Per world, whether the schedule that loses a heart has the higher risk, and whether the two are tied."""
    gap = margin(risk, hits)
    return gap > tol, np.abs(gap) <= tol


def frozen_rules(part):
    """Risks ``(n, 4, 2)`` of the two rules that see no motion, each with its setting chosen on development families.

    ``schedules`` prefers the later or the earlier presses. ``last_frame`` reads the cactus column, assumes one speed
    and counts the steps at which the cactus would meet a low dino.
    """
    hits = part["first_hit"] > 0
    fit = (part["split"] == 0) & np.isin(part["kind"], [0, 1])
    time = np.arange(1, part["schedules"].shape[-1] + 1)
    late = (part["schedules"] * time).sum(-1)[:, None].repeat(4, 1).astype(float)
    x = np.rint(part["ctx"][:, :, -1, d.CACTUS_X] * bank_lib.SIZE) - d.DINO_X * bank_lib.SIZE
    options = {"schedules": {"earlier safer": late, "later safer": -late}, "last_frame": {}}
    for speed in np.linspace(*bank_lib.SPEEDS, 25):
        meets = np.abs(x[..., None] - speed * time) < bank_lib.REACH
        risk = (meets[:, :, None] & ~part["clear"][:, None]).sum(-1).astype(float)
        options["last_frame"][round(float(speed), 3)] = risk
    chosen = {
        name: max(o, key=lambda k, o=o: correct(o[k][fit], hits[fit])[0].mean())
        for name, o in options.items()
    }
    return {name: options[name][k] for name, k in chosen.items()}, chosen


def _ranking(risk, hits, templates):
    """Families with all four worlds right, world pairs that differ in one factor, single worlds and ties."""
    right, tied = correct(risk, hits)
    by_template = [right.all(1)[templates == t].mean() for t in np.unique(templates)]
    pairs = {"position": ((0, 2), (1, 3)), "speed": ((0, 1), (2, 3))}
    return {
        "family": float(right.all(1).mean()),
        "family_by_template": float(np.mean(by_template)),
        **{f"{k}_pair": float(np.mean([right[:, p].all(1) for p in v])) for k, v in pairs.items()},
        "world": float(right.mean()),
        "tie": float(tied.mean()),
    }


def score_decisions(part, sources):
    """Scores per kind of the families from risks ``(n, 4, 2)`` per source."""
    out = {}
    for k, kind in enumerate(bank_lib.KINDS):
        m = part["kind"] == k
        if not m.any():
            continue
        out[kind] = {
            "families": int(m.sum()),
            "templates": len(np.unique(part["template"][m])),
            "effective_templates": bank_lib.effective(part["template"][m]),
        }
        for name, risk in sources.items():
            if kind == "no_effect":
                # The right answer is no difference, so a rule's risk units mean nothing here.
                if name not in ("schedules", "last_frame"):
                    gap = np.abs(risk[m][..., 0] - risk[m][..., 1])
                    out[kind][name] = {"false_effect": float(gap.mean())}
            else:
                out[kind][name] = _ranking(risk[m], part["first_hit"][m] > 0, part["template"][m])
    return out


def _error(pred, true):
    return {
        "n": len(true),
        "true_mean": float(true.mean()),
        "pred_mean": float(pred.mean()),
        "rmse": float(np.sqrt(((pred - true) ** 2).mean())),
        "zero_rmse": float(np.sqrt((true**2).mean())),
    }


def _fork(pred, true, templates):
    """Errors of one fork over the runner states of ``(n, 4)`` effects, scored by the sign of the true interaction.

    Runner state ``i`` has worlds ``2i`` (low bar) and ``2i + 1`` (high bar); its interaction is the effect under the
    low bar minus the one under the high bar. Per sign: the pairs, the error in each world and in the interaction, the
    share whose predicted interaction has the true sign, and the timings they cover. With both signs, ``balanced`` is
    their mean, against the error of predicting no interaction.
    """
    low, high = [slice(i, None, 2) for i in (0, 1)]
    p_low, p_high, t_low, t_high = (x[:, s].ravel() for x in (pred, true) for s in (low, high))
    templates = np.repeat(templates, 2)
    sign = np.sign(np.round(t_low - t_high, 3))
    out = {}
    for value, name in ((1, "positive"), (-1, "negative"), (0, "none")):
        m = sign == value
        if not m.any():
            continue
        out[name] = {
            "pairs": int(m.sum()),
            "timings": len(np.unique(templates[m])),
            "low": _error(p_low[m], t_low[m]),
            "high": _error(p_high[m], t_high[m]),
            "interaction": _error(p_low[m] - p_high[m], t_low[m] - t_high[m]),
        }
        if value:
            out[name]["sign_correct"] = float((np.sign(p_low[m] - p_high[m]) == value).mean())
    if "positive" in out and "negative" in out:
        both = (out["positive"], out["negative"])
        out["balanced"] = {
            "sign_correct": float(np.mean([o["sign_correct"] for o in both])),
            "rmse": float(np.mean([o["interaction"]["rmse"] for o in both])),
            "zero_rmse": float(np.mean([o["interaction"]["zero_rmse"] for o in both])),
        }
    return out


def score_presses(part, effects):
    """Errors of the predicted second-press effect ``(n, world, stratum)`` per fork, against predicting none."""
    true = part["height"][..., 0] - part["height"][..., 1]
    out = {"cases": len(true), "timings": len(np.unique(part["template"]))}
    for s, stratum in enumerate(part["stratum"][0]):
        cell = out[bank_lib.STRATA[stratum]] = {}
        for fork, pred in effects.items():
            p, t = pred[..., s], true[..., s]
            if true.shape[1] == 4:
                cell[fork] = _fork(p, t, part["template"])
            else:
                cell[fork] = {"free": _error(p[:, 0], t[:, 0])}
    return out


def local_contrast(part, real, threshold):
    """What the effect read from real frames shows of the true one, by bar height: the mean read where the press acts
    minus where it does not, as a share of the true change (``ACTS``). ``min`` is over the bar heights, and ``passed``
    compares it with ``threshold``."""
    true = part["height"][..., 0] - part["height"][..., 1]
    read, bar = real, np.broadcast_to(part["ceilings"][..., None], true.shape)
    by_bar = {}
    for c in np.unique(bar):
        at = bar == c
        acting, idle = at & (true > bank_lib.ACTS / 2), at & (np.abs(true) < 1e-6)
        if acting.any() and idle.any():
            by_bar[f"{c:.3f}"] = {
                "read_acting": float(read[acting].mean()),
                "read_idle": float(read[idle].mean()),
                "contrast": float((read[acting].mean() - read[idle].mean()) / bank_lib.ACTS),
            }
    low = min(v["contrast"] for v in by_bar.values())
    return {"by_bar": by_bar, "min": low, "threshold": threshold, "passed": bool(low >= threshold)}


def rollout_head(roller, ceiling, horizon, n, seed, condition, ceiling_levels=None):
    """A heart classifier fitted on predicted frames, one random step each, of ``n`` random rollouts from natural starts
    with the runner below its bar, shown under ``condition``. Starts are drawn until ``n`` of them are valid."""
    env = (
        snv.make("Dino", num_envs=1, device="cpu", ceiling=ceiling, ceiling_levels=ceiling_levels)
        if ceiling
        else bank_lib.environment(False)
    )
    rng = np.random.default_rng([seed, 2**30])
    rows = []
    while sum(map(len, rows)) < n:
        start = env._start(n, rng)
        if ceiling:
            start = start[start[:, d.DINO_Y] <= min(ceiling_levels or ceiling)]
        rows.append(start)
    rows = torch.cat(rows)[:n]
    commands = (rng.random((n, 2 + horizon)) < 0.5).astype(np.uint8)
    ctx = bank_lib.context(env, rows, torch.from_numpy(commands[:, :2]))
    true = bank_lib.simulate(env, ctx[:, -1], torch.from_numpy(commands[:, 2:]))
    drawn = display(ctx, commands[:, :2], np.roll(commands, 1, 0)[:, :2], condition)
    emb = roller.rollout(drawn, commands[:, :2], commands[:, None, 2:])[:, 0, 3:]
    step = rng.integers(0, horizon, n)
    return fit_classifier(
        emb[np.arange(n), step], bank_lib.hearts_of(true)[torch.arange(n), step].numpy()
    )


def _flat_worlds(x, w):
    """``(n, ...)`` arrays repeated for ``w`` worlds, ``(n w, ...)``."""
    return np.repeat(x, w, 0)


def measure(
    model, lat, bank, transform, normalize, ids, frames,
    lamps=("off",), display=None, split="evaluation", families=None, checkpoint=None,
    checkpoint_hash=None, device="cuda", batch_size=32, gate_r2=0.5, local_min=0.5,
    real_min=0.9, budget=2000, seed=0,
):  # fmt: skip
    """Scores of ``model`` on one split of ``bank``, and one record per family and condition.

    ``frames`` is the frame spec of the model's data; its settings choose the sections with or without a ceiling.
    ``display`` is the lamp the model trained on (by default the one its frames draw, else ``off``): it must be among
    ``lamps``, the readouts of rollouts are fitted on it and the nuisance swaps are applied to it. ``lat`` holds the
    real encoded frames the readouts are fitted on, and ``budget`` is the number of labelled examples each of the two
    heart classifiers is fitted on (``head_labels`` records the counts). ``families`` limits the cases per section, for a
    smoke run. The global height R² gate is fitted on native real frames and applies to every condition.
    """
    if lat.embedding != "projector":
        raise ValueError("the readouts are applied to rollout predictions, which are projector embeddings")  # fmt: skip
    name = check_frames(frames, lamps, bank)
    kwargs = frames.get("kwargs") or {}
    ceiling = kwargs.get("ceiling")
    native = kwargs.get("lamp") or "off"
    if display is not None and display != native:
        raise ValueError(f"display {display} does not match the native {native} renderer")
    display = native
    if display not in lamps:
        raise ValueError(
            f"the model trained on the {display} lamp, which is not among {list(lamps)}"
        )
    conditions = [
        display,
        *(lamp for lamp in lamps if lamp != display),
        *(f"{display}+{s}" for s in SWAPS),
    ]
    spec = bank_lib.meta(bank)["spec"]
    horizon = spec["horizon"]
    roller = Roller(model, transform, normalize, ids, device, batch_size)
    readout, r2 = fit_readouts(lat, budget, seed=seed)
    readout["rollout_classifier"] = rollout_head(
        roller, ceiling, horizon, budget, seed, display, kwargs.get("ceiling_levels")
    )
    heads = {k: head_identity(v) for k, v in sorted(readout.items())}
    shared = {
        "bank": bank_lib.digest(bank), "spec": spec, "checkpoint": checkpoint, "checkpoint_sha256": checkpoint_hash,
        "seed": seed, "display": display, "readout": hashlib.sha256("".join(heads.values()).encode()).hexdigest()[:16],
        "split": split,
    }  # fmt: skip

    def select(part):
        family = np.unique(part["family"][part["split"] == bank_lib.SPLITS.index(split)])
        return np.isin(part["family"], family[:families])

    decisions, presses = (
        bank_lib.section(bank, f"{kind}_{name}") for kind in ("decision", "press")
    )
    rules, chosen = frozen_rules(decisions)
    keep, keep_press = select(decisions), select(presses)
    rules = {k: v[keep] for k, v in rules.items()}
    decisions = {k: v[keep] for k, v in decisions.items()}
    presses = {k: v[keep_press] for k, v in presses.items()}
    out = {
        **shared,
        "section": name,
        "frozen_rules": chosen,
        "heads": heads,
        "head_labels": {k: v.n_labels for k, v in readout.items() if hasattr(v, "n_labels")},
        "conditions": {},
    }
    out["gate"] = {"dino_y_r2": r2["dino_y"], "hearts_r2": r2["hearts"], "threshold": gate_r2}
    records, before = [], None
    for position, condition in enumerate(conditions):
        condition_roller = roller.for_condition(condition)
        press = _press_effects(condition_roller, presses, readout, condition, name == "capped")
        sources, heights, changed = _decision_risks(condition_roller, decisions, readout, condition)
        if "+" in condition and not changed.all():
            raise ValueError(f"{condition} leaves the frames of some families unchanged")
        hits = decisions["first_hit"] > 0
        real = sources["real"] > 0.5
        recall = {"real_hit_recall": float(real[hits].mean()), "real_pass_recall": float((~real[~hits]).mean())}  # fmt: skip
        ok = {
            "press": r2["dino_y"] >= gate_r2,
            "decision": r2["hearts"] >= gate_r2 and min(recall.values()) >= real_min,
        }
        result = out["conditions"][condition] = {"gate_passed": ok, **recall}
        result["local_contrast"] = local_contrast(presses, press["real"], local_min)
        result["press"] = (
            score_presses(presses, press)
            if ok["press"]
            else "not measurable: the height probe fails on real frames"
        )
        shown = sources if ok["decision"] else {k: v for k, v in sources.items() if k == "real"}
        result["decision"] = score_decisions(decisions, {**shown, **rules})
        right = correct(sources["model"], hits)[0].all(1)
        if position == 0:
            before = right if ok["decision"] else None
        crossed = decisions["kind"] == 0
        if ok["decision"] and before is not None:
            # Over every family, so a change of display can also turn a wrong family right.
            table = [[int((crossed & (before == a) & (right == b)).sum()) for b in (True, False)] for a in (True, False)]  # fmt: skip
            result["crossed_right_before_and_after"] = table
        common = {**shared, "condition": condition}
        valid = hits[..., 0] != hits[..., 1]
        for i in range(len(hits)):
            records.append({
                **common, "section": f"decision_{name}", "kind": bank_lib.KINDS[decisions["kind"][i]],
                **{k: decisions[k][i].tolist() for k in ("family", "template", "control", "ctx_actions", "schedules", "donor", "first_hit", "settled", "endpoint")},
                "gate_passed": ok["decision"], "right": None if decisions["kind"][i] == 2 else right[i].item(), "changed_pixels": int(changed[i]),
                "valid_world": valid[i].tolist(),
                "loss_probability": {k: v[i].tolist() for k, v in sources.items()},
                "margin": {k: margin(v[i], hits[i]).tolist() for k, v in sources.items()},
                "tied": {k: correct(v[i], hits[i])[1].tolist() for k, v in sources.items()},
                "height": heights[i].tolist(), "true_height": decisions["end"][i, ..., d.DINO_Y].tolist(),
            })  # fmt: skip
        for i in range(len(presses["family"])):
            records.append({
                **common, "section": f"press_{name}",
                **{k: presses[k][i].tolist() for k in ("family", "template", "ceilings", "ctx_actions", "base", "donor", "step")},
                "stratum": [bank_lib.STRATA[s] for s in presses["stratum"][i]], "gate_passed": ok["press"],
                "true_height": presses["height"][i].tolist(),
                "effect": {k: v[i].tolist() for k, v in press.items()},
            })  # fmt: skip
    return out, records


def _press_effects(roller, part, readout, condition, capped):
    """Height read after the second press minus after waiting, at the step of the press: ``(n, world, stratum)`` per
    fork, predicted for ``original`` and ``fresh``, from the simulator's frames for ``real``. ``capped`` is the physics
    of the section: the simulator the ``real`` frames come from has the ceiling of the case or none."""
    n, w, s = part["height"].shape[:3]
    top = part["step"].max()
    jump = part["base"].copy()
    jump[np.arange(n)[:, None], np.arange(s)[None], part["step"] - 1] = 1
    second = np.stack([jump, part["base"]], 2).reshape(n, 2 * s, -1)[:, :, :top]
    own, donor = (_flat_worlds(x, w) for x in (part["ctx_actions"], part["donor"]))
    ctx = display(part["ctx"].reshape(n * w, 3, -1), own, donor[:, :2], condition)
    emb = roller.rollout(ctx, own, _flat_worlds(second, w))[:, :, 3:]
    at = _flat_worlds(part["step"], w) - 1
    rows = np.arange(n * w)[:, None]
    column = np.arange(s)[None]

    def height(z):
        flat = z.reshape(-1, z.shape[-1]).astype(np.float64)
        return readout["dino_y"].predict(flat).reshape(z.shape[:-1])

    effects = {
        "original": (
            height(emb[rows, 2 * column, at]) - height(emb[rows, 2 * column + 1, at])
        ).reshape(n, w, s)
    }
    own = _flat_worlds(part["fresh_actions"], w).reshape(-1, 2)
    shown = np.stack([donor[rows, at + k] for k in range(2)], -1).reshape(-1, 2)
    ctx = display(part["fresh"].reshape(n * w * s, 3, -1), own, shown, condition)
    once = np.tile(np.array([[[1], [0]]], np.uint8), (len(own), 1, 1))
    z = height(roller.rollout(ctx, own, once)[:, :, 3])
    effects["fresh"] = (z[:, 0] - z[:, 1]).reshape(n, w, s)
    before = torch.as_tensor(part["fresh"][..., -1, :]).reshape(-1, 14).repeat_interleave(2, 0)
    act = torch.from_numpy(once).reshape(-1, 1)
    frames = torch.cat(
        [before[:, None], bank_lib.simulate(bank_lib.environment(capped), before, act)], 1
    )
    frames = display(frames, act, np.repeat(donor[rows, at + 2], 2)[:, None], condition)
    z = height(roller.encode(frames[:, 1])).reshape(-1, 2)
    effects["real"] = (z[:, 0] - z[:, 1]).reshape(n, w, s)
    return effects


def _decision_risks(roller, part, readout, condition):
    """Loss probabilities ``(n, 4, 2)`` per source, predicted end heights, and drawn pixels changed by the swap."""
    n = len(part["family"])
    own, donor, schedules = (
        _flat_worlds(part[k], 4) for k in ("ctx_actions", "donor", "schedules")
    )
    rows = part["ctx"].reshape(n * 4, 3, -1)
    ctx = display(rows, own, donor[:, :2], condition)
    plain = display(rows, own, donor[:, :2], condition.partition("+")[0])
    changed = np.array([
        int((roller.pixels(a[None]) != roller.pixels(b[None])).any(2).sum()) for a, b in zip(ctx[::4], plain[::4], strict=True)
    ])  # fmt: skip
    emb = roller.rollout(ctx, own, schedules)
    endpoint = _flat_worlds(part["endpoint"], 4)
    end = emb[np.arange(n * 4), :, 2 + endpoint].reshape(n, 4, 2, -1)
    copy = np.repeat(emb[:, :1, 2], 2, 1).reshape(n, 4, 2, -1)
    # The endpoint's lamp shows the last command before it, of the branch itself or of the donor.
    last = part["endpoint"][:, None] - 1
    shown = np.take_along_axis(part["schedules"], last[..., None], -1)[..., 0]  # (n, 2)
    other = np.repeat(np.take_along_axis(part["donor"], last + 2, 1), 2, 1)
    frames = np.repeat(part["end"][:, :, :, None], 2, 3)  # the lamp lights the second row of a pair
    own_end, donor_end = (np.repeat(x[:, None], 4, 1)[..., None] for x in (shown, other))
    real = roller.encode(display(frames, own_end, donor_end, condition)[..., 1, :])
    start = bank_lib.hearts_of(torch.as_tensor(part["ctx"][:, :, -1])).numpy()[..., None]
    risks = {
        "model": loss_probability(readout["classifier"], end, start),
        "model_rollout_head": loss_probability(readout["rollout_classifier"], end, start),
        "real": loss_probability(readout["classifier"], real, start),
        "copy": loss_probability(readout["classifier"], copy, start),
    }
    heights = readout["dino_y"].predict(end.reshape(-1, end.shape[-1]).astype(np.float64))
    return risks, heights.reshape(n, 4, 2), changed
