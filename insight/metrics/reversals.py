"""Score a world model on the Dino reversal bank (``insight.data.reversals``).

The model is rolled out from the three context frames and the two executed context actions with
``LeWM.rollout``, whose first candidate action leaves the last context frame. Two readouts decode the
predictions, both fitted on real encoded frames of independent episodes (the train side of the measure's
latents) and applied unchanged:

- a linear probe for the dino's height (``probes.fit_probe``), for part a: the effect of jumping now against
  waiting, at steps 1 to 5 before contact, grounded and airborne histories apart, and its interaction between
  the two worlds of a pair (for phase pairs the true interaction is zero, since the cactus does not move the
  dino before contact, so the interaction there is a false-interaction control);
- a linear heart-count classifier, for part b: the probability of having lost a heart at the end of a
  schedule, which ranks the schedules of a pair.

A part is scored only where its readout is good on held-out real frames (linear R^2 at least ``gate_r2``).
Ranking is also read through real endpoints (the simulator's end frame), a copy of the last context frame and
the schedule alone (more presses riskier, then later presses, or the reverse, whichever scores higher), and
through a second head fitted on predicted endpoints of ordinary random rollouts.

"Safe" means no heart lost within the bank's horizon. The outcomes of a ceiling pair are mostly not settled
then, since the cactus has not yet passed the dino; the stable family only checks that a choice does not flip,
so it is read beside its schedule-only score.
"""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from insight.data import reversals as bank_lib
from insight.envs import dino as d
from insight.metrics import probes
from insight.metrics.suite import _frames, _split

STEPS = bank_lib.EFFECT_STEPS


def fit_readouts(lat, max_train=20000, max_test=5000, seed=0):
    """Linear probes of the dino's height and the heart count on real frames, and the heart classifier.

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
    readout["classifier"] = fit_classifier(x_tr, labels["hearts"][tr])
    return readout, r2


def fit_classifier(z, hearts):
    """Multinomial logistic regression of the heart count on standardized embeddings."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(
        z.astype(np.float64), hearts
    )


def loss_probability(classifier, z, start_hearts):
    """Probability that the count read from embeddings ``z`` is below ``start_hearts``, per row."""
    probabilities = classifier.predict_proba(z.reshape(-1, z.shape[-1]))
    start = np.broadcast_to(start_hearts, z.shape[:-1]).reshape(-1, 1)
    below = classifier.classes_[None] < start
    return (probabilities * below).sum(1).reshape(z.shape[:-1])


def _normalize(normalize, actions):
    """Actions in the units the model trained on, by the dataset's own transform."""
    return normalize({"action": actions.reshape(-1, 1).float()})["action"].reshape(actions.shape)


def _pixels(transform, ids, rows, device):
    batch = {"state": rows.to(device)}
    for name in ids.values():
        batch[name] = torch.zeros(rows.shape[:2], dtype=torch.long, device=device)
    return transform(batch)["pixels"]


@torch.inference_mode()
def rollouts(
    model, transform, normalize, ids, ctx, own, donor, candidates, mode, device, batch_size=32
):
    """Predicted embeddings ``(n, W, K, 3 + T, D)`` of ``K`` candidate schedules ``(n, K, T)`` from each of
    the ``W`` worlds' context rows ``(n, W, 3, 14)``; the first three are the encoded context frames.

    ``own`` are the executed context actions ``(n, 2)`` and ``donor`` the donor commands ``(n, >= 2)``.
    """
    transform.to(device)
    n, w = ctx.shape[:2]
    out = []
    for i in range(0, n, batch_size):
        part = slice(i, i + batch_size)
        rows = torch.as_tensor(ctx[part]).flatten(0, 1)
        past = torch.as_tensor(own[part]).repeat_interleave(w, 0)
        shown = torch.as_tensor(donor[part])[:, :2].repeat_interleave(w, 0)
        pixels = _pixels(transform, ids, bank_lib.lamp_rows(rows, past, shown, mode), device)
        k = candidates.shape[1]
        history = _normalize(normalize, past.float())[:, None, :, None].expand(-1, k, -1, -1)
        plan = torch.as_tensor(candidates[part]).repeat_interleave(w, 0).float()
        info = {"pixels": pixels[:, None], "action_history": history.to(device)}
        plan = _normalize(normalize, plan)[..., None].to(device)
        emb = model.rollout(info, plan)["predicted_emb"]
        out.append(emb.float().cpu().unflatten(0, (-1, w)))
    return torch.cat(out).numpy()


@torch.inference_mode()
def encode_rows(model, transform, ids, rows, device, batch_size=256):
    """Embeddings ``(..., D)`` of ``(..., 14)`` state rows, each drawn as a one-frame window."""
    transform.to(device)
    flat = torch.as_tensor(rows).reshape(-1, 1, rows.shape[-1])
    out = [
        model.encode({"pixels": _pixels(transform, ids, flat[i : i + batch_size], device)})["emb"]
        for i in range(0, len(flat), batch_size)
    ]
    return torch.cat(out).float().cpu().reshape(*rows.shape[:-1], -1).numpy()


def _stats(pred, true, valid):
    """Error of predicted against true effects ``(..., STEPS)`` over the valid steps, against predicting none."""
    per_step = []
    for k in range(STEPS):
        m = valid[..., k]
        p, t = pred[..., k][m], true[..., k][m]
        err = p - t
        per_step.append(
            {
                "n": int(m.sum()),
                "true_mean": float(t.mean()) if m.any() else None,
                "pred_mean": float(p.mean()) if m.any() else None,
                "mae": float(np.abs(err).mean()) if m.any() else None,
                "rmse": float(np.sqrt((err**2).mean())) if m.any() else None,
                "zero_rmse": float(np.sqrt((t**2).mean())) if m.any() else None,
            }
        )
    p, t = pred[valid], true[valid]
    pooled = {"n": int(valid.sum()), "mean_abs_pred": float(np.abs(p).mean()) if len(p) else None}
    if len(p) > 1 and t.std() > 0:
        pooled["slope"] = float(np.polyfit(t, p, 1)[0])
        pooled["r2"] = float(1 - ((p - t) ** 2).sum() / ((t - t.mean()) ** 2).sum())
    return {"per_step": per_step, "pooled": pooled}


def jump_effect(bank, factor, emb, readout):
    """Part a for one factor. ``emb`` is ``(n, 2, 4, 3 + T, D)`` for the schedules A, B, jump now, wait."""
    items = np.flatnonzero(_factor_items(bank, factor))
    first = items[np.unique(bank["history"][items], return_index=True)[1]]
    z = emb[first][:, :, 2:, 3 : 3 + STEPS]
    flat = z.reshape(-1, z.shape[-1])
    y = readout["dino_y"].predict(flat).reshape(z.shape[:-1])  # (m, world, jump/wait, steps)
    pred = y[:, :, 0] - y[:, :, 1]
    true = bank["effect_y"][first, :, 0] - bank["effect_y"][first, :, 1]
    hit = bank["effect_hit"][first].astype(int)  # (m, world, jump/wait)
    contact = np.where(hit > 0, hit, 99).min(-1)  # first step with a hit under either schedule
    valid = np.arange(1, STEPS + 1)[None, None] < contact[..., None]  # (m, world, steps)
    ground = bank_lib.grounded(torch.as_tensor(bank["ctx"][first][:, :, -1]).flatten(0, 1))
    ground = ground.reshape(len(first), 2).numpy()
    out = {"histories": len(first)}
    for name, rows in (("grounded", ground), ("airborne", ~ground)):
        m = rows[..., None] & valid
        out[name] = _stats(pred, true, m)
        both = rows.all(1)[:, None] & valid.all(1)
        diff = pred[:, 0] - pred[:, 1]
        true_diff = true[:, 0] - true[:, 1]
        out[name]["interaction"] = _stats(diff, true_diff, both)
    return out


def _factor_items(bank, factor):
    kinds = [i for i, k in enumerate(bank_lib.KINDS) if k.startswith(factor)]
    return np.isin(bank["kind"], kinds)


def _gap(p, hits):
    """Loss probability of the schedule that loses a heart minus that of the safe one, per world."""
    lost = np.take_along_axis(p, hits.argmax(-1, keepdims=True), -1)[..., 0]
    return lost - np.take_along_axis(p, (~hits).argmax(-1, keepdims=True), -1)[..., 0]


def _ranking(p, hits, family, tol):
    """Accuracy of probabilities ``p`` (n, world, slot) against which schedule loses a heart."""
    if family in ("reversal", "stable"):
        gap = _gap(p, hits)
        correct = gap > tol
        return {
            "n": len(p),
            "pair_accuracy": float(correct.all(1).mean()),
            "single_accuracy": float(correct.mean()),
            "tie_rate": float((np.abs(gap) <= tol).mean()),
        }
    if family == "effect":
        gap = np.take_along_axis(p[..., 0], hits[..., 0].argmax(1)[:, None], 1)[:, 0]
        gap = gap - np.take_along_axis(p[..., 0], (~hits[..., 0]).argmax(1)[:, None], 1)[:, 0]
        return {
            "n": len(p),
            "single_accuracy": float((gap > tol).mean()),
            "tie_rate": float((np.abs(gap) <= tol).mean()),
        }
    return {
        "n": len(p),
        "false_effect": float(np.abs(p[..., 0] - p[..., 1]).mean()),
        "mean_loss_probability": float(p.mean()),
    }


def heart_ranking(bank, factor, sources, tol=1e-6, real_min=0.9):
    """Part b for one factor. ``sources`` maps a name to ``(n, world, slot)`` loss probabilities of every item."""
    in_factor = _factor_items(bank, factor)
    hits = bank["first_hit"] > 0
    out = {}
    for family in bank_lib.FAMILIES:
        kind = f"{factor}_{family}"
        if kind not in bank_lib.KINDS:
            continue
        rows = bank["kind"] == bank_lib.KINDS.index(kind)
        if rows.any():
            # Schedules alone give no probability to compare on the controls without a right answer.
            alone = family in ("both_safe", "both_unsafe")
            out[kind] = {
                name: _ranking(p[rows], hits[rows], family, tol)
                for name, p in sources.items()
                if not (alone and name.startswith("action_only"))
            }
            # A schedule-only rule has no world to look at, so either direction may be the right one.
            fewer = out[kind].pop("action_only_fewer", None)
            if fewer and "single_accuracy" in fewer:
                more = out[kind]["action_only"]
                out[kind]["action_only"] = max(more, fewer, key=lambda r: r["single_accuracy"])
    real = out.get(f"{factor}_reversal", {}).get("real")
    out["instrument_ok"] = bool(real and real["pair_accuracy"] >= real_min)
    out["items"] = int(in_factor.sum())
    return out


def ordinary_head(
    model, transform, normalize, ids, envs, factor, horizon, n, seed, mode, device, batch_size
):
    """A heart classifier fitted on predicted endpoints of random rollouts from independent natural starts."""
    env = envs[factor]
    rng = np.random.default_rng([seed, 2**30])
    rows = env._start(n, rng)
    own = torch.from_numpy((rng.random((n, 2)) < 0.5).astype(np.int64))
    plan = torch.from_numpy((rng.random((n, 1, horizon)) < 0.5).astype(np.int64))
    ctx = bank_lib.context(env, rows, own)
    donor = torch.cat([own, plan[:, 0]], 1).roll(1, 0)
    end = bank_lib.simulate(env, ctx[:, -1], plan[:, 0])[:, -1]
    emb = rollouts(
        model, transform, normalize, ids, ctx[:, None], own, donor, plan, mode, device, batch_size
    )
    labels = bank_lib.hearts_of(end).numpy()
    return fit_classifier(emb[:, 0, 0, -1], labels)


def measure(
    model,
    lat,
    bank,
    transform,
    normalize,
    ids,
    factors=("phase",),
    lamp="off",
    device="cuda",
    batch_size=32,
    gate_r2=0.5,
    real_min=0.9,
    tol=1e-6,
    ordinary=2000,
    seed=0,
):
    """Score ``model`` on ``bank``. ``lat`` holds the real encoded frames the readouts are fitted on.

    ``factors`` are the worlds the model's frames can show: ``ceiling`` only for a model whose frame spec
    draws it. ``lamp`` is ``off``, ``coupled`` or ``replay``, the rendering of the recorded histories.
    """
    if lat.embedding != "projector":
        raise ValueError(
            "the readouts are applied to rollout predictions, which are projector embeddings"
        )
    horizon = bank_lib.meta(bank)["horizon"]
    if horizon < STEPS:
        raise ValueError(
            f"the jump effect is scored over {STEPS} steps, so the bank's horizon must be at least that"
        )
    readout, r2 = fit_readouts(lat, seed=seed)
    envs = bank_lib.environments()
    gate = {"dino_y_r2": r2["dino_y"], "hearts_r2": r2["hearts"], "threshold": gate_r2}
    out = {"gate": gate, "lamp": lamp, "bank": bank_lib.meta(bank)["counts"], "factors": {}}
    for factor in factors:
        rows = np.flatnonzero(_factor_items(bank, factor))
        part = {k: v[rows] for k, v in bank.items() if k not in ("meta",)}
        jump = np.zeros((len(rows), 1, horizon), dtype=np.uint8)
        jump[..., 0] = 1
        wait = np.zeros_like(jump)
        candidates = np.concatenate([part["schedules"], jump, wait], 1)
        args = (model, transform, normalize, ids, part["ctx"], part["ctx_actions"], part["donor"])
        emb = rollouts(*args, candidates, lamp, device, batch_size)
        result = {}
        if r2["dino_y"] >= gate_r2:
            result["jump_effect"] = jump_effect(part, factor, emb, readout)
        else:
            result["jump_effect"] = "not measurable: dino height probe fails on real frames"
        if r2["hearts"] >= gate_r2:
            start = bank_lib.hearts_of(torch.as_tensor(part["ctx"][:, :, -1])).numpy()  # (n, world)
            end = torch.as_tensor(part["end"])
            own_full = torch.cat(
                [
                    torch.as_tensor(part["ctx_actions"])[:, None].expand(-1, 2, -1),
                    torch.as_tensor(part["schedules"]),
                ],
                -1,
            )
            donor_full = torch.as_tensor(part["donor"])[:, None, :].expand(-1, 2, -1)
            last = bank_lib.shown_lamp(own_full, donor_full, lamp)[..., -1]
            end = end.clone()
            end[..., d.LAMP] = last[:, None].to(end.dtype)
            real = encode_rows(model, transform, ids, end, device)
            second = ordinary_head(
                model,
                transform,
                normalize,
                ids,
                envs,
                factor,
                horizon,
                ordinary,
                seed,
                lamp,
                device,
                batch_size,
            )

            def probability(z, head=readout["classifier"], start=start):
                return loss_probability(head, z, start[:, :, None])

            predicted = emb[:, :, :2, 3 + horizon - 1]
            steps = np.arange(1, horizon + 1)
            # More presses are riskier, and among equal counts the later ones; a world-blind rule.
            risk = part["schedules"].sum(-1) * 1000.0 + (part["schedules"] * steps).sum(-1)
            presses = np.broadcast_to(risk[:, None], predicted.shape[:3])
            sources = {
                "model": probability(predicted),
                "model_ordinary_head": probability(predicted, second),
                "real": probability(real),
                "copy": probability(np.repeat(emb[:, :, 0, 2][:, :, None], 2, 2)),
                "action_only": presses,
                "action_only_fewer": -presses,
            }
            ranking = heart_ranking(part, factor, sources, tol, real_min)
            if ranking["instrument_ok"]:
                ranking["nuisance"] = nuisance_invariance(
                    part, factor, args, candidates, lamp, readout, horizon, start, sources["model"],
                    device, batch_size, tol,
                )  # fmt: skip
            else:
                for scores in ranking.values():
                    if isinstance(scores, dict):
                        for name in ("model", "model_ordinary_head"):
                            scores.pop(name, None)
                ranking["model"] = "no score: real endpoints fail the readout"
            result["heart_ranking"] = ranking
        else:
            result["heart_ranking"] = "not measurable: heart probe fails on real frames"
        out["factors"][factor] = result
    return out


def nuisance_invariance(
    part, factor, args, candidates, lamp, readout, horizon, start, base, device, bs, tol
):
    """Share of correctly ranked reversal pairs that stay correct after the sky tint or the cloud phase is
    moved. The physics, hence the right answer, does not change."""
    kind = bank_lib.KINDS.index(f"{factor}_reversal")
    rows = part["kind"] == kind
    hits = part["first_hit"][rows] > 0
    res = {}
    for which in ("tint", "clouds"):
        ctx = bank_lib.swap_nuisance(torch.as_tensor(part["ctx"][rows]), which).numpy()
        model, transform, normalize, ids = args[:4]
        emb = rollouts(
            model, transform, normalize, ids, ctx, part["ctx_actions"][rows], part["donor"][rows],
            candidates[rows][:, :2], lamp, device, bs,
        )  # fmt: skip
        p = loss_probability(
            readout["classifier"], emb[:, :, :2, 3 + horizon - 1], start[rows][:, :, None]
        )
        was = _correct(base[rows], hits, tol)
        now = _correct(p, hits, tol)
        res[which] = {
            "pairs_correct_before": int(was.sum()),
            "kept": float(now[was].mean()) if was.any() else None,
        }
    return res


def _correct(p, hits, tol):
    return (_gap(p, hits) > tol).all(1)
