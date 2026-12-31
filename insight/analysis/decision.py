"""Analyze matched development decision forecasts and their ranking sensitivity."""

import json
from pathlib import Path

import numpy as np

CASE_HASH = "55fe31a67b4575d58de1c1b35e9531bbf48aafc700aded1064ebbf84c12dc1fa"
WINDOW_HASH = "1e2a660ee0da6d4f51cadee90ea0fcc62c8e18a59e5875aace0bd9a5e5246d70"
TOLERANCE = 1e-6
# Worlds that differ only in the named factor.
FACTOR_PAIRS = {"position": ((0, 2), (1, 3)), "speed": ((0, 1), (2, 3))}
OFFSET_METRICS = ("shared_gap", "solved", "recoverable", "unresolved")
OFFSET_STATUS = "exploratory, retrospective, oracle-assisted"


def _points(hits, risk):
    from insight.metrics.reversals import correct

    right, tied = correct(risk, hits)
    unsafe = ~(right | tied)
    return {
        "strict": right.all(axis=1).astype(float),
        "fair": unsafe.mean(axis=1) + 0.5 * tied.mean(axis=1),
        "lower": unsafe.mean(axis=1),
        "upper": (unsafe | tied).mean(axis=1),
        "counts": {
            "strict": int(right.all(axis=1).sum()),
            "correct": int(right.sum()),
            "unsafe": int(unsafe.sum()),
            "ties": int(tied.sum()),
            "position_pairs": int(sum(right[:, p].all(axis=1).sum() for p in ((0, 2), (1, 3)))),
            "speed_pairs": int(sum(right[:, p].all(axis=1).sum() for p in ((0, 1), (2, 3)))),
        },
    }


def family_diagnostics(risk, hits):
    """Paired outcomes of each four-world family, one ``(n,)`` array per metric.

    ``risk`` and ``hits`` are ``(n, 4, 2)``: the two candidate schedules in four worlds. ``response`` (the risk gap
    moves toward the new winner between two worlds) and ``switch`` (both worlds ranked right) are the directional
    response and paired success of JEPA's Last Exam (arXiv 2612.45727), section 3.2, averaged over the two pairs of a
    factor. ``shared_gap`` extends the offset condition of its section 3.3 from one pair to the whole family: with
    ``m = P(hit|B) - P(hit|A)``, it is the smallest ``m`` where A wins minus the largest where B wins, and one offset
    ``b`` ranks all four worlds right only if it exceeds twice the tolerance. ``solved``, ``recoverable`` and
    ``unresolved`` partition the families. The winners alternate, so ``shared_gap`` is the smallest of the four paired
    gap movements, and ``movement``, their mean, is the same for position and speed. The offset is placed using the true winners, so ``recoverable`` is an
    oracle-assisted diagnostic and not a score a model reaches.
    """
    from insight.metrics.reversals import correct, margin

    hits = hits.astype(bool)
    if not (hits.sum(axis=-1) == 1).all():
        raise ValueError("each world needs exactly one losing schedule")
    gap = margin(risk, hits)
    right, tied = correct(risk, hits, TOLERANCE)
    a_wins = hits[..., 1]
    points = _points(hits, risk)
    values = {
        "strict": points["strict"],
        "accuracy": right.mean(axis=1),
        "ties": tied.mean(axis=1),
        "heart_loss": points["fair"],
    }
    values["movement"] = gap.sum(axis=1) / 2
    for factor, pairs in FACTOR_PAIRS.items():
        first, second = np.asarray(pairs).T
        if not (a_wins[:, first] != a_wins[:, second]).all():
            raise ValueError(f"the winner does not reverse with {factor}")
        movement = gap[:, first] + gap[:, second]
        response = movement > TOLERANCE
        switch = right[:, first] & right[:, second]
        values[f"response_{factor}"] = response.mean(axis=1)
        values[f"switch_{factor}"] = switch.mean(axis=1)
        values[f"response_without_switch_{factor}"] = (response & ~switch).mean(axis=1)
    shared = np.where(a_wins, gap, np.inf).min(axis=1) + np.where(a_wins, np.inf, gap).min(axis=1)
    solved = right.all(axis=1)
    recoverable = ~solved & (shared > 2 * TOLERANCE)
    values["shared_gap"] = shared
    values["solved"] = solved.astype(float)
    values["recoverable"] = recoverable.astype(float)
    values["unresolved"] = (~solved & ~recoverable).astype(float)
    return values


def template_interval(values, templates, draws):
    """95% interval of the family mean of ``values`` under draws ``(draws, templates)`` of whole templates."""
    _, inverse, sizes = np.unique(templates, return_inverse=True, return_counts=True)
    sums = np.bincount(inverse, weights=values)
    return np.quantile(sums[draws].sum(axis=1) / sizes[draws].sum(axis=1), [0.025, 0.975]).tolist()


def _summarize(items, templates, draws):
    unique, inverse, sizes = np.unique(templates, return_inverse=True, return_counts=True)
    rows, bootstrap = {}, {}
    for name, fields in items.items():
        point = _points(fields["hits"], fields["model"])
        row, boot = {"counts": point["counts"]}, {}
        for metric in ("strict", "fair", "lower", "upper"):
            sums = np.bincount(inverse, weights=point[metric], minlength=len(unique))
            boot[metric] = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
            boot["template_" + metric] = (sums / sizes)[draws].mean(axis=1)
            row[metric] = float(sums.sum() / len(templates))
            row["template_" + metric] = float((sums / sizes).mean())
            for key in (metric, "template_" + metric):
                row[key + "_ci95"] = np.quantile(boot[key], [0.025, 0.975]).tolist()
        rows[name], bootstrap[name] = row, boot
    pairs = {}
    for seed in (2, 3, 4):
        a, b = f"motion{seed}", f"pldm{seed}"
        if a not in rows or b not in rows:
            continue
        pairs[str(seed)] = {
            metric: {
                "difference_pldm_minus_motion": rows[b][metric] - rows[a][metric],
                "ci95": np.quantile(
                    bootstrap[b][metric] - bootstrap[a][metric], [0.025, 0.975]
                ).tolist(),
            }
            for metric in ("strict", "fair", "template_strict", "template_fair")
        }
    return {"rows": rows, "paired": pairs}


def analyze(*, records):
    """Use verified per-model records; keep original and post hoc rules separate."""
    from insight.metrics.reversals import margin
    from insight.provenance import digest

    eligible, sensitivity, gates = {}, {}, {}
    reference = None
    for cell, prefix in (("motion_dino_decision", "motion"), ("pldm_dino_decision", "pldm")):
        for seed in (2, 3, 4):
            try:
                record = records[cell][seed]["final"]
                paths = record["artifacts"]
                meta = json.loads(Path(paths["receipt"]).read_text())
                if digest(paths["predictions"]) != meta["raw"]:
                    raise ValueError("decision prediction hash does not match receipt")
                with np.load(paths["predictions"], allow_pickle=False) as data:
                    fields = {
                        k: data[k].copy()
                        for k in ("index", "family", "template", "kind", "hits", "real")
                    }
                    if "model" in data:
                        fields["model"] = data["model"].copy()
                sensitivity_model = None
                if "sensitivity" in paths:
                    with np.load(paths["sensitivity"], allow_pickle=False) as data:
                        sensitivity_model = data["model"].copy()
                    if "model" in fields and not np.array_equal(fields["model"], sensitivity_model):
                        raise ValueError("sensitivity and original forecasts differ")
            except (KeyError, FileNotFoundError) as exc:
                raise ValueError(f"missing decision record for {cell} seed {seed}") from exc
            if (
                meta["sample"] != "dev"
                or meta["cases"] != CASE_HASH
                or meta["windows"] != WINDOW_HASH
            ):
                raise ValueError(
                    "decision record is not from the specified development cases and windows"
                )
            if not meta["model"].startswith(prefix + "_") or not meta["model"].endswith(
                "_" + str(seed)
            ):
                raise ValueError("decision model identity does not match its cell and seed")
            if fields["hits"].shape != (255, 4, 2) or any(
                fields[k].shape != (255, 4, 2) for k in fields.keys() & {"real", "model"}
            ):
                raise ValueError("invalid decision risk shape")
            if any(not np.isfinite(fields[k]).all() for k in fields.keys() & {"real", "model"}):
                raise ValueError("nonfinite decision risks")
            crossed = fields["kind"] == 0
            hits, real = fields["hits"].astype(bool), fields["real"]
            if (
                crossed.sum() != 56
                or len(np.unique(fields["template"][crossed])) != 39
                or not np.all(hits[crossed].sum(axis=-1) == 1)
            ):
                raise ValueError("invalid crossed families")
            identity = {k: fields[k] for k in ("index", "family", "template", "kind", "hits")}
            if reference is None:
                reference = identity
            elif any(not np.array_equal(reference[k], v) for k, v in identity.items()):
                raise ValueError("decision case identities or targets do not align")
            recall = [float((real[hits] > 0.5).mean()), float((real[~hits] <= 0.5).mean())]
            if not np.allclose(recall, meta["recall"], atol=1e-12, rtol=0):
                raise ValueError("recorded recall does not match real-frame predictions")
            passed = meta["r2"] >= 0.5 and min(recall) >= 0.9
            if passed != meta["passes"]:
                raise ValueError("recorded eligibility does not match the original rule")
            if passed and "model" not in fields:
                raise ValueError("eligible decision record lacks forecast predictions")
            if sensitivity_model is None:
                sensitivity_model = fields.get("model")
            if sensitivity_model is not None and (
                sensitivity_model.shape != (255, 4, 2) or not np.isfinite(sensitivity_model).all()
            ):
                raise ValueError("invalid sensitivity forecast predictions")
            gap = margin(real[crossed], hits[crossed])
            rank_passed = meta["r2"] >= 0.5 and bool((gap > 1e-6).all())
            name = f"{prefix}{seed}"
            gates[name] = {
                "r2": meta["r2"],
                "recall": recall,
                "eligible": passed,
                "ranking_eligible": rank_passed,
                "sensitivity_predictions_available": sensitivity_model is not None,
                "minimum_real_margin": float(gap.min()),
                "exploratory_seed": seed == 4,
            }
            fields = {k: v[crossed] for k, v in fields.items()}
            if passed:
                eligible[name] = fields
            if rank_passed and sensitivity_model is not None:
                sensitivity[name] = {**fields, "model": sensitivity_model[crossed]}
    templates = reference["template"][reference["kind"] == 0]
    draws = np.random.default_rng(20261229).integers(0, 39, size=(10000, 39))
    diagnostics = {
        name: {
            metric: {
                "estimate": float(values.mean()),
                "ci95": template_interval(values, templates, draws),
                "status": OFFSET_STATUS if metric in OFFSET_METRICS else "",
            }
            for metric, values in family_diagnostics(fields["model"], fields["hits"]).items()
        }
        for name, fields in eligible.items()
    }
    return {
        "gates": gates,
        "original": _summarize(eligible, templates, draws),
        "ranking_sensitivity_post_hoc": _summarize(sensitivity, templates, draws),
        "diagnostics": diagnostics,
        "bootstrap": {"seed": 20261229, "draws": 10000, "templates": 39},
        "seed_4": "exploratory extension",
    }


def write_tables(name, analysis, output):
    from insight.analysis.tables import write as _write

    gates = []
    for model, gate in sorted(analysis["gates"].items()):
        gates.append(
            {
                "model_seed": model,
                "heart_count_r2": gate["r2"],
                "positive_recall": gate["recall"][0],
                "negative_recall": gate["recall"][1],
                "original_eligible": gate["eligible"],
                "ranking_eligible": gate["ranking_eligible"],
                "sensitivity_predictions_available": gate["sensitivity_predictions_available"],
                "minimum_real_margin": gate["minimum_real_margin"],
                "exploratory_seed": gate["exploratory_seed"],
            }
        )
    _write(output / "decision-eligibility.csv", list(gates[0]), gates)
    diagnostics = [
        {
            "model_seed": model,
            "metric": metric,
            "estimate": data["estimate"],
            "template_bootstrap_ci95_lower": data["ci95"][0],
            "template_bootstrap_ci95_upper": data["ci95"][1],
            "status": data["status"],
        }
        for model, metrics in sorted(analysis["diagnostics"].items())
        for metric, data in metrics.items()
    ]
    _write(
        output / "decision-diagnostics.csv",
        [
            "model_seed",
            "metric",
            "estimate",
            "template_bootstrap_ci95_lower",
            "template_bootstrap_ci95_upper",
            "status",
        ],
        diagnostics,
    )
    scores, pairs = [], []
    for rule in ("original", "ranking_sensitivity_post_hoc"):
        for model, data in sorted(analysis[rule]["rows"].items()):
            for metric in (
                "strict",
                "fair",
                "lower",
                "upper",
                "template_strict",
                "template_fair",
                "template_lower",
                "template_upper",
            ):
                scores.append(
                    {
                        "rule": rule,
                        "model_seed": model,
                        "metric": metric,
                        "estimate_fraction": data[metric],
                        "template_bootstrap_ci95_lower": data[metric + "_ci95"][0],
                        "template_bootstrap_ci95_upper": data[metric + "_ci95"][1],
                        **{f"count_{k}": v for k, v in data["counts"].items()},
                    }
                )
        for seed, metrics in sorted(analysis[rule]["paired"].items()):
            for metric, data in metrics.items():
                pairs.append(
                    {
                        "rule": rule,
                        "seed": seed,
                        "metric": metric,
                        "pldm_minus_motion": data["difference_pldm_minus_motion"],
                        "template_bootstrap_ci95_lower": data["ci95"][0],
                        "template_bootstrap_ci95_upper": data["ci95"][1],
                    }
                )
    columns = [
        "rule",
        "model_seed",
        "metric",
        "estimate_fraction",
        "template_bootstrap_ci95_lower",
        "template_bootstrap_ci95_upper",
        "count_strict",
        "count_correct",
        "count_unsafe",
        "count_ties",
        "count_position_pairs",
        "count_speed_pairs",
    ]
    _write(output / "decision-outcomes.csv", columns, scores)
    _write(
        output / "decision-paired-differences.csv",
        [
            "rule",
            "seed",
            "metric",
            "pldm_minus_motion",
            "template_bootstrap_ci95_lower",
            "template_bootstrap_ci95_upper",
        ],
        pairs,
    )
