"""Analyze within-checkpoint development feedback contrasts."""

import json
from pathlib import Path

import numpy as np

from insight.analysis.decision import _points
from insight.metrics.decision import CASE_HASH, WINDOW_HASH
from insight.provenance import digest


def analyze(*, records):
    return analyze_records(records, (1, 2, 3))


def analyze_records(records, seeds):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from insight.metrics.reversals import head_identity

    rows = {}
    reference = None
    for seed in seeds:
        record = records["dino_pixel_latent"][seed]["final"]
        paths = record["artifacts"]
        receipt = json.loads(Path(paths["receipt"]).read_text())
        if (
            receipt["cases"] != CASE_HASH
            or receipt["windows"] != WINDOW_HASH
            or receipt["raw"] != digest(paths["predictions"])
            or receipt["weights"] != record["weights_sha256"]
        ):
            raise ValueError("feedback record identity mismatch")
        with np.load(paths["classifier"], allow_pickle=False) as raw:
            scaler = StandardScaler()
            scaler.mean_, scaler.scale_ = raw["mean"], raw["scale"]
            classifier = LogisticRegression()
            classifier.coef_, classifier.intercept_, classifier.classes_ = (
                raw["coef"],
                raw["intercept"],
                raw["classes"],
            )
            head = make_pipeline(scaler, classifier)
            if (
                head_identity(head) != str(raw["identity"])
                or head_identity(head) != receipt["classifier"]
            ):
                raise ValueError("classifier identity mismatch")
        eligible = receipt["r2"] >= 0.5 and min(receipt["recall"]) >= 0.9
        if eligible != receipt["passes"]:
            raise ValueError("feedback gate mismatch")
        with np.load(paths["predictions"], allow_pickle=False) as raw:
            data = dict(raw)
        gate_real, gate_hits = data["gate_real"], data["gate_hits"].astype(bool)
        if (
            gate_real.shape != (255, 4, 2)
            or gate_hits.shape != gate_real.shape
            or not np.isfinite(gate_real).all()
        ):
            raise ValueError("invalid gate predictions")
        recall = [
            float((gate_real[gate_hits] > 0.5).mean()),
            float((gate_real[~gate_hits] <= 0.5).mean()),
        ]
        if not np.allclose(recall, receipt["recall"], atol=1e-12, rtol=0):
            raise ValueError("feedback recall mismatch")
        identity = {key: data[key] for key in ("index", "family", "template", "hits")}
        if reference is None:
            reference = identity
        elif any(not np.array_equal(reference[key], value) for key, value in identity.items()):
            raise ValueError("feedback cases do not align")
        if (
            data["hits"].shape != (56, 4, 2)
            or len(np.unique(data["template"])) != 39
            or not np.all(data["hits"].sum(axis=-1) == 1)
        ):
            raise ValueError("invalid crossed feedback cases")
        row = {
            "eligible": eligible,
            "r2": receipt["r2"],
            "recall": receipt["recall"],
            "weights": receipt["weights"],
            "decoder": receipt["decoder"],
            "classifier": receipt["classifier"],
        }
        if eligible:
            unique, inverse, sizes = np.unique(
                data["template"], return_inverse=True, return_counts=True
            )
            draws = np.random.default_rng(20261229).integers(
                0, len(unique), size=(10000, len(unique))
            )
            points = {}
            for route in ("latent", "image"):
                if data[route].shape != (56, 4, 2) or not np.isfinite(data[route]).all():
                    raise ValueError("invalid feedback forecast")
                points[route] = _points(data["hits"], data[route])
            row["routes"] = {
                route: {
                    "counts": point["counts"],
                    "strict": float(point["strict"].mean()),
                    "fair": float(point["fair"].mean()),
                }
                for route, point in points.items()
            }
            row["paired"] = {}
            for metric in ("strict", "fair"):
                delta = points["image"][metric] - points["latent"][metric]
                sums = np.bincount(inverse, weights=delta, minlength=len(unique))
                bootstrap = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
                template = sums / sizes
                row["paired"][metric] = {
                    "difference": float(delta.mean()),
                    "ci95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
                    "template_difference": float(template.mean()),
                    "template_ci95": np.quantile(
                        template[draws].mean(axis=1), [0.025, 0.975]
                    ).tolist(),
                }
        rows[str(seed)] = row
    return {"seeds": rows, "bootstrap": {"seed": 20261229, "draws": 10000, "templates": 39}}


def write_tables(name, analysis, output):
    from insight.analysis.tables import write

    rows = []
    for seed, result in analysis["seeds"].items():
        for metric in ("strict", "fair"):
            paired = result.get("paired", {}).get(metric)
            rows.append(
                {
                    "seed": seed,
                    "eligible": result["eligible"],
                    "metric": metric,
                    "image_minus_latent": paired["difference"] if paired else None,
                    "ci_low": paired["ci95"][0] if paired else None,
                    "ci_high": paired["ci95"][1] if paired else None,
                    "template_image_minus_latent": paired["template_difference"]
                    if paired
                    else None,
                    "template_ci_low": paired["template_ci95"][0] if paired else None,
                    "template_ci_high": paired["template_ci95"][1] if paired else None,
                    "weights_sha256": result["weights"],
                    "decoder_sha256": result["decoder"],
                    "classifier_sha256": result["classifier"],
                }
            )
    write(output / "feedback-switching.csv", list(rows[0]), rows)
