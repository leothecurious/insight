"""Analyze the registered shared-image-feedback H/P decision comparison."""

import numpy as np
from scipy.stats import t

from insight.analysis.feedback_switching import read_record

CELLS = {
    ("0", "H"): "dino_pixel_latent_sigreg0",
    ("0", "P"): "dino_pixel_only_sigreg0",
    ("0.09", "H"): "dino_pixel_latent",
    ("0.09", "P"): "dino_pixel_only",
}


def _interval(values):
    if not values:
        return {"mean": None, "ci95": None}
    mean = float(np.mean(values))
    if len(values) < 2:
        return {"mean": mean, "ci95": None}
    half = float(t.ppf(0.975, len(values) - 1) * np.std(values, ddof=1) / np.sqrt(len(values)))
    return {"mean": mean, "ci95": [mean - half, mean + half]}


def analyze(*, records):
    seeds = sorted(records[CELLS["0", "H"]])
    rows, reference = {}, None
    for (sigreg, model), cell in CELLS.items():
        if sorted(records[cell]) != seeds:
            raise ValueError("H/P records do not have matching seeds")
        for seed in seeds:
            record = records[cell][seed]["final"]
            result, _, identity, points = read_record(record, ("image",))
            if reference is None:
                reference = identity
            elif any(not np.array_equal(reference[k], v) for k, v in identity.items()):
                raise ValueError("H/P decision cases do not align")
            rows.setdefault(str(seed), {}).setdefault(sigreg, {})[model] = {
                "eligible": result["eligible"],
                "r2": result["r2"],
                "recall": result["recall"],
                "strict_count": points["image"]["counts"]["strict"] if result["eligible"] else None,
                "weights": result["weights"],
                "decoder": result["decoder"],
                "classifier": result["classifier"],
            }
    contrasts = {}
    for seed, weights in rows.items():
        diffs = {}
        for sigreg, pair in weights.items():
            h, p = pair["H"]["strict_count"], pair["P"]["strict_count"]
            diffs[sigreg] = h - p if h is not None and p is not None else None
        interaction = (
            diffs["0"] - diffs["0.09"] if all(v is not None for v in diffs.values()) else None
        )
        contrasts[seed] = {"differences": diffs, "interaction": interaction}
    blocks = {}
    for name, selected in (
        ("original", [s for s in seeds if s <= 3]),
        ("new", [s for s in seeds if s > 3]),
        ("all", seeds),
    ):
        complete = [s for s in selected if contrasts[str(s)]["interaction"] is not None]
        blocks[name] = {
            "seeds": complete,
            "interaction": _interval([contrasts[str(s)]["interaction"] for s in complete]),
            "differences": {
                g: _interval([contrasts[str(s)]["differences"][g] for s in complete])
                for g in ("0", "0.09")
            },
        }

    return {
        "rows": rows,
        "contrasts": contrasts,
        "blocks": blocks,
        "pairing": "Cross-setting pairing is not established by the result records.",
        "measurement": "Fresh CPU measurement; equivalence to the frozen CUDA scorer is not established.",
        "verified_match_sensitivity": "unavailable: cross-setting matches are not established",
    }


def write_tables(name, analysis, output):
    from insight.analysis.tables import write

    rows = []
    for seed, weights in analysis["rows"].items():
        for sigreg, models in weights.items():
            for model, result in models.items():
                rows.append(
                    {
                        "seed": seed,
                        "sigreg": sigreg,
                        "model": model,
                        **result,
                        "h_minus_p": analysis["contrasts"][seed]["differences"][sigreg],
                        "interaction": analysis["contrasts"][seed]["interaction"],
                    }
                )
    write(output / "latent-contribution.csv", list(rows[0]), rows)
    summaries = []
    for block, value in analysis["blocks"].items():
        for metric, interval in (
            ("interaction", value["interaction"]),
            *value["differences"].items(),
        ):
            ci = interval["ci95"]
            summaries.append(
                {
                    "block": block,
                    "measurement": "fresh CPU; frozen scorer parity not established",
                    "seeds": ",".join(map(str, value["seeds"])),
                    "pairing": "cross-setting pairing unverified",
                    "metric": metric,
                    "mean": interval["mean"],
                    "ci_low": ci[0] if ci else None,
                    "ci_high": ci[1] if ci else None,
                }
            )
    write(output / "latent-contribution-summary.csv", list(summaries[0]), summaries)
