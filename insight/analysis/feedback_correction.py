"""Analyze one image correction against latent and continuous image feedback."""

import argparse
import json
from pathlib import Path

import numpy as np

from insight.analysis.action_timing import read_records, summarize
from insight.analysis.tables import write
from insight.metrics.action_timing import CASE_FIELDS, CASE_SHA256, load_packet
from insight.metrics.feedback_correction import ARMS, STATES


def analyze(cases, records, gates, identities):
    """Score each fit separately. Intervals resample the 30 templates."""
    draws = np.random.default_rng(0).integers(30, size=(10000, 30))
    rows, comparisons, states = [], [], []
    for fit, arrays in sorted(records.items()):
        scored = {arm: summarize(cases, arrays[arm], draws) for arm in ARMS}
        rows += [{"fit": fit, "arm": arm, **score} for arm, (score, _) in scored.items()]
        for first, second in (("single", "latent"), ("image", "single"), ("image", "latent")):
            (a, aboot), (b, bboot) = scored[first], scored[second]
            row = {"fit": fit, "first": first, "second": second}
            for key, scale in (("strict", 120), ("rmse", 1)):
                row[f"{key}_difference"] = (a[key] - b[key]) / scale
                row[f"{key}_ci"] = np.quantile(aboot[key] - bboot[key], [0.025, 0.975]).tolist()
            comparisons.append(row)
        # The state after prediction s - 1 enters the decisive press at s.
        before = cases["step"][:, 0].astype(int) - 2
        for name in STATES:
            for measure in ("height_error", "distance"):
                values = arrays[f"{measure}_{name}"]
                states.append(
                    {
                        "fit": fit,
                        "state": name,
                        "measure": measure,
                        "before_press": float(values[np.arange(len(before)), ..., before].mean()),
                        **{
                            f"step_{t + 1}": float(np.nanmean(values[..., t]))
                            for t in range(values.shape[-1])
                        },
                    }
                )
    return {
        "case_sha256": CASE_SHA256,
        "records": identities,
        "gates": gates,
        "rows": rows,
        "comparisons": comparisons,
        "states": states,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("records", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cases = load_packet(args.cases, CASE_FIELDS)
    result = analyze(cases, *read_records(args.records, cases))
    args.output.mkdir(parents=True)
    (args.output / "analysis.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for key in ("rows", "comparisons", "states"):
        if result[key]:
            write(args.output / f"{key}.csv", list(result[key][0]), result[key])


if __name__ == "__main__":
    main()
