"""Compare aligned development readouts from the moving-tag pilot."""

import json
from pathlib import Path

CELLS = {
    "absent": "motion_dino_tagpilot_absent",
    "static": "motion_dino_tagpilot_static",
    "dynamic": "motion_dino_tagpilot_dynamic",
    "dynamic-ablated": "motion_dino_tagpilot_dynamic_ablated",
}
ARMS = tuple(CELLS)
CHECKPOINTS = ("initial", "final")


def analyze(*, records):
    if set(records) != set(CELLS.values()):
        raise ValueError("expected all four tag arms")
    scores = {}
    for arm in ARMS:
        cell = CELLS[arm]
        if set(records[cell]) != {1} or set(records[cell][1]) != set(CHECKPOINTS):
            raise ValueError(f"missing seed or checkpoint for {arm}")
        scores[arm] = {}
        for checkpoint in CHECKPOINTS:
            path = Path(records[cell][1][checkpoint]["artifacts"]["score"])
            score = json.loads(path.read_text())
            if score["arm"] != arm:
                raise ValueError("score arm does not match record")
            scores[arm][checkpoint] = score

    reference = scores["absent"]["initial"]
    for arm in ARMS:
        for checkpoint in CHECKPOINTS:
            score = scores[arm][checkpoint]
            for split in ("probe", "validation"):
                for key in (
                    "file_sha256",
                    "windows",
                    "frames",
                    "selection_seed",
                    "color_seed",
                    "rows_ids_labels_sha256",
                ):
                    if score[split][key] != reference[split][key]:
                        raise ValueError(f"misaligned {split}: {key}")
            if (
                score["displays"]["native"]["swap_donors_sha256"]
                != reference["displays"]["native"]["swap_donors_sha256"]
            ):
                raise ValueError("misaligned swap donors")
            if arm != "absent":
                expected = scores["dynamic"]["initial"]["displays"]["common_moving"]
                actual = score["displays"]["common_moving"]
                if any(
                    actual[key] != expected[key] for key in ("swap_donors_sha256", "pixels_sha256")
                ):
                    raise ValueError("misaligned common-moving display")
    return {
        "scores": {
            arm: {step: scores[arm][step]["displays"] for step in CHECKPOINTS} for arm in ARMS
        },
        "exclusions": [],
    }


def write_tables(name, analysis, output):
    from insight.analysis.tables import write as _write

    rows = []
    swaps = []
    for arm, steps in sorted(analysis["scores"].items()):
        for checkpoint, displays in sorted(steps.items()):
            for display, data in sorted(displays.items()):
                for layer, metrics in sorted(data["r2"].items()):
                    for metric, value in sorted(metrics.items()):
                        rows.append(
                            {
                                "arm": arm,
                                "seed": 1,
                                "checkpoint": checkpoint,
                                "display": display,
                                "layer": layer,
                                "metric": metric,
                                "r2": value,
                            }
                        )
                for layer, metrics in sorted(data["swaps"].items()):
                    swaps.append(
                        {
                            "arm": arm,
                            "seed": 1,
                            "checkpoint": checkpoint,
                            "display": display,
                            "layer": layer,
                            **metrics,
                        }
                    )
    _write(output / "tag-pilot-readouts.csv", list(rows[0]), rows)
    _write(output / "tag-pilot-swap-sensitivity.csv", list(swaps[0]), swaps)
