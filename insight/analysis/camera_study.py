"""Analyze paired camera screen readouts."""

import json
from pathlib import Path

CELLS = {arm: f"motion_dino_camera_{arm}" for arm in ("still", "sway", "stabilized")}
STEPS = ("step_5000", "step_19530")
DISPLAYS = ("native", "common_still", "common_sway")


def analyze(*, records):
    if set(records) != set(CELLS.values()):
        raise ValueError("expected all camera cells")
    scores = {}
    for arm, cell in CELLS.items():
        if set(records[cell]) != {1} or set(records[cell][1]) != set(STEPS):
            raise ValueError(f"missing seed or snapshot: {arm}")
        scores[arm] = {}
        for step in STEPS:
            score = json.loads(Path(records[cell][1][step]["artifacts"]["score"]).read_text())
            if score["arm"] != arm or set(score["displays"]) != set(DISPLAYS):
                raise ValueError("camera arm or displays mismatch")
            scores[arm][step] = score
    reference = scores["still"][STEPS[0]]
    for arm in CELLS:
        for step in STEPS:
            score = scores[arm][step]
            for split in ("probe", "validation"):
                if score[split] != reference[split]:
                    raise ValueError(f"unaligned {split}")
            for display in ("common_still", "common_sway"):
                for key in ("fit_pixels_sha256", "val_pixels_sha256"):
                    if score["displays"][display][key] != reference["displays"][display][key]:
                        raise ValueError(f"unaligned {display}")
    contrasts = []
    for step in STEPS:
        for display in DISPLAYS:
            for layer in ("projector", "backbone_cls"):
                for target in ("cactus_x", "dino_y"):
                    values = {
                        arm: scores[arm][step]["displays"][display]["r2"][layer][target]
                        for arm in CELLS
                    }
                    drop = values["still"] - values["sway"]
                    recovery = values["stabilized"] - values["sway"]
                    status = None
                    if layer == "projector" and target == "cactus_x":
                        status = (
                            "insufficient_headroom"
                            if values["still"] < 0.7
                            else "numeric_rule_met"
                            if drop >= 0.2 and recovery >= drop / 2
                            else "numeric_rule_not_met"
                        )
                    contrasts.append(
                        {
                            "checkpoint": step,
                            "display": display,
                            "layer": layer,
                            "target": target,
                            **values,
                            "drop": drop,
                            "recovery": recovery,
                            "status": status,
                        }
                    )
    return {
        "scores": {arm: {step: scores[arm][step]["displays"] for step in STEPS} for arm in CELLS},
        "contrasts": contrasts,
        "exclusions": [],
    }


def write_tables(name, analysis, output):
    from insight.analysis.tables import write

    rows = []
    for arm, steps in analysis["scores"].items():
        for step, displays in steps.items():
            for display, data in displays.items():
                for layer, metrics in data["r2"].items():
                    for target, score in metrics.items():
                        rows.append(
                            {
                                "arm": arm,
                                "seed": 1,
                                "checkpoint": step,
                                "display": display,
                                "layer": layer,
                                "target": target,
                                "r2": score,
                            }
                        )
    write(output / "camera-readouts.csv", list(rows[0]), rows)
    write(output / "camera-contrasts.csv", list(analysis["contrasts"][0]), analysis["contrasts"])
