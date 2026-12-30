"""Compare aligned development readouts from the moving-tag pilot."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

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


def render(*, analysis, output_dir):
    """Plot initial and final native and common-moving readouts."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for arm in ARMS:
        displays = analysis["scores"][arm]
        display = "native" if arm == "absent" else "common_moving"
        for ax, label in zip(axes, ("dino_y", "cactus_x"), strict=True):
            ax.plot(
                CHECKPOINTS,
                [displays[step][display]["r2"]["projector"][label] for step in CHECKPOINTS],
                marker="o",
                label=arm,
            )
            ax.set_title(label.replace("_", " "))
            ax.set_ylabel("Projector linear R²")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=4)
    path = output_dir / "tag_motion.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return {"figure": path.name}
