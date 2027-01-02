"""Tabulate state readouts of nuisance-trained models on each display."""

import json


def analyze(*, records, artifact="tint"):
    rows, pixels = [], {}
    for cell, seeds in sorted(records.items()):
        for seed, checkpoints in sorted(seeds.items()):
            for checkpoint, record in sorted(checkpoints.items()):
                data = json.loads(record["artifacts"][artifact].read_text())
                for display, view in data["displays"].items():
                    # Fits that see the same display must be read on the same frames.
                    shown = (display, data.get("flicker") and display == "native")
                    if pixels.setdefault(shown, view["pixels_sha256"]) != view["pixels_sha256"]:
                        raise ValueError(f"{display} frames differ between fits")
                    rows += [
                        {
                            "cell": cell,
                            "seed": int(seed),
                            "checkpoint": checkpoint,
                            "display": display,
                            "layer": readout["embedding"],
                            "target": target,
                            "shuffled_labels": readout["shuffled"],
                            "metric": "cosine" if "linear_cosine" in score else "r2",
                            "linear": score.get("linear_cosine", score.get("linear_r2")),
                            "residual": score.get("residual_cosine", score.get("residual_r2")),
                        }
                        for readout in view["readouts"]
                        for target, score in readout["scores"].items()
                    ]
    return {"scores": rows}


def write_tables(name, analysis, output):
    from insight.analysis.tables import write

    rows = analysis["scores"]
    write(output / f"{name.replace('_', '-')}-scores.csv", list(rows[0]), rows)
