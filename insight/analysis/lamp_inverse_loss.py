"""Tabulate inverse-dynamics error by training lamp and displayed lamp."""

import json


def analyze(*, records):
    rows = []
    for cell, seeds in records.items():
        for seed, checkpoints in seeds.items():
            loss = json.loads(checkpoints["final"]["artifacts"]["inverse_loss"].read_text())
            rows += [
                {
                    "cell": cell,
                    "seed": int(seed),
                    "training_lamp": loss["training_lamp"],
                    "displayed_lamp": lamp,
                    "inverse_mse": value["inverse"],
                    "constant_mse": value["constant"],
                    "inverse_over_constant": value["inverse"] / value["constant"],
                    "windows": value["windows"],
                }
                for lamp, value in loss["displays"].items()
            ]
    return {"losses": rows}


def write_tables(name, analysis, output):
    from insight.analysis.tables import write

    rows = analysis["losses"]
    write(output / f"{name.replace('_', '-')}.csv", list(rows[0]), rows)
