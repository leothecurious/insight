"""Collect paired representation readouts and held-frame diversity."""

import json


def analyze(*, records):
    cells, reference = {}, None
    for cell, seeds in records.items():
        cells[cell] = {}
        for seed, checkpoints in seeds.items():
            data = json.loads(checkpoints["final"]["artifacts"]["panel"].read_text())
            identity = (data["cases_sha256"], data["pixels_sha256"])
            if reference is None:
                reference = identity
            elif identity != reference:
                raise ValueError("panel cases or rendered frames differ between fits")
            cells[cell][str(seed)] = data["layers"]
    return {
        "cells": cells,
        "cases_sha256": reference[0],
        "pixels_sha256": reference[1],
        "limitations": ["Matched initialization and shuffled-label controls are not included."],
    }


def write_tables(name, analysis, output):
    from insight.analysis.tables import write

    rows = []
    for cell, seeds in sorted(analysis["cells"].items()):
        for seed, layers in sorted(seeds.items()):
            for layer, result in sorted(layers.items()):
                for target, score in result["scores"].items():
                    spread = result["spread"]
                    rows.append(
                        {
                            "cell": cell,
                            "seed": seed,
                            "layer": layer,
                            "target": target,
                            "linear_r2": score["linear_r2"],
                            "residual_r2": score["residual_r2"],
                            "selected_pass": score["selected_pass"][0],
                            "erank": spread["erank"],
                            "mean_sd": spread["per_dim_std_mean"],
                            "top2_var": spread["top2_var"],
                        }
                    )
    write(output / "representation-panel.csv", list(rows[0]), rows)
