"""Tabulate lamp-off readouts and their seed-matched differences between cells."""

import json


def analyze(*, records, contrasts):
    """``contrasts`` maps a name to the signed cells it sums, such as ``{a: 1, b: -1}``."""
    scores = {}
    for cell, seeds in records.items():
        for seed, checkpoints in seeds.items():
            for readout in json.loads(checkpoints["final"]["artifacts"]["readouts"].read_text()):
                for target, score in readout["scores"].items():
                    key = (int(seed), readout["embedding"], target, readout["shuffled"])
                    scores.setdefault(key, {})[cell] = {
                        k: score[k] for k in ("linear_r2", "residual_r2")
                    }
    rows, differences = [], []
    for (seed, layer, target, shuffled), cells in sorted(scores.items()):
        where = {"seed": seed, "layer": layer, "target": target}
        rows += [
            {"cell": cell, **where, "shuffled_labels": shuffled, **score}
            for cell, score in cells.items()
        ]
        if not shuffled:
            differences += [
                {"contrast": name, **where}
                | {
                    k: sum(sign * cells[cell][k] for cell, sign in terms.items())
                    for k in ("linear_r2", "residual_r2")
                }
                for name, terms in contrasts.items()
            ]
    return {"scores": rows, "differences": differences}


def write_tables(name, analysis, output):
    from insight.analysis.tables import write

    for table in ("scores", "differences"):
        rows = analysis[table]
        write(output / f"{name.replace('_', '-')}-{table}.csv", list(rows[0]), rows)
