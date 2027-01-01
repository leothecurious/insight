"""Summarize the registered development graded-effect comparison."""

import numpy as np

CAPS = (0.8, 0.86, 0.95, 0.995)


def analyze(*, records):
    from insight.metrics.action_magnitude import _gate

    rows = []
    reference = None
    for cell, seeds in records.items():
        for seed, checkpoints in seeds.items():
            path = checkpoints["final"]["artifacts"]["graded"]
            with np.load(path, allow_pickle=False) as data:
                fields = {key: data[key].copy() for key in data.files}
            episodes, intact, truth, real = (
                fields[k] for k in ("episodes", "intact", "truth", "real")
            )
            if truth.shape != (110, 4, 2, 4) or real.shape != truth.shape or intact.shape != (110,):
                raise ValueError("invalid graded record dimensions")
            if not np.isfinite(real).all() or not np.isfinite(truth).all():
                raise ValueError("nonfinite graded record")
            identity = (episodes, intact, truth)
            if reference is None:
                reference = identity
            elif any(not np.array_equal(a, b) for a, b in zip(reference, identity, strict=True)):
                raise ValueError("graded histories or simulator outcomes do not match")
            registered = _gate(real, truth, np.ones(110, dtype=bool))
            if registered != ("forecast" in fields):
                raise ValueError("forecast availability does not match the registered real gate")
            if registered and (
                fields["forecast"].shape != truth.shape or not np.isfinite(fields["forecast"]).all()
            ):
                raise ValueError("invalid graded forecast")
            for cohort, mask in (("registered", np.ones(110, dtype=bool)), ("intact", intact)):
                eligible = _gate(real, truth, mask)
                for pair in range(3):
                    for step in range(4):
                        row = {
                            "cell": cell,
                            "seed": seed,
                            "cohort": cohort,
                            "histories": int(mask.sum()),
                            "eligible": bool(eligible),
                            "lower_cap": CAPS[pair],
                            "upper_cap": CAPS[pair + 1],
                            "step": step + 1,
                        }
                        values = {"truth": truth, "real": real}
                        if eligible and registered:
                            values["forecast"] = fields["forecast"]
                        target = None
                        for source, array in values.items():
                            shifts = array[mask, pair + 1, :, step] - array[mask, pair, :, step]
                            contrast = shifts[:, 0] - shifts[:, 1]
                            row[source] = float(contrast.mean())
                            row[source + "_press_shift"] = float(shifts[:, 0].mean())
                            row[source + "_wait_shift"] = float(shifts[:, 1].mean())
                            if target is None:
                                target = contrast
                            else:
                                row[source + "_rmse"] = float(
                                    np.sqrt(np.mean((contrast - target) ** 2))
                                )
                            if source == "forecast":
                                delta = (
                                    array[mask, pair : pair + 2, :, step]
                                    - truth[mask, pair : pair + 2, :, step]
                                )
                                for branch, label in ((0, "press"), (1, "wait")):
                                    row[label + "_rmse"] = float(
                                        np.sqrt(np.mean(delta[..., branch] ** 2))
                                    )
                        rows.append(row)
    return {"rows": rows}


def write_tables(name, analysis, output):
    from insight.analysis.tables import write

    columns = ["cell", "seed", "cohort", "histories", "eligible", "lower_cap", "upper_cap", "step"]
    for source in ("truth", "real", "forecast"):
        columns.extend([source, source + "_press_shift", source + "_wait_shift"])
        if source != "truth":
            columns.append(source + "_rmse")
    columns.extend(["press_rmse", "wait_rmse"])
    write(output / "action-magnitude.csv", columns, analysis["rows"])
