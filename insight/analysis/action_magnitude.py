"""Summarize the registered development graded-effect comparison."""

import numpy as np


def _contrast(values):
    effect = values[..., 0, :] - values[..., 1, :]
    return effect[:, 2, 3] - effect[:, 1, 3]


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
            elif any(not np.array_equal(a, b) for a, b in zip(reference, identity, strict=False)):
                raise ValueError("graded histories or simulator outcomes do not match")
            registered = _gate(real, truth, np.ones(110, dtype=bool))
            if registered != ("forecast" in fields):
                raise ValueError("forecast availability does not match the registered real gate")
            if registered and (
                fields["forecast"].shape != truth.shape or not np.isfinite(fields["forecast"]).all()
            ):
                raise ValueError("invalid graded forecast")
            for cohort, mask in (("registered", np.ones(110, dtype=bool)), ("intact", intact)):
                expected, observed = _contrast(truth)[mask], _contrast(real)[mask]
                eligible = _gate(real, truth, mask)
                row = {
                    "cell": cell,
                    "seed": seed,
                    "cohort": cohort,
                    "histories": int(mask.sum()),
                    "eligible": bool(eligible),
                    "truth": float(expected.mean()),
                    "real": float(observed.mean()),
                    "real_rmse": float(np.sqrt(np.mean((observed - expected) ** 2))),
                }
                if eligible and registered:
                    forecast = fields["forecast"]
                    predicted = _contrast(forecast)[mask]
                    row.update(
                        forecast=float(predicted.mean()),
                        forecast_rmse=float(np.sqrt(np.mean((predicted - expected) ** 2))),
                    )
                    for branch, label in ((0, "press"), (1, "wait")):
                        delta = forecast[mask, 1:3, branch, 3] - truth[mask, 1:3, branch, 3]
                        row[label + "_rmse"] = float(np.sqrt(np.mean(delta**2)))
                        row[label + "_shift"] = float(
                            (forecast[mask, 2, branch, 3] - forecast[mask, 1, branch, 3]).mean()
                        )
                rows.append(row)
    return {"rows": rows}


def write_tables(name, analysis, output):
    from insight.analysis.tables import write

    columns = [
        "cell",
        "seed",
        "cohort",
        "histories",
        "eligible",
        "truth",
        "real",
        "real_rmse",
        "forecast",
        "forecast_rmse",
        "press_rmse",
        "press_shift",
        "wait_rmse",
        "wait_shift",
    ]
    write(output / "action-magnitude.csv", columns, analysis["rows"])
