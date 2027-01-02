"""Episode-paired screen for delayed ground prediction."""

import numpy as np


def screen(prediction, swapped, truth, original, donor, mse=None, *, draws=10000, seed=25):
    arrays = [
        np.asarray(x, dtype=np.float64) for x in (prediction, swapped, truth, original, donor)
    ]
    if any(x.shape != arrays[0].shape or not np.isfinite(x).all() for x in arrays) or arrays[
        0
    ].shape[1:] != (8, 3):
        raise ValueError("expected finite episode-by-panel RGB arrays")
    prediction, swapped, truth, original, donor = arrays
    if not np.array_equal(truth, original):
        raise ValueError("next delayed colours do not match current left colours")
    axes = (1, 2)
    improvement = np.mean((0.5 - truth) ** 2, axis=axes) - (
        np.mean((prediction - truth) ** 2, axis=axes) if mse is None else np.asarray(mse)
    )
    response = np.mean((swapped - prediction) * (donor - original), axis=axes)
    values = np.stack((improvement, response), axis=1)
    rng = np.random.default_rng(seed)
    boot = np.concatenate(
        [
            values[rng.integers(len(values), size=(min(100, draws - i), len(values)))].mean(axis=1)
            for i in range(0, draws, 100)
        ]
    )
    point = values.mean(axis=0)
    interval = np.quantile(boot, [0.025, 0.975], axis=0)
    return {
        name: {"mean": float(point[i]), "interval_95": interval[:, i].tolist()}
        for i, name in enumerate(("midpoint_improvement", "donor_response"))
    } | {
        "passes": bool((interval[0] > 0).all()),
        "episodes": len(values),
        "bootstrap_draws": draws,
        "bootstrap_seed": seed,
    }


def analyze(*, records):
    scores = {}
    identity = None
    for cell, seeds in records.items():
        record = seeds[1]["final"]["artifacts"]["predictions"]
        with np.load(record, allow_pickle=False) as data:
            current = tuple(
                data[key] for key in ("episode", "step", "donors", "truth", "original", "donor")
            )
            if identity is None:
                identity = current
            elif any(not np.array_equal(a, b) for a, b in zip(identity, current, strict=True)):
                raise ValueError("unmatched screen episodes or donors")
            scores[cell] = screen(
                *(
                    data[key]
                    for key in ("prediction", "swapped", "truth", "original", "donor", "mse")
                )
            )
    return {"scores": scores}


def write_tables(name, analysis, output):
    from insight.analysis.tables import write

    rows = []
    for cell, score in sorted(analysis["scores"].items()):
        for metric in ("midpoint_improvement", "donor_response"):
            value = score[metric]
            rows.append(
                {
                    "cell": cell,
                    "metric": metric,
                    "mean": value["mean"],
                    "lower_95": value["interval_95"][0],
                    "upper_95": value["interval_95"][1],
                    "passes": score["passes"],
                }
            )
    write(output / "screen.csv", list(rows[0]), rows)
