"""Score aligned five-feature Dino panel predictions."""

import numpy as np
from sklearn.metrics import r2_score

LAYERS = ("backbone_cls", "projector")
PROBES = ("linear", "residual_mlp")
FEATURES = ("dino_y", "cactus_x", "ceiling", "cloud_height", "cloud_position_mean")


def score(labels, predictions):
    labels = np.asarray(labels).reshape(-1, 10)
    predictions = np.asarray(predictions).reshape(-1, 10)
    if (
        labels.shape != predictions.shape
        or not np.isfinite(labels).all()
        or not np.isfinite(predictions).all()
    ):
        raise ValueError("invalid panel predictions")
    result = {
        name: float(r2_score(labels[:, i], predictions[:, i]))
        for i, name in enumerate(FEATURES[:4])
    }
    similarities = []
    for i in (4, 6, 8):
        phase = predictions[:, i : i + 2]
        phase = phase / np.maximum(np.linalg.norm(phase, axis=1, keepdims=True), 1e-12)
        similarities.append(float(np.mean(np.sum(phase * labels[:, i : i + 2], axis=1))))
    result["cloud_position_mean"] = float(np.mean(similarities))
    return result


def analyze(*, records, random_cell, random_seed=1008):
    results, reference = {}, None
    for cell, seeds in records.items():
        if len(seeds) != 1:
            raise ValueError(f"expected one seed for {cell}")
        seed, checkpoints = next(iter(seeds.items()))
        if set(checkpoints) != {"final"}:
            raise ValueError(f"expected final checkpoint for {cell}")
        record = checkpoints["final"]
        artifacts = record["artifacts"]
        selected = [(cell, seed, artifacts["predictions"])]
        if cell == random_cell:
            if seed != 1 or record.get("random_seed") != random_seed:
                raise ValueError("random reference provenance differs")
            selected.append((cell + "_random", random_seed, artifacts["random_predictions"]))
        for name, result_seed, path in selected:
            with np.load(path, allow_pickle=False) as values:
                cases = tuple(values[key] for key in ("episode", "step", "labels"))
                if reference is None:
                    reference = cases
                elif any(not np.array_equal(a, b) for a, b in zip(reference, cases, strict=True)):
                    raise ValueError(f"unmatched panel cases: {name}")
                if (
                    cases[0].shape != (1000, 4)
                    or cases[1].shape != (1000, 4)
                    or cases[2].shape != (1000, 4, 10)
                ):
                    raise ValueError(f"invalid panel case dimensions: {name}")
                results[name] = {
                    "seed": result_seed,
                    "scores": {
                        layer: {
                            probe: score(cases[2], values[f"{layer}_{probe}"]) for probe in PROBES
                        }
                        for layer in LAYERS
                    },
                }
    if random_cell not in records:
        raise ValueError("random reference cell is missing")
    return {"cells": results, "exclusions": []}


def write_tables(name, analysis, output):
    from insight.analysis.tables import write as _write

    rows = []
    for cell, record in sorted(analysis["cells"].items()):
        for layer, probes in sorted(record["scores"].items()):
            for probe, metrics in sorted(probes.items()):
                rows.append(
                    {
                        "cell": cell,
                        "seed": record["seed"],
                        "layer": layer,
                        "probe": probe,
                        "dino_y_r2": metrics["dino_y"],
                        "cactus_x_r2": metrics["cactus_x"],
                        "ceiling_r2": metrics["ceiling"],
                        "cloud_height_r2": metrics["cloud_height"],
                        "cloud_position_mean_cosine": metrics["cloud_position_mean"],
                    }
                )
    _write(output / "feature-readouts.csv", list(rows[0]), rows)
