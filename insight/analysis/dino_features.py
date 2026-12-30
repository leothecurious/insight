"""Score aligned five-feature Dino panel predictions."""

import csv
from pathlib import Path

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


def render(*, analysis, output_dir):
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "features.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["cell", "seed", "layer", "probe", *FEATURES])
        for cell, result in analysis["cells"].items():
            for layer in LAYERS:
                for probe in PROBES:
                    scores = result["scores"][layer][probe]
                    writer.writerow(
                        [cell, result["seed"], layer, probe, *(scores[name] for name in FEATURES)]
                    )
    cells = list(analysis["cells"])
    fig, axes = plt.subplots(1, 2, figsize=(12, max(4, len(cells) * 0.45)), layout="constrained")
    limits = [
        analysis["cells"][cell]["scores"][layer]["linear"][name]
        for cell in cells
        for layer in LAYERS
        for name in FEATURES
    ]
    for ax, layer in zip(axes, LAYERS, strict=True):
        values = [
            [analysis["cells"][cell]["scores"][layer]["linear"][name] for name in FEATURES]
            for cell in cells
        ]
        image = ax.imshow(values, aspect="auto", vmin=min(limits), vmax=max(limits), cmap="viridis")
        ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=45, ha="right")
        ax.set_yticks(range(len(cells)), cells)
        ax.set_title(layer)
    fig.colorbar(image, ax=axes, label="Linear readout")
    fig.savefig(output_dir / "features.png", dpi=150)
    plt.close(fig)
    return {"table": "features.csv", "figure": "features.png"}
