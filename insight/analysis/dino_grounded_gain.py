"""Paired lamp-off height readout for grounded and original IDM."""

import numpy as np

from insight.analysis.paired import r2 as paired_r2


def analyze(*, records, roles, seeds, draws=10000, bootstrap_seed=0):
    arms = [
        roles[name]
        for name in ("original_replay", "original_coupled", "grounded_replay", "grounded_coupled")
    ]
    if len(set(arms)) != 4:
        raise ValueError("contrast roles must identify four distinct cells")
    point_scores, boot_scores = paired_r2(records, arms, seeds, draws, bootstrap_seed)

    def values(scores):
        replay = scores[..., 2] - scores[..., 0]
        command = scores[..., 3] - scores[..., 1]
        return np.concatenate(
            (scores, np.stack((replay, command, command - replay), axis=-1)), axis=-1
        )

    per_seed = values(point_scores)
    point = np.concatenate((per_seed, per_seed.mean(axis=0, keepdims=True)), axis=0)
    per_draw = values(boot_scores)
    boot = np.concatenate((per_draw, per_draw.mean(axis=1, keepdims=True)), axis=1)
    lower, upper = np.quantile(boot, [0.025, 0.975], axis=0)
    return {
        "seeds": list(seeds),
        "columns": [
            "original_replay",
            "original_coupled",
            "grounded_replay",
            "grounded_coupled",
            "replay_gain",
            "command_gain",
            "command_minus_replay",
        ],
        "point": point.tolist(),
        "lower": lower.tolist(),
        "upper": upper.tolist(),
        "exclusions": [],
    }


def render(*, analysis, output_dir):
    import csv

    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "comparison.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seed", *analysis["columns"]])
        writer.writerows(
            [seed, *row]
            for seed, row in zip([*analysis["seeds"], "mean"], analysis["point"], strict=True)
        )
    fig, ax = plt.subplots(figsize=(6, 4))
    for seed, row in zip(analysis["seeds"], analysis["point"], strict=False):
        ax.plot([0, 1], [row[5], row[4]], marker="o", label=f"Seed {seed}")
    ax.set_xticks([0, 1], ["Command lamp", "Replay lamp"])
    ax.set_ylabel("Grounded minus original height R²")
    ax.axhline(0, color="0.7", linewidth=0.8)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "comparison.png", dpi=160)
    plt.close(fig)
    return {"table": "comparison.csv", "figure": "comparison.png"}
