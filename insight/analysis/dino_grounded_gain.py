"""Paired lamp-off height readout for grounded and original IDM."""

import numpy as np


def analyze(*, records, roles, seeds, draws=10000, bootstrap_seed=0):
    arms = [
        roles[name]
        for name in ("original_replay", "original_coupled", "grounded_replay", "grounded_coupled")
    ]
    if len(set(arms)) != 4:
        raise ValueError("contrast roles must identify four distinct cells")
    cases = None
    errors = []
    for seed in seeds:
        for arm in arms:
            path = records[arm][seed]["final"]["artifacts"]["predictions"]
            with np.load(path, allow_pickle=False) as record:
                current = tuple(record[k] for k in ("episode", "step", "label", "window", "frame"))
                if cases is None:
                    cases = current
                elif any(not np.array_equal(a, b) for a, b in zip(cases, current, strict=True)):
                    raise ValueError(f"unmatched cases: {arm}, seed {seed}")
                prediction = np.asarray(record["predicted"], dtype=float)
            if prediction.shape != cases[0].shape or not np.isfinite(prediction).all():
                raise ValueError(f"invalid predictions: {arm}, seed {seed}")
            errors.append(np.square(prediction - cases[2].astype(float)))
    episode, _, label, _, _ = cases
    label = label.astype(float)
    groups, inverse, counts = np.unique(episode, return_inverse=True, return_counts=True)
    if (
        len(label) != 4000
        or len(groups) != 1000
        or not np.all(counts == 4)
        or not np.isfinite(label).all()
    ):
        raise ValueError("expected four finite cases from each of 1000 episodes")
    parts = np.vstack(
        [np.bincount(inverse, weights=value) for value in (label, label * label, *errors)]
    )

    def estimate(indices):
        sums = parts[:, indices].sum(-1)
        variance = sums[1] - sums[0] ** 2 / (4 * len(groups))
        if np.any(variance <= 0):
            raise ValueError("zero target variance")
        scores = (1 - sums[2:] / variance).reshape(len(seeds), 4, -1)
        replay, command = scores[:, 2] - scores[:, 0], scores[:, 3] - scores[:, 1]
        values = np.concatenate(
            (scores, np.stack((replay, command, command - replay), axis=1)), axis=1
        )
        return np.concatenate((values, values.mean(axis=0, keepdims=True)), axis=0)

    point = estimate(np.arange(len(groups)))[:, :, 0]
    rng = np.random.default_rng(bootstrap_seed)
    boot = np.concatenate(
        [
            estimate(rng.integers(len(groups), size=(min(100, draws - start), len(groups))))
            for start in range(0, draws, 100)
        ],
        axis=-1,
    )
    lower, upper = np.quantile(boot, [0.025, 0.975], axis=-1)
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
            zip([*analysis["seeds"], "mean"], *zip(*analysis["point"], strict=True), strict=True)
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
