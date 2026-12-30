"""Registered E3 primary contrast on matched per-frame predictions."""

import numpy as np


def analyze(
    *, records, roles, seeds, draws=10000, bootstrap_seed=0, threshold=0.1, registered_rule=True
):
    """Score paired predictions from verified records grouped by cell and seed."""
    arms = [roles[name] for name in ("plain_replay", "idm_replay", "plain_coupled", "idm_coupled")]
    if len(set(arms)) != 4:
        raise ValueError("contrast roles must identify four distinct cells")
    cases = None
    predictions = []
    for seed in seeds:
        for arm in arms:
            path = records[arm][seed]["final"]["artifacts"]["predictions"]
            with np.load(path, allow_pickle=False) as record:
                key = tuple(record[k] for k in ("episode", "step", "label", "window", "frame"))
                if cases is None:
                    cases = key
                elif any(not np.array_equal(a, b) for a, b in zip(cases, key, strict=True)):
                    raise ValueError(f"unmatched cases: {arm}, seed {seed}")
                prediction = np.asarray(record["predicted"], dtype=float)
            if prediction.shape != cases[0].shape or not np.isfinite(prediction).all():
                raise ValueError(f"invalid predictions: {arm}, seed {seed}")
            predictions.append(prediction)
    episode, _, label, _, _ = cases
    label = label.astype(float)
    groups = np.unique(episode)
    if len(label) != 4000 or len(groups) != 1000 or not np.isfinite(label).all():
        raise ValueError("expected 4000 finite cases from 1000 episodes")
    centered = label - label.mean()
    residual = (np.asarray(predictions) - label) ** 2
    sums = np.array(
        [
            np.r_[
                mask.sum(),
                centered[mask].sum(),
                np.square(centered[mask]).sum(),
                residual[:, mask].sum(axis=1),
            ]
            for group in groups
            for mask in [episode == group]
        ]
    )

    def estimates(totals):
        n, total, squared = np.moveaxis(totals[..., :3], -1, 0)
        variance = squared - total**2 / n
        if np.any(variance <= 0):
            raise ValueError("zero target variance")
        r2 = (1 - totals[..., 3:] / variance[..., None]).reshape(
            *totals.shape[:-1], len(seeds), len(arms)
        )
        replay = r2[..., 1] - r2[..., 0]
        coupled = r2[..., 3] - r2[..., 2]
        return r2, replay, coupled, replay - coupled

    r2, replay, coupled, contrast = estimates(sums.sum(axis=0))
    rng = np.random.default_rng(bootstrap_seed)
    means = []
    for start in range(0, draws, 100):
        samples = rng.integers(len(groups), size=(min(100, draws - start), len(groups)))
        means.extend(estimates(sums[samples].sum(axis=1))[-1].mean(axis=1))
    low, high = np.percentile(means, [2.5, 97.5])
    verdict = "Inconclusive"
    if np.all(contrast > 0) and np.all(replay > 0) and low > threshold:
        verdict = "Yes"
    elif np.all(contrast < 0) and high < -threshold:
        verdict = "No"
    return {
        "seeds": list(seeds),
        "r2": r2.tolist(),
        "replay_gain": replay.tolist(),
        "coupled_gain": coupled.tolist(),
        "contrasts": contrast.tolist(),
        "mean": float(contrast.mean()),
        "span": [float(contrast.min()), float(contrast.max())],
        "conditional_interval": [float(low), float(high)],
        **({"conditional_on_training_acceptance": verdict} if registered_rule else {}),
    }


def render(*, analysis, output_dir):
    """Plot the registered gains and write the values used for the figure."""
    import csv

    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "comparison.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seed", "replay_gain", "coupled_gain", "contrast"])
        writer.writerows(
            zip(
                analysis["seeds"],
                analysis["replay_gain"],
                analysis["coupled_gain"],
                analysis["contrasts"],
                strict=True,
            )
        )
    fig, ax = plt.subplots(figsize=(6, 4))
    for seed, replay, coupled in zip(
        analysis["seeds"], analysis["replay_gain"], analysis["coupled_gain"], strict=True
    ):
        ax.plot([0, 1], [coupled, replay], marker="o", label=f"Seed {seed}")
    ax.set_xticks([0, 1], ["Command lamp", "Replay lamp"])
    ax.set_ylabel("IDM gain in lamp-off height R²")
    ax.axhline(0, color="0.7", linewidth=0.8)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "comparison.png", dpi=160)
    plt.close(fig)
    return {"table": "comparison.csv", "figure": "comparison.png"}
