"""Registered E3 primary contrast on matched per-frame predictions."""

import numpy as np

from insight.analysis.paired import r2 as paired_r2


def analyze(
    *, records, roles, seeds, draws=10000, bootstrap_seed=0, threshold=0.1, registered_rule=True
):
    """Score paired predictions from verified records grouped by cell and seed."""
    arms = [roles[name] for name in ("plain_replay", "idm_replay", "plain_coupled", "idm_coupled")]
    if len(set(arms)) != 4:
        raise ValueError("contrast roles must identify four distinct cells")
    r2, boot = paired_r2(records, arms, seeds, draws, bootstrap_seed)
    replay = r2[:, 1] - r2[:, 0]
    coupled = r2[:, 3] - r2[:, 2]
    contrast = replay - coupled
    means = ((boot[:, :, 1] - boot[:, :, 0]) - (boot[:, :, 3] - boot[:, :, 2])).mean(axis=1)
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


def import_archive(*, folder, names, hashes, seeds):
    """Verify the registered packet's prediction files and map them to result records."""
    from pathlib import Path

    from insight.provenance import digest

    folder = Path(folder).resolve()
    records = {}
    for cell, arm in names.items():
        for seed in seeds:
            name = f"primary/s{seed}/{arm}.npz"
            path = (folder / name).resolve()
            if (
                not path.is_relative_to(folder)
                or not path.is_file()
                or digest(path) != hashes[name]
            ):
                raise ValueError(f"missing or mismatched archived prediction: {name}")
            records.setdefault(cell, {}).setdefault(seed, {})["final"] = {
                "artifacts": {"predictions": path}
            }
    return records
