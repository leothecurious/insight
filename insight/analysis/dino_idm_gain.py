"""Registered E3 primary contrast on matched per-frame predictions."""

import numpy as np

from insight.analysis.paired import r2 as paired_r2


def analyze(
    *,
    records,
    roles,
    seeds,
    draws=10000,
    bootstrap_seed=0,
    threshold=0.1,
    registered_rule=True,
    result_label=None,
    rule_label="conditional_on_training_acceptance",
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
        **({"result": result_label} if result_label else {}),
        **({rule_label: verdict} if registered_rule else {}),
    }


def write_tables(name, analysis, output):
    from insight.analysis.tables import write as _write

    rows = []
    for i, seed in enumerate(analysis["seeds"]):
        a, b, c, d = analysis["r2"][i]
        rows.append(
            {
                "seed": seed,
                "plain_replay_r2": a,
                "idm_replay_r2": b,
                "plain_command_r2": c,
                "idm_command_r2": d,
                "replay_gain_r2": analysis["replay_gain"][i],
                "command_gain_r2": analysis["coupled_gain"][i],
                "contrast_r2": analysis["contrasts"][i],
            }
        )
    _write(output / "height-gains-by-seed.csv", list(rows[0]), rows)
    interval = analysis["conditional_interval"]
    rule = (
        "e3_rule_applied_to_sensitivity"
        if "e3_rule_applied_to_sensitivity" in analysis
        else "conditional_on_training_acceptance"
    )
    row = {
        "equal_seed_mean_contrast_r2": analysis["mean"],
        "seed_min_contrast_r2": analysis["span"][0],
        "seed_max_contrast_r2": analysis["span"][1],
        "conditional_episode_bootstrap_ci95_lower_r2": interval[0],
        "conditional_episode_bootstrap_ci95_upper_r2": interval[1],
        "rule": rule,
        "rule_verdict": analysis.get(rule),
        "result": analysis.get("result", name),
    }
    _write(output / "height-gain-summary.csv", list(row), [row])
