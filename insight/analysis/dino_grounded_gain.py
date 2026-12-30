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
