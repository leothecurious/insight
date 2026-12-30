"""Paired episode bootstrap for aligned scalar prediction records."""

import numpy as np


def r2(records, arms, seeds, draws, bootstrap_seed):
    cases, predictions = None, []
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
            predictions.append(prediction)
    episode, _, label, _, _ = cases
    label = label.astype(float)
    groups, counts = np.unique(episode, return_counts=True)
    if (
        len(label) != 4000
        or len(groups) != 1000
        or not np.all(counts == 4)
        or not np.isfinite(label).all()
    ):
        raise ValueError("expected four finite cases from each of 1000 episodes")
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

    def estimate(totals):
        n, total, squared = np.moveaxis(totals[..., :3], -1, 0)
        variance = squared - total**2 / n
        if np.any(variance <= 0):
            raise ValueError("zero target variance")
        return (1 - totals[..., 3:] / variance[..., None]).reshape(
            *totals.shape[:-1], len(seeds), len(arms)
        )

    point = estimate(sums.sum(axis=0))
    rng = np.random.default_rng(bootstrap_seed)
    boot = np.concatenate(
        [
            estimate(
                sums[rng.integers(len(groups), size=(min(100, draws - start), len(groups)))].sum(
                    axis=1
                )
            )
            for start in range(0, draws, 100)
        ]
    )
    return point, boot
