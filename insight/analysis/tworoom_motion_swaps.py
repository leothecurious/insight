"""Analyze paired frozen-target swaps on TwoRoom validation windows."""

import numpy as np

from insight.analysis.tables import write

SWAPS = ("native", "wood", "phase", "both_nuisances", "path", "all")


def analyze(raw):
    n = len(raw["ep_idx"])
    if n != 128 or len(np.unique(raw["ep_idx"])) != n:
        raise ValueError("expected 128 distinct validation episodes")
    if not (raw["ep_idx"] == raw["ep_idx"][:, :1]).all():
        raise ValueError("episode changes within a window")
    if not (np.diff(raw["step_idx"], axis=1) == 5).all():
        raise ValueError("incorrect window spacing")
    if not (np.diff(raw["pos_agent"].reshape(n // 2, 2, -1), axis=1) != 0).any(axis=2).all():
        raise ValueError("paired paths are identical")
    pairs = n // 2
    rng = np.random.default_rng(20270102)
    draws = rng.multinomial(pairs, np.full(pairs, 1 / pairs), size=5000) / pairs
    donor = np.arange(n) ^ 1
    result = {"pairs": pairs, "draws": len(draws), "percentiles": [2.5, 97.5], "runs": {}}
    for arm in ("bob", "steady"):
        native = raw[f"{arm}_native"]
        if native.shape != (n, 2, 3, 8):
            raise ValueError("unexpected head or target shape")
        if not np.array_equal(raw[f"{arm}_path"], raw[f"{arm}_both_nuisances"][donor]):
            raise ValueError("path donor mismatch")
        if not np.array_equal(raw[f"{arm}_all"], native[donor]):
            raise ValueError("joint donor mismatch")
        h, d = native[:, 0], native[:, 1]
        variance = d.var(axis=0).mean()
        singular = np.linalg.svd((d - d.mean(axis=0)).reshape(-1, d.shape[-1]), compute_uv=False)
        spectrum = singular**2 / (singular**2).sum()
        spectrum = spectrum[spectrum > 0]
        effective_rank = float(np.exp(-(spectrum * np.log(spectrum)).sum()))
        targets = d.reshape(pairs, 2, -1)
        boot_v = draws @ (targets**2).mean((1, 2)) - ((draws @ targets.mean(1)) ** 2).mean(1)
        if variance <= 0 or (boot_v <= 0).any():
            raise ValueError("zero target variance")
        scores, errors = {}, {}
        for name in SWAPS:
            hs, ds = raw[f"{arm}_{name}"][:, 0], raw[f"{arm}_{name}"][:, 1]
            err = ((hs - d) ** 2).reshape(pairs, -1).mean(1)
            errors[name] = err
            scores[name] = {
                "frozen_target_mse": float(err.mean()),
                "skill": float(1 - err.mean() / variance),
                "head_shift_mse": float(((hs - h) ** 2).mean()),
                "target_shift_mse": float(((ds - d) ** 2).mean()),
                "rematched_mse": float(((hs - ds) ** 2).mean()),
                "skill_interval": np.percentile(1 - (draws @ err) / boot_v, [2.5, 97.5]).tolist(),
            }
        contrast = errors["both_nuisances"] - errors["path"]
        result["runs"][arm] = {
            "target_variance": float(variance),
            "target_effective_rank": effective_rank,
            "swaps": scores,
            "pairs_higher_error_swapping_nuisances_than_path": int((contrast > 0).sum()),
            "path_swap_skill_minus_nuisance_swap_skill": float(contrast.mean() / variance),
            "contrast_interval": np.percentile((draws @ contrast) / boot_v, [2.5, 97.5]).tolist(),
        }
    return result


def write_tables(name, analysis, output):
    rows = []
    for arm, run in analysis["runs"].items():
        for swap, score in run["swaps"].items():
            rows.append(
                {
                    "arm": arm,
                    "seed": analysis["measurement"]["seed"],
                    "swap": swap,
                    **{k: v for k, v in score.items() if k != "skill_interval"},
                    "skill_low": score["skill_interval"][0],
                    "skill_high": score["skill_interval"][1],
                }
            )
    write(output / f"{name}-swaps.csv", list(rows[0]), rows)
    rows = [
        {
            "arm": arm,
            "seed": analysis["measurement"]["seed"],
            "target_variance": run["target_variance"],
            "target_effective_rank": run["target_effective_rank"],
            "pairs_higher_error_swapping_nuisances_than_path": run[
                "pairs_higher_error_swapping_nuisances_than_path"
            ],
            "path_swap_skill_minus_nuisance_swap_skill": run[
                "path_swap_skill_minus_nuisance_swap_skill"
            ],
            "contrast_low": run["contrast_interval"][0],
            "contrast_high": run["contrast_interval"][1],
        }
        for arm, run in analysis["runs"].items()
    ]
    write(output / f"{name}-contrasts.csv", list(rows[0]), rows)
