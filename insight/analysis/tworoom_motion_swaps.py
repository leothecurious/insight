"""Analyze paired frozen-target swaps on TwoRoom validation windows."""

import numpy as np

from insight.analysis.tables import write

SWAPS = ("native", "wood", "phase", "both_nuisances", "path", "all")


def analyze(raw):
    n = len(raw["ep_idx"])
    if n != 128 or len(np.unique(raw["ep_idx"])) != n:
        raise ValueError("expected 128 distinct validation episodes")
    if not (np.diff(raw["pos_agent"].reshape(n // 2, 2, -1), axis=1) != 0).any(axis=2).all():
        raise ValueError("paired paths are identical")
    pairs = n // 2
    rng = np.random.default_rng(20270102)
    draws = rng.multinomial(pairs, np.full(pairs, 1 / pairs), size=5000) / pairs
    result = {"pairs": pairs, "draws": len(draws), "percentiles": [2.5, 97.5], "runs": {}}
    for arm in ("bob", "steady"):
        h, d = raw[f"{arm}_native"][:, 0], raw[f"{arm}_native"][:, 1]
        variance = d.var(axis=0).mean()
        centered = d - d.mean(axis=0)
        singular = np.linalg.svd(centered.reshape(-1, d.shape[-1]), compute_uv=False)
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
            "target_sd_by_dimension": np.sqrt((centered**2).mean((0, 1))).tolist(),
            "swaps": scores,
            "pairs_higher_error_swapping_nuisances_than_path": int((contrast > 0).sum()),
            "path_swap_skill_minus_nuisance_swap_skill": float(contrast.mean() / variance),
            "contrast_interval": np.percentile((draws @ contrast) / boot_v, [2.5, 97.5]).tolist(),
        }
    return result


def write_tables(name, analysis, output):
    swaps, contrasts = [], []
    for arm, run in analysis["runs"].items():
        ids = {"arm": arm, "seed": analysis["measurement"]["seed"]}
        for swap, score in run["swaps"].items():
            low, high = score["skill_interval"]
            values = {k: v for k, v in score.items() if k != "skill_interval"}
            swaps.append({**ids, "swap": swap, **values, "skill_low": low, "skill_high": high})
        keys = (
            "target_variance",
            "target_effective_rank",
            "pairs_higher_error_swapping_nuisances_than_path",
            "path_swap_skill_minus_nuisance_swap_skill",
        )
        low, high = run["contrast_interval"]
        values = {k: run[k] for k in keys}
        contrasts.append({**ids, **values, "contrast_low": low, "contrast_high": high})
    write(output / f"{name}-swaps.csv", list(swaps[0]), swaps)
    write(output / f"{name}-contrasts.csv", list(contrasts[0]), contrasts)
