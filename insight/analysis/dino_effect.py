"""Paired capped-Dino press effects on the registered histories."""

from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, PredefinedSplit

from insight.envs.dino import CEILING


def baseline(history, active, episodes, folds=None):
    """Score each episode from frequencies fitted on the other four folds."""
    pred = np.empty(len(history), dtype=float)
    split = (
        GroupKFold(5).split(history, groups=episodes)
        if folds is None
        else PredefinedSplit(folds).split()
    )
    for train, test in split:
        count = np.bincount(history[train], minlength=4)
        positive = np.bincount(history[train], weights=active[train], minlength=4)
        pred[test] = ((positive + 0.5) / (count + 1))[history[test]]
    return pred


def matched_auc(group, active, response):
    """Weight strata by their number of eligible effective/ignored pairs."""
    weighted = []
    for c in np.unique(group):
        keep = group == c
        pos = int(active[keep].sum())
        neg = int(keep.sum() - pos)
        if pos and neg:
            weighted.append((float(roc_auc_score(active[keep], response[keep])), pos * neg))
    auc, pairs = np.asarray(weighted).T
    return {"auc": float(np.average(auc, weights=pairs)), "pairs": int(pairs.sum())}


def _analyze(cases, records, folds=None):
    ids = cases["grades_episode"]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate E5 graded histories")
    history = (2 * cases["own"][:, 0] + cases["own"][:, 1]).astype(int)
    active = cases["active"]
    caps = np.searchsorted(
        np.array([0.8, 0.86, 0.95, 0.995], dtype=cases["context"].dtype),
        cases["context"][:, -1, CEILING],
    )
    if np.max(caps) >= 4:
        raise ValueError("unsupported E5 ceiling")
    ref = baseline(history, active, cases["episode"], folds)
    scores = {
        "command_auroc": float(roc_auc_score(active, ref)),
        "graded_histories": len(ids),
        "binary_histories": len(active),
        "rows": {},
    }
    errors = {}
    for key, cell in records.items():
        np.testing.assert_array_equal(cell["ids"], ids)
        np.testing.assert_array_equal(cell["episode"], cases["episode"])
        np.testing.assert_array_equal(cell["active"], active)
        n = cell["norm"]
        row = {
            "auroc": [float(roc_auc_score(active, v)) for v in n.T],
            "within_history_and_cap": [matched_auc(history * 4 + caps, active, v) for v in n.T],
        }
        effects = {}
        for tag in ("truth", "real", "forecast"):
            y = cell[tag].astype(float)
            if y.shape != (len(ids), 4, 2, 4) or not np.isfinite(y).all():
                raise ValueError("invalid E5 height predictions")
            effects[tag] = y[:, :, 0] - y[:, :, 1]
            row[tag] = {
                "press": y[:, :, 0].mean(0).tolist(),
                "wait": y[:, :, 1].mean(0).tolist(),
                "effect": effects[tag].mean(0).tolist(),
            }
        row["adjacent"] = {}
        for i, k in enumerate(("800-860", "860-950", "950-995")):
            contrasts = {tag: np.diff(v, axis=1)[:, i] for tag, v in effects.items()}
            e = {
                tag: np.sqrt(np.mean((v - contrasts["truth"]) ** 2, axis=0))
                for tag, v in contrasts.items()
            }
            truth = contrasts["truth"].mean(0)
            eligible = (
                (abs(truth) > 1e-6)
                & (e["real"] < abs(truth) / 2)
                & (contrasts["real"].mean(0) * truth > 0)
            )
            row["adjacent"][k] = {
                "mean": {t: v.mean(0).tolist() for t, v in contrasts.items()},
                "rmse": {t: v.tolist() for t, v in e.items()},
                "resolved": eligible.tolist(),
            }
            if i == 1:
                errors[key] = np.stack(
                    [
                        (contrasts[tag][:, -1] - contrasts["truth"][:, -1]) ** 2
                        for tag in ("forecast", "real")
                    ]
                )
        scores["rows"][key] = row
    rng = np.random.default_rng(0)
    e = np.stack(
        [errors[f"{recipe}-{s}"] for s in [2, 3] for recipe in ("motion", "pldm")]
    ).reshape(2, 2, 2, -1)

    def estimate(t):
        vals = np.sqrt(e[..., t].mean(-1))
        diff = vals[:, 0] - vals[:, 1]
        return np.concatenate([diff, diff.mean(0, keepdims=True)], axis=0)

    estimate0 = estimate(np.arange(len(ids)))
    boot = np.concatenate(
        [estimate(rng.integers(0, len(ids), size=(100, len(ids)))) for _ in range(100)], axis=-1
    )
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=-1)
    scores["middle_fourth_step"] = {
        "rows": [2, 3, "equal_seed_mean"],
        "cols": ["forecast_RMSE_difference", "real_RMSE_difference"],
        "estimate": estimate0.tolist(),
        "lo": lo.tolist(),
        "hi": hi.tolist(),
        "all_eligible": all(
            r["adjacent"]["860-950"]["resolved"][-1] for r in scores["rows"].values()
        ),
    }
    return scores


def analyze(*, records):
    from insight.metrics.dino_effect import CASE_HASH, FOLDS_HASH
    from insight.provenance import digest

    cases, models, folds = None, {}, None
    for cell, arm in (("motion_dino_decision", "motion"), ("pldm_dino_decision", "pldm")):
        for seed in (2, 3):
            try:
                paths = records[cell][seed]["final"]["artifacts"]
                case_path, prediction_path, folds_path = (
                    Path(paths["cases"]),
                    Path(paths["predictions"]),
                    Path(paths["folds"]),
                )
                if digest(folds_path) != FOLDS_HASH:
                    raise ValueError("incorrect E5 fold identity")
                current_folds = np.loadtxt(folds_path, dtype=int)
                if folds is None:
                    folds = current_folds
                elif not np.array_equal(folds, current_folds):
                    raise ValueError("E5 folds do not align")
                if digest(case_path) != CASE_HASH:
                    raise ValueError("incorrect E5 case identity")
                if cases is None:
                    with np.load(case_path, allow_pickle=False) as archive:
                        cases = dict(archive)
                with np.load(prediction_path, allow_pickle=False) as archive:
                    model = dict(archive)
            except (KeyError, FileNotFoundError) as exc:
                raise ValueError(f"missing E5 record: {cell} seed {seed}") from exc
            for record_key, case_key in (
                ("ids", "grades_episode"),
                ("episode", "episode"),
                ("active", "active"),
            ):
                if not np.array_equal(model[record_key], cases[case_key]):
                    raise ValueError("E5 histories or labels do not align")
            if not np.array_equal(model["truth"], cases["grades_future"][..., 1]):
                raise ValueError("E5 target does not match the case file")
            models[f"{arm}-{seed}"] = model
    graded = np.ptp(cases["grades_context"][..., 5], axis=(1, 2)) == 0
    binary = np.ptp(cases["context"][:, :, 5], axis=1) == 0
    if not np.array_equal(graded, np.isin(cases["grades_episode"], cases["episode"][binary])):
        raise ValueError("E5 history subsets do not align")
    filtered_cases = dict(cases)
    for key in ("grades_episode", "grades_context", "grades_future", "grades_own"):
        filtered_cases[key] = cases[key][graded]
    for key in ("episode", "active", "context", "own"):
        filtered_cases[key] = cases[key][binary]
    filtered_models = {}
    for name, model in models.items():
        filtered_models[name] = {
            key: value[graded if key in ("ids", "truth", "real", "forecast") else binary]
            for key, value in model.items()
        }
    if folds.shape != cases["episode"].shape or set(folds) != set(range(5)):
        raise ValueError("invalid registered E5 folds")
    for episode in np.unique(cases["episode"]):
        if len(np.unique(folds[cases["episode"] == episode])) != 1:
            raise ValueError("an E5 episode crosses folds")
    registered = _analyze(cases, models, folds)
    comparison = registered["middle_fourth_step"]
    estimates = np.asarray(comparison["estimate"])[:, 0]
    lo, hi = comparison["lo"][2][0], comparison["hi"][2][0]
    directional = bool(
        comparison["all_eligible"]
        and ((np.all(estimates[:2] > 0) and lo > 0) or (np.all(estimates[:2] < 0) and hi < 0))
    )
    return {
        "registered": registered,
        "directional_rule_passed": directional,
        "unchanged_observed_hearts_post_hoc": _analyze(filtered_cases, filtered_models),
        "bootstrap": {"draws": 10000, "seed": 0},
    }


def render(*, analysis, output_dir):
    import matplotlib.pyplot as plt

    rows = analysis["registered"]["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    labels = []
    for i, name in enumerate(("motion-2", "pldm-2", "motion-3", "pldm-3")):
        row = rows[name]
        labels.append(name)
        axes[0].scatter(row["auroc"][0], i)
        contrast = row["adjacent"]["860-950"]["mean"]
        real, forecast = contrast["real"][3], contrast["forecast"][3]
        axes[1].plot([real, forecast], [i, i], color="0.5")
        axes[1].scatter(
            real,
            i,
            facecolors="white",
            edgecolors="black",
            label="Real frame" if i == 0 else None,
            zorder=3,
        )
        axes[1].scatter(forecast, i, color="black", label="Forecast" if i == 0 else None, zorder=3)
    for ax in axes:
        ax.set_yticks(range(4), labels)
        ax.invert_yaxis()
    axes[0].set_xlabel("Step 1 forecast AUROC")
    axes[1].set_xlabel("Step 4 effect: real → forecast")
    axes[1].legend(frameon=False)
    fig.suptitle("Registered E5 histories")
    fig.tight_layout()
    path = Path(output_dir) / "e5.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return {"figure": path.name}
