"""Write portable tables from the already-computed analysis."""

import csv


def _write(path, columns, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_tables(name, analysis, output):
    if name in ("dino_idm_gain", "sigreg_sensitivity"):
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
    elif name == "grounded_gain":
        rows = []
        for i, seed in enumerate([*analysis["seeds"], "equal_seed_mean"]):
            for j, metric in enumerate(analysis["columns"]):
                rows.append(
                    {
                        "seed": seed,
                        "metric": metric,
                        "estimate_r2": analysis["point"][i][j],
                        "episode_bootstrap_ci95_lower_r2": analysis["lower"][i][j],
                        "episode_bootstrap_ci95_upper_r2": analysis["upper"][i][j],
                    }
                )
        _write(output / "grounded-height-gains.csv", list(rows[0]), rows)
    elif name == "feature_panel":
        rows = []
        for cell, record in sorted(analysis["cells"].items()):
            for layer, probes in sorted(record["scores"].items()):
                for probe, metrics in sorted(probes.items()):
                    rows.append(
                        {
                            "cell": cell,
                            "seed": record["seed"],
                            "layer": layer,
                            "probe": probe,
                            "dino_y_r2": metrics["dino_y"],
                            "cactus_x_r2": metrics["cactus_x"],
                            "ceiling_r2": metrics["ceiling"],
                            "cloud_height_r2": metrics["cloud_height"],
                            "cloud_position_mean_cosine": metrics["cloud_position_mean"],
                        }
                    )
        _write(output / "feature-readouts.csv", list(rows[0]), rows)
    elif name == "decision":
        _decision(analysis, output)
    elif name == "e5_effect":
        _effect(analysis, output)
    elif name == "pilot":
        _pilot(analysis, output)
    else:
        raise ValueError(f"unknown result: {name}")


def _decision(analysis, output):
    gates = []
    for model, gate in sorted(analysis["gates"].items()):
        gates.append(
            {
                "model_seed": model,
                "heart_count_r2": gate["r2"],
                "positive_recall": gate["recall"][0],
                "negative_recall": gate["recall"][1],
                "original_eligible": gate["eligible"],
                "ranking_eligible": gate["ranking_eligible"],
                "sensitivity_predictions_available": gate["sensitivity_predictions_available"],
                "minimum_real_margin": gate["minimum_real_margin"],
                "exploratory_seed": gate["exploratory_seed"],
            }
        )
    _write(output / "decision-eligibility.csv", list(gates[0]), gates)
    scores, pairs = [], []
    for rule in ("original", "ranking_sensitivity_post_hoc"):
        for model, data in sorted(analysis[rule]["rows"].items()):
            for metric in (
                "strict",
                "fair",
                "lower",
                "upper",
                "template_strict",
                "template_fair",
                "template_lower",
                "template_upper",
            ):
                scores.append(
                    {
                        "rule": rule,
                        "model_seed": model,
                        "metric": metric,
                        "estimate_fraction": data[metric],
                        "template_bootstrap_ci95_lower": data[metric + "_ci95"][0],
                        "template_bootstrap_ci95_upper": data[metric + "_ci95"][1],
                        **{f"count_{k}": v for k, v in data["counts"].items()},
                    }
                )
        for seed, metrics in sorted(analysis[rule]["paired"].items()):
            for metric, data in metrics.items():
                pairs.append(
                    {
                        "rule": rule,
                        "seed": seed,
                        "metric": metric,
                        "pldm_minus_motion": data["difference_pldm_minus_motion"],
                        "template_bootstrap_ci95_lower": data["ci95"][0],
                        "template_bootstrap_ci95_upper": data["ci95"][1],
                    }
                )
    columns = [
        "rule",
        "model_seed",
        "metric",
        "estimate_fraction",
        "template_bootstrap_ci95_lower",
        "template_bootstrap_ci95_upper",
        "count_strict",
        "count_correct",
        "count_unsafe",
        "count_ties",
        "count_position_pairs",
        "count_speed_pairs",
    ]
    _write(output / "decision-outcomes.csv", columns, scores)
    _write(
        output / "decision-paired-differences.csv",
        [
            "rule",
            "seed",
            "metric",
            "pldm_minus_motion",
            "template_bootstrap_ci95_lower",
            "template_bootstrap_ci95_upper",
        ],
        pairs,
    )


def _effect(analysis, output):
    overview, aucs, heights, contrasts, differences = [], [], [], [], []
    for subset in ("registered", "unchanged_observed_hearts_post_hoc"):
        data = analysis[subset]
        overview.append(
            {
                "subset": subset,
                "graded_histories": data["graded_histories"],
                "binary_histories": data["binary_histories"],
                "command_auroc": data["command_auroc"],
                "all_eligible": data["middle_fourth_step"]["all_eligible"],
                "registered_directional_rule_passed": analysis["directional_rule_passed"]
                if subset == "registered"
                else None,
            }
        )
        for model, row in sorted(data["rows"].items()):
            for step, (auc, matched) in enumerate(
                zip(row["auroc"], row["within_history_and_cap"], strict=True), 1
            ):
                aucs.append(
                    {
                        "subset": subset,
                        "model_seed": model,
                        "step": step,
                        "auroc": auc,
                        "within_history_and_cap_auroc": matched["auc"],
                        "eligible_pairs": matched["pairs"],
                    }
                )
            for source in ("truth", "real", "forecast"):
                for ceiling, values in zip(
                    (800, 860, 950, 995),
                    zip(
                        row[source]["press"],
                        row[source]["wait"],
                        row[source]["effect"],
                        strict=True,
                    ),
                    strict=True,
                ):
                    for step, (press, wait, effect) in enumerate(zip(*values, strict=True), 1):
                        heights.append(
                            {
                                "subset": subset,
                                "model_seed": model,
                                "source": source,
                                "ceiling_milliunits": ceiling,
                                "step": step,
                                "press_height_apex_fraction": press,
                                "wait_height_apex_fraction": wait,
                                "press_minus_wait_apex_fraction": effect,
                            }
                        )
            for ceiling_pair, value in row["adjacent"].items():
                for source in ("truth", "real", "forecast"):
                    for step, (mean, rmse, resolved) in enumerate(
                        zip(
                            value["mean"][source],
                            value["rmse"][source],
                            value["resolved"],
                            strict=True,
                        ),
                        1,
                    ):
                        contrasts.append(
                            {
                                "subset": subset,
                                "model_seed": model,
                                "ceiling_pair_milliunits": ceiling_pair,
                                "step": step,
                                "source": source,
                                "mean_effect_difference_apex_fraction": mean,
                                "effect_difference_rmse_apex_fraction": rmse,
                                "real_frame_resolved": resolved,
                            }
                        )
        comp = data["middle_fourth_step"]
        for i, seed in enumerate(comp["rows"]):
            for j, metric in enumerate(comp["cols"]):
                differences.append(
                    {
                        "subset": subset,
                        "seed": seed,
                        "metric": metric,
                        "ceiling_pair_milliunits": "860-950",
                        "forecast_step": 4,
                        "motion_minus_pldm_rmse_apex_fraction": comp["estimate"][i][j],
                        "history_bootstrap_ci95_lower_apex_fraction": comp["lo"][i][j],
                        "history_bootstrap_ci95_upper_apex_fraction": comp["hi"][i][j],
                        "all_eligible": comp["all_eligible"],
                    }
                )
    for filename, rows in (
        ("effect-subsets.csv", overview),
        ("effect-auroc.csv", aucs),
        ("effect-heights.csv", heights),
        ("effect-adjacent-ceilings.csv", contrasts),
        ("effect-paired-rmse.csv", differences),
    ):
        _write(output / filename, list(rows[0]), rows)


def _pilot(analysis, output):
    rows = []
    swaps = []
    for arm, steps in sorted(analysis["scores"].items()):
        for checkpoint, displays in sorted(steps.items()):
            for display, data in sorted(displays.items()):
                for layer, metrics in sorted(data["r2"].items()):
                    for metric, value in sorted(metrics.items()):
                        rows.append(
                            {
                                "arm": arm,
                                "seed": 1,
                                "checkpoint": checkpoint,
                                "display": display,
                                "layer": layer,
                                "metric": metric,
                                "r2": value,
                            }
                        )
                for layer, metrics in sorted(data["swaps"].items()):
                    swaps.append(
                        {
                            "arm": arm,
                            "seed": 1,
                            "checkpoint": checkpoint,
                            "display": display,
                            "layer": layer,
                            **metrics,
                        }
                    )
    _write(output / "tag-pilot-readouts.csv", list(rows[0]), rows)
    _write(output / "tag-pilot-swap-sensitivity.csv", list(swaps[0]), swaps)
