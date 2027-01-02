"""Analyze saved development timing heights against a pinned case packet."""

import argparse
import json
from pathlib import Path

import numpy as np

from insight.analysis.tables import write
from insight.provenance import digest

CASE_SHA256 = "7be5c7bc2dcfc6065e1d2588130a3cf1bb715222f7b3b2accad8d18d2bda493b"
CASE_FIELDS = ("family", "template", "step", "ceilings", "height")
IMAGE = "decoded_feedback_pixel_endpoint_original"
LATENT = "native_projector_original"
ENDPOINT = "native_feedback_pixel_endpoint_original"
EXPECTED = {
    f"{model}_{seed}" for model in ("action", "h", "motion", "p", "pldm") for seed in (1, 2, 3)
} | {"noidm_2", "noidm_3"}
GATED = {f"lewm_{seed}" for seed in (1, 2, 3)}
ZERO_RMSE = 3 / 7


def load_cases(path):
    """Load the frozen fresh development cases without opening any other split."""
    path = Path(path)
    if digest(path) != CASE_SHA256:
        raise ValueError("timing case packet checksum mismatch")
    with np.load(path, allow_pickle=False) as data:
        cases = {key: data[key] for key in CASE_FIELDS}
    groups, counts = np.unique(cases["template"], return_counts=True)
    if (
        cases["height"].shape != (120, 4, 3, 2)
        or len(np.unique(cases["family"])) != 120
        or len(groups) != 30
        or not np.all(counts == 4)
        or not np.isfinite(cases["height"]).all()
    ):
        raise ValueError("invalid timing case packet")
    truth = interaction(cases["height"])
    if not np.all(truth[:, 0] * truth[:, 1] < 0):
        raise ValueError("timing cases do not contain both signs")
    return cases


def interaction(height):
    effect = height[..., 0, 0] - height[..., 0, 1]
    return effect[:, ::2] - effect[:, 1::2]


def read_records(root, cases):
    """Read completed development records, verifying their checksums and eligibility."""
    root = Path(root)
    records, gates, identities = {}, {}, {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and ".failed." not in p.name):
        ledger = folder / "complete.sha256"
        if not ledger.is_file():
            raise ValueError(f"missing timing completion ledger: {folder.name}")
        files = {}
        for line in ledger.read_text().splitlines():
            sha, name = line.split(maxsplit=1)
            name = name.lstrip("*")
            path = folder / name
            if Path(name).name != name or not path.is_file() or digest(path) != sha:
                raise ValueError(f"invalid timing record checksum: {folder.name}")
            files[name] = sha
        if not {"result.json", "calibration.npz"} <= files.keys():
            raise ValueError(f"missing timing receipt or calibration: {folder.name}")
        info = json.loads((folder / "result.json").read_text())
        fit, gate = info["fit"], info["gate"]
        if (
            fit != folder.name
            or fit in gates
            or info["cases"] != CASE_SHA256
            or info["split"] != "development"
            or info["families"] != 120
            or "new" not in info["packets"]
            or fit not in EXPECTED | GATED
        ):
            raise ValueError("timing receipt identity mismatch")
        measures = [gate[k] for k in ("ordinary_r2", "successor_r2", "min_fixed")]
        fixed = gate["fixed"]
        if (
            set(fixed) != {"0.8", "0.86", "0.95", "0.995"}
            or not np.isfinite(measures).all()
            or min(v["contrast"] for v in fixed.values()) != gate["min_fixed"]
        ):
            raise ValueError("invalid timing calibration")
        eligible = min(measures) >= 0.5
        if eligible != gate["eligible"]:
            raise ValueError("timing eligibility mismatch")
        gates[fit] = gate
        identities[fit] = {
            key: info[key] for key in ("weights", "config", "head", "source", "script", "device")
        } | {"files": files}
        if not eligible:
            continue
        if "new.npz" not in files:
            raise ValueError(f"missing timing heights: {fit}")
        with np.load(folder / "new.npz", allow_pickle=False) as data:
            for key, value in cases.items():
                if not np.array_equal(data[f"case_{key}"], value):
                    raise ValueError(f"unmatched timing cases: {fit}")
            records[fit] = {k: data[k] for k in data.files if not k.startswith("case_")}
        for name, saved in info["scores"]["new"].items():
            if name not in records[fit]:
                raise ValueError(f"missing saved timing path: {fit} {name}")
            values = summarize(cases, records[fit][name])
            if (
                values is None
                or values["strict"] != saved["both"]
                or abs(values["rmse"] - saved["rmse"]) >= 1e-9
            ):
                raise ValueError(f"saved timing score mismatch: {fit} {name}")
    if not gates:
        raise ValueError("no completed timing records")
    return records, gates, identities


def summarize(cases, height, draws=None):
    truth = interaction(cases["height"])
    if height.shape != cases["height"].shape or not np.isfinite(height[:, :, 0]).all():
        return None
    guess = interaction(height)
    _, group = np.unique(cases["template"], return_inverse=True)
    correct = np.sign(guess) == np.sign(truth)
    strict = np.bincount(group, weights=correct.all(1), minlength=30) / 4
    square = (guess - truth) ** 2
    errors = np.stack(
        [
            np.bincount(group, weights=np.where(side, square, 0).sum(1), minlength=30) / 4
            for side in (truth > 0, truth < 0)
        ]
    )
    rmse = lambda x: np.sqrt(x.mean(axis=-1)).mean(axis=0)
    result = {
        "strict": int(correct.all(1).sum()),
        "rmse": float(rmse(errors)),
        "mean_positive": float(guess[truth > 0].mean()),
        "mean_negative": float(guess[truth < 0].mean()),
        "positive_correct": int(correct[truth > 0].sum()),
        "negative_correct": int(correct[truth < 0].sum()),
        "near_zero": int((np.abs(guess) <= 1 / 42).sum()),
    }
    result["below_zero_baseline"] = result["rmse"] < ZERO_RMSE
    if draws is not None:
        bootstrap = {"strict": strict[draws].mean(1), "rmse": rmse(errors[:, draws])}
        for key, values in bootstrap.items():
            result[f"{key}_ci"] = np.quantile(values, [0.025, 0.975]).tolist()
        return result, bootstrap
    return result


def analyze(cases, records, gates, identities):
    rng = np.random.default_rng(0)
    draws = rng.integers(30, size=(10000, 30))
    rows, bootstraps = [], {}
    for fit, paths in sorted(records.items()):
        for path, heights in sorted(paths.items()):
            scored = summarize(cases, heights, draws)
            if scored is not None:
                score, bootstraps[fit, path] = scored
                rows.append({"fit": fit, "path": path, **score})
    by_path = {(row["fit"], row["path"]): row for row in rows}
    comparisons = []
    pairs = [(f"noidm_{seed}", "original", f"motion_{seed}", "original") for seed in (2, 3)] + [
        (f"h_{seed}", IMAGE, f"h_{seed}", other)
        for other in (LATENT, ENDPOINT)
        for seed in (1, 2, 3)
    ]
    for first, first_path, second, second_path in pairs:
        row = {
            "first": first,
            "first_path": first_path,
            "second": second,
            "second_path": second_path,
        }
        a, b = by_path.get((first, first_path)), by_path.get((second, second_path))
        if a is None or b is None:
            comparisons.append({**row, "status": "withheld"})
            continue
        aboot, bboot = bootstraps[first, first_path], bootstraps[second, second_path]
        strict = aboot["strict"] - bboot["strict"]
        error = aboot["rmse"] - bboot["rmse"]
        comparisons.append(
            {
                **row,
                "status": "scored",
                "strict_difference": (a["strict"] - b["strict"]) / 120,
                "strict_ci": np.quantile(strict, [0.025, 0.975]).tolist(),
                "rmse_difference": a["rmse"] - b["rmse"],
                "rmse_ci": np.quantile(error, [0.025, 0.975]).tolist(),
            }
        )
    coverage = {
        fit: ("eligible" if gates[fit]["eligible"] else "failed gate")
        if fit in gates
        else "unavailable"
        for fit in sorted(EXPECTED | GATED)
    }
    return {
        "case_sha256": CASE_SHA256,
        "zero_interaction_rmse": ZERO_RMSE,
        "coverage": coverage,
        "replay_complete": all(
            coverage[fit] == "eligible"
            and (fit, IMAGE if fit.startswith(("h_", "p_")) else "original") in by_path
            for fit in EXPECTED
        )
        and all(row["status"] == "scored" for row in comparisons),
        "records": identities,
        "gates": gates,
        "rows": rows,
        "comparisons": comparisons,
    }


def write_tables(name, analysis, output):
    coverage = [
        {"fit": fit, "status": status, "required_for_replay": fit in EXPECTED}
        for fit, status in analysis["coverage"].items()
    ]
    write(Path(output) / f"{name}-coverage.csv", list(coverage[0]), coverage)
    rows = analysis["rows"]
    if rows:
        write(Path(output) / f"{name}.csv", list(rows[0]), rows)
    comparisons = analysis["comparisons"]
    if comparisons:
        columns = list(dict.fromkeys(key for row in comparisons for key in row))
        write(Path(output) / f"{name}-paired.csv", columns, comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("records", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cases = load_cases(args.cases)
    records, gates, identities = read_records(args.records, cases)
    result = analyze(cases, records, gates, identities)
    if any(
        (args.output / name).exists()
        for name in (
            "analysis.json",
            "action-timing.csv",
            "action-timing-paired.csv",
            "action-timing-coverage.csv",
        )
    ):
        raise ValueError("timing analysis output already exists")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "analysis.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    write_tables("action-timing", result, args.output)


if __name__ == "__main__":
    main()
