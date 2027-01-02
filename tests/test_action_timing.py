"""Timing comparisons must retain template pairing and case alignment."""

import json

import numpy as np
import pytest

from insight.analysis.action_timing import (
    CASE_SHA256,
    ENDPOINT,
    EXPECTED,
    IMAGE,
    LATENT,
    analyze,
    read_records,
)
from insight.provenance import digest


def test_timing_rejects_reordered_cases_and_pairs_templates(tmp_path):
    cases = {
        "family": np.arange(120),
        "template": np.repeat(np.arange(30), 4),
        "step": np.ones((120, 3)),
        "ceilings": np.tile([0.8, 0.9, 0.8, 0.9], (120, 1)),
        "height": np.zeros((120, 4, 3, 2)),
    }
    cases["height"][:, 0, 0, 0] = 1
    cases["height"][:, 3, 0, 0] = 1
    perfect = cases["height"].copy()
    prefix = perfect.copy()
    prefix[:, :, 1:] = np.nan
    zero = np.zeros_like(perfect)
    result = analyze(
        cases,
        {"noidm_2": {"original": perfect, "prefix_8": prefix}, "motion_2": {"original": zero}},
        {},
        {},
    )
    assert next(row for row in result["rows"] if row["path"] == "prefix_8")["strict"] == 120
    pair = result["comparisons"][0]
    assert pair["strict_difference"] == 1
    assert pair["strict_ci"] == [1, 1]
    assert pair["rmse_difference"] == -1
    assert pair["rmse_ci"] == [-1, -1]
    assert not result["replay_complete"]
    assert result["coverage"]["action_1"] == "unavailable"
    assert (
        next(row for row in result["rows"] if row["fit"] == "motion_2")["below_zero_baseline"]
        is False
    )

    folder = tmp_path / "noidm_2"
    folder.mkdir()
    np.savez(folder / "new.npz", original=perfect, **{f"case_{k}": v for k, v in cases.items()})
    np.savez(folder / "calibration.npz", value=np.array([1]))
    receipt = {
        "fit": folder.name,
        "cases": CASE_SHA256,
        "split": "development",
        "families": 120,
        "packets": ["new"],
        **{key: "test" for key in ("weights", "config", "head", "source", "script", "device")},
        "gate": {
            "ordinary_r2": 1,
            "successor_r2": 1,
            "min_fixed": 1,
            "eligible": True,
            "fixed": {key: {"contrast": 1} for key in ("0.8", "0.86", "0.95", "0.995")},
        },
        "scores": {"new": {"original": {"both": 120, "rmse": 0}}},
    }
    (folder / "result.json").write_text(json.dumps(receipt))

    def ledger():
        (folder / "complete.sha256").write_text(
            "".join(
                f"{digest(folder / n)}  {n}\n"
                for n in ("result.json", "new.npz", "calibration.npz")
            )
        )

    ledger()
    read_records(tmp_path, cases)
    receipt["gate"]["ordinary_r2"] = 0.1
    receipt["gate"]["eligible"] = False
    (folder / "result.json").write_text(json.dumps(receipt))
    ledger()
    records, gates, identities = read_records(tmp_path, cases)
    coverage = analyze(cases, records, gates, identities)["coverage"]
    assert coverage["noidm_2"] == "failed gate"
    assert coverage["action_1"] == "unavailable"
    receipt["gate"]["ordinary_r2"] = 1
    receipt["gate"]["eligible"] = True
    receipt["packets"] = ["old"]
    (folder / "result.json").write_text(json.dumps(receipt))
    ledger()
    with pytest.raises(ValueError, match="identity mismatch"):
        read_records(tmp_path, cases)
    receipt["packets"] = ["new"]
    (folder / "result.json").write_text(json.dumps(receipt))
    (folder / "complete.sha256").write_text(
        "".join(f"{digest(folder / n)}  {n}\n" for n in ("result.json", "new.npz"))
    )
    with pytest.raises(ValueError, match="receipt or calibration"):
        read_records(tmp_path, cases)
    np.savez(
        folder / "new.npz",
        original=perfect,
        **{f"case_{k}": np.roll(v, 1, axis=0) if k == "family" else v for k, v in cases.items()},
    )
    ledger()
    with pytest.raises(ValueError, match="unmatched timing cases"):
        read_records(tmp_path, cases)


def test_paired_intervals_resample_shared_heterogeneous_templates():
    cases = {"template": np.repeat(np.arange(30), 4), "height": np.zeros((120, 4, 3, 2))}
    cases["height"][:, 0, 0, 0] = 1
    cases["height"][:, 3, 0, 0] = 1
    a, b = np.zeros_like(cases["height"]), np.zeros_like(cases["height"])
    a[:40] = cases["height"][:40]
    b[:20] = cases["height"][:20]
    result = analyze(cases, {"noidm_2": {"original": a}, "motion_2": {"original": b}}, {}, {})
    pair = result["comparisons"][0]
    assert pair["strict_difference"] == pytest.approx(1 / 6)
    np.testing.assert_allclose(pair["strict_ci"], [1 / 30, 9 / 30])


def test_complete_replay_requires_scored_fits_and_pairs():
    cases = {"template": np.repeat(np.arange(30), 4), "height": np.zeros((120, 4, 3, 2))}
    cases["height"][:, 0, 0, 0] = 1
    cases["height"][:, 3, 0, 0] = 1
    heights = cases["height"]
    records = {
        fit: {IMAGE if fit.startswith(("h_", "p_")) else "original": heights} for fit in EXPECTED
    }
    for seed in (1, 2, 3):
        records[f"h_{seed}"].update({LATENT: heights, ENDPOINT: heights})
    gates = {fit: {"eligible": True} for fit in EXPECTED}
    assert analyze(cases, records, gates, {})["replay_complete"]
    gates["action_1"]["eligible"] = False
    assert not analyze(cases, records, gates, {})["replay_complete"]
    gates["action_1"]["eligible"] = True
    del records["action_1"]["original"]
    assert not analyze(cases, records, gates, {})["replay_complete"]
    records["action_1"]["original"] = heights
    del records["h_1"][LATENT]
    assert not analyze(cases, records, gates, {})["replay_complete"]
