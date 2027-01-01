"""Timing comparisons must retain template pairing and case alignment."""

import json

import numpy as np
import pytest

from insight.analysis.action_timing import CASE_SHA256, analyze, read_records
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

    folder = tmp_path / "noidm_2"
    folder.mkdir()
    np.savez(folder / "new.npz", original=perfect, **{f"case_{k}": v for k, v in cases.items()})
    receipt = {
        "fit": folder.name,
        "cases": CASE_SHA256,
        "split": "development",
        "families": 120,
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
            "".join(f"{digest(folder / n)}  {n}\n" for n in ("result.json", "new.npz"))
        )

    ledger()
    read_records(tmp_path, cases)
    np.savez(
        folder / "new.npz",
        original=perfect,
        **{f"case_{k}": np.roll(v, 1, axis=0) if k == "family" else v for k, v in cases.items()},
    )
    ledger()
    with pytest.raises(ValueError, match="unmatched timing cases"):
        read_records(tmp_path, cases)
