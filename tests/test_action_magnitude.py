"""A failed real-frame gate must not release a graded forecast."""

import numpy as np
import pytest

from insight.analysis.action_magnitude import analyze


def test_failed_real_gate_withholds_forecast(tmp_path):
    truth = np.zeros((110, 4, 2, 4))
    truth[:, 2, 0, 3] = 0.2
    intact = np.arange(110) < 87
    path = tmp_path / "graded.npz"
    np.savez(path, episodes=np.arange(110), intact=intact, truth=truth, real=np.zeros_like(truth))
    records = {"lewm": {1: {"final": {"artifacts": {"graded": path}}}}}
    rows = analyze(records=records)["rows"]
    assert all(not row["eligible"] and "forecast" not in row for row in rows)
    np.savez(
        path,
        episodes=np.arange(110),
        intact=intact,
        truth=truth,
        real=np.zeros_like(truth),
        forecast=truth,
    )
    with pytest.raises(ValueError, match="forecast availability"):
        analyze(records=records)


def test_graded_contrast_keeps_press_and_wait_separate(tmp_path):
    truth = np.zeros((110, 4, 2, 4))
    truth[:, 2, 0, 3] = 0.2
    truth[:, 2, 1, 3] = 0.1
    forecast = truth.copy()
    forecast[:, 2, 0, 3] = 0.3
    path = tmp_path / "graded.npz"
    np.savez(
        path,
        episodes=np.arange(110),
        intact=np.arange(110) < 87,
        truth=truth,
        real=truth,
        forecast=forecast,
    )
    records = {"motion": {1: {"final": {"artifacts": {"graded": path}}}}}
    row = next(
        r
        for r in analyze(records=records)["rows"]
        if r["cohort"] == "registered" and r["lower_cap"] == 0.86 and r["step"] == 4
    )
    assert row["eligible"]
    assert row["truth"] == pytest.approx(0.1)
    assert row["forecast"] == pytest.approx(0.2)
    assert row["forecast_rmse"] == pytest.approx(0.1)
    assert row["forecast_press_shift"] == pytest.approx(0.3)
    assert row["forecast_wait_shift"] == pytest.approx(0.1)
