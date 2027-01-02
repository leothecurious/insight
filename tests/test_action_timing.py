"""Protect signed interaction scoring against zero effects."""

import numpy as np

from insight.metrics.action_timing import summarize


def test_strict_sign_and_balanced_error():
    truth = np.zeros((2, 4, 3, 2))
    truth[:, :, 0, 0] = [2, 1, 1, 2]
    forecast = truth.copy()
    forecast[1] = 0
    result = summarize({"height": truth}, forecast)
    assert result["both"] == 1
    np.testing.assert_allclose(result["rmse"], np.sqrt(0.5))
