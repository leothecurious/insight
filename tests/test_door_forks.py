"""Paired door forks must not silently lose alignment or simulator reversals."""

import numpy as np

from insight.metrics.door_forks import away_control, development_bank, effect_cases, rank_positions


def test_matched_forks_reverse_strictly_and_align_effects():
    bank = development_bank()
    _, choices = rank_positions(bank["paths"][:, :, :, -1], bank["goal"])
    np.testing.assert_array_equal(choices, bank["winner"])
    assert np.all(choices[:, 0] != choices[:, 1])
    np.testing.assert_array_equal(bank["family"], [0, 0, 1, 1, 2, 2])
    np.testing.assert_array_equal(bank["commands"][::2, ::-1], bank["commands"][1::2])
    np.testing.assert_array_equal(bank["history"][:, 0], bank["history"][:, 1])
    cases = effect_cases(bank)
    np.testing.assert_array_equal(cases["context"][:, 0], cases["context"][:, 1])
    real = cases["outcomes"]
    # An advance clears the wall only in the matching doorway; waiting never crosses.
    cleared = (real[..., 0, -1, 0] >= 124).sum(axis=1)
    assert np.all(cleared <= 1) and np.any(cleared == 1) and np.any(cleared == 0)
    assert np.all(real[..., 1, :, 0] < 100)
    away = away_control()
    np.testing.assert_array_equal(away[0], away[1])
