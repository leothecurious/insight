import numpy as np

from insight.analysis.decision import family_diagnostics

# Worlds 0 and 3 are won by candidate A, worlds 1 and 2 by candidate B.
HITS = np.array([[0, 1], [1, 0], [1, 0], [0, 1]], dtype=bool)


def diagnose(m):
    """Diagnostics of families given by ``m = P(hit|B) - P(hit|A)`` per world."""
    m = np.asarray(m, dtype=float)
    risk = np.stack([np.zeros_like(m), m], axis=-1)
    return family_diagnostics(risk, np.broadcast_to(HITS, risk.shape))


def test_shared_offset_categories():
    """A flipped orientation or tolerance moves families between categories without any error."""
    families = [
        [0.3, -0.3, -0.3, 0.3],  # solved
        [0.7, 0.1, 0.1, 0.7],  # a constant offset of an ordered family
        [0.4, 0.4, 0.4, 0.4],  # one value everywhere
        [-0.3, 0.3, 0.3, -0.3],  # reversed
        [2e-6, 0.0, 0.0, 2e-6],  # gap of exactly 2 epsilon
        [3e-6, 0.0, 0.0, 3e-6],  # gap above 2 epsilon, two ties
        [0.5, -0.4, 0.1, -0.2],  # position and speed differ
    ]
    values = diagnose(families)
    assert values["solved"].tolist() == [1, 0, 0, 0, 0, 0, 0]
    assert values["recoverable"].tolist() == [0, 1, 0, 0, 0, 1, 0]
    assert values["unresolved"].tolist() == [0, 0, 1, 1, 1, 0, 1]
    np.testing.assert_allclose(values["shared_gap"][:4], [0.6, 0.6, 0.0, -0.6], atol=1e-12)
    assert values["response_position"].tolist()[:4] == [1, 1, 0, 0]
    assert values["switch_position"].tolist()[:4] == [1, 0, 0, 0]
    assert values["ties"][5] == 0.5
    assert [values[f"response_{factor}"][6] for factor in ("position", "speed")] == [1, 0.5]
    assert [values[f"switch_{factor}"][6] for factor in ("position", "speed")] == [0, 0.5]
    # Relabelling the two candidates changes nothing.
    m = np.asarray(families)
    risk = np.stack([np.zeros_like(m), m], axis=-1)
    swapped = family_diagnostics(risk[..., ::-1], np.broadcast_to(HITS[:, ::-1], risk.shape))
    for name, value in values.items():
        np.testing.assert_array_equal(swapped[name], value)
