"""The real-frame gates must not leak between outcomes or horizons."""

import numpy as np

from insight.metrics.door_scoring import summarize


def test_calibration_gates_are_independent():
    def route(paired):
        return {
            "strict_paired": np.full(3, paired),
            "ties": np.zeros((6, 2, 2), dtype=bool),
            "distances": np.zeros((6, 2, 2)),
            "response": np.zeros(6),
        }

    def effect():
        return {"interaction": np.ones((6, 2, 2)), "passage": np.zeros((6, 2, 2, 2, 2), dtype=bool)}

    truth, real, fresh, auto = (effect() for _ in range(4))
    real["passage"][0, 0, 0, 0, 1] = True
    real["interaction"][..., 0] = 1.5
    out = {
        "routes": {
            "truth": route(True),
            "door_blind": route(False),
            "real": route(False),
            "forecast": route(True),
        },
        "bank": {
            "family": np.repeat(np.arange(3), 2),
            "winner": np.zeros((6, 2)),
            "doors": [70, 150],
        },
        "effects": {"truth": truth, "real": real, "fresh": fresh, "autonomous": auto},
        "held_rmse_xy": np.zeros(2),
        "real_endpoint_rmse_xy": np.zeros(2),
        "away": {k: np.zeros((2, 2, 2, 2)) for k in ("truth", "real", "forecast")},
    }
    score = summarize(out)
    assert not score["decision"]["eligible"]
    assert score["passage"][5]["eligible"] and not score["passage"][10]["eligible"]
    assert not score["displacement"][5]["eligible"] and score["displacement"][10]["eligible"]
