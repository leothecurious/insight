import numpy as np

from insight.metrics.lamp import scalars


def test_zero_prediction_is_retained_and_equal_references_are_unresolved():
    zero = np.zeros(2)
    lamp = np.array([1.0, 0.0])
    references = {"physical_off": zero, "lamp_wait": lamp}
    assert scalars(zero, references, 1)["score"] == -1
    assert scalars(lamp, references, 1)["score"] == 1
    result = scalars(zero, {"physical_off": zero, "lamp_wait": zero}, 1)
    assert result["score"] is None
    assert result["cosine"]["lamp_wait"] is None
