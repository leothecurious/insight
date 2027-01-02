import numpy as np
import torch

from insight.analysis.delayed_ground import screen
from insight.metrics.delayed_ground import half


def test_screen_uses_the_delayed_half_and_donor_response():
    original = np.zeros((4, 8, 3))
    donor = np.ones_like(original)
    result = screen(original, donor, original, original, donor, draws=200, seed=3)
    assert result["midpoint_improvement"]["mean"] == 0.25
    assert result["donor_response"]["mean"] == 1.0
    assert result["passes"]
    assert not screen(
        np.full_like(original, 0.5),
        np.full_like(original, 0.5),
        original,
        original,
        donor,
        draws=200,
    )["passes"]

    pixels = torch.zeros(1, 112, 112, 3)
    for panel in range(8):
        pixels[:, 104:, panel * 14 + 7 : panel * 14 + 14] = panel
    torch.testing.assert_close(
        half(pixels, 7), torch.arange(8).float()[None, :, None].expand(1, 8, 3)
    )


def test_spatial_error_is_scored_before_averaging():
    original = np.zeros((4, 8, 3))
    donor = np.ones_like(original)
    prediction = np.full_like(original, 0.25)
    result = screen(prediction, donor, original, original, donor, mse=np.full(4, 0.25), draws=200)
    assert result["midpoint_improvement"]["mean"] == 0
    assert not result["passes"]
