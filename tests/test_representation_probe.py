import numpy as np
import pytest
import torch

from insight.metrics.latents import Latents
from insight.metrics.representation_probe import representation_probe


def test_representation_probe_holds_out_episodes_and_reads_weak_linear_direction():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(24, 3, 3)).astype(np.float32)
    x[..., 2] *= 1e-5
    y = (x[..., 0] + 10000 * x[..., 2])[..., None]
    lat = Latents(
        z=torch.from_numpy(x),
        action=torch.zeros(24, 3, 1),
        valid=torch.ones(24, 3, dtype=torch.bool),
        target=torch.from_numpy(y),
        episode=torch.arange(24),
        train=torch.arange(24) < 18,
        target_names=["height"],
        target_angle=[False],
        target_group=["state"],
        provenance={"split_files": ["fit", "evaluation"]},
    )
    result = representation_probe(lat, max_train=30, validation_episodes=4, passes=2, batch_size=8)
    assert result["frames"]["fit"] == 30
    assert result["episodes"] == {"fit": 14, "validation": 4, "evaluation": 6}
    assert result["scores"]["height"]["linear_r2"] > 0.9999
    lat.provenance = None
    with pytest.raises(ValueError, match="episode identities"):
        representation_probe(lat, validation_episodes=4)


def test_residual_probe_reads_resolved_near_collinear_direction():
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(200, 4, 2)).astype(np.float32)
    x = np.stack((raw[..., 0], raw[..., 0] + 0.0001 * raw[..., 1]), axis=-1)
    lat = Latents(
        z=torch.from_numpy(x),
        action=torch.zeros(200, 4, 1),
        valid=torch.ones(200, 4, dtype=torch.bool),
        target=torch.from_numpy(raw[..., 1:2]),
        episode=torch.arange(200),
        train=torch.arange(200) < 160,
        target_names=["state"],
        target_angle=[False],
        target_group=["state"],
        provenance={"split_files": ["fit", "evaluation"]},
    )
    result = representation_probe(lat, validation_episodes=30, passes=30, batch_size=64)
    assert result["scores"]["state"]["residual_r2"] > 0.9
