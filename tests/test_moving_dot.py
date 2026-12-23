import pytest
import stable_envs as snv
from stable_envs.testing import conformance

import insight.envs  # noqa: F401


@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        ("MovingDot", {}),
        ("ThreeDots", {}),
        ("Dino", {"decoy": True, "ceiling": (0.75, 0.95), "lamp": "coupled", "cloud_scale": 1.5}),
    ],
)
def test_renderer_is_deterministic_batch_invariant_and_draws_all_fields(name, kwargs):
    with snv.make(name, num_envs=4, device="cpu", **kwargs) as env:
        assert conformance.check_batch_invariance(env)["max_abs_diff"] == 0
        assert conformance.check_determinism(env)["identical"]
        assert conformance.check_state_dims_matter(env)["dead_dims"] == []
