"""Independent 0/1 action policy, the jumps of the MotionJEPA Dino release (``torch.randint(0, 2)``)."""

import torch


class Bernoulli:
    """Open-loop sequences of independent actions that are 1 with probability ``p`` and 0 otherwise."""

    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, n, steps, max_step, rng):
        """``(n, steps, 1)`` float32 actions from the numpy generator ``rng``."""
        return torch.from_numpy((rng.random((n, steps, 1)) < self.p).astype("float32"))
