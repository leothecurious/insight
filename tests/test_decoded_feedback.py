import numpy as np
import torch

from insight.metrics.reversals import decoded_feedback_rollout


class _Roller:
    def pixels(self, rows):
        return torch.zeros(rows.shape[0], rows.shape[1], 3, 2, 2)

    def actions(self, actions):
        return torch.as_tensor(actions, dtype=torch.float32)[..., None]

    def encode(self, rows):
        return np.zeros((*rows.shape[:-1], 4), dtype=np.float32)

    def rollout(self, context, own, candidates):
        return np.zeros((len(context), candidates.shape[1], 3 + candidates.shape[2], 4), dtype=np.float32)


class _Model:
    def rollout(self, info, actions):
        b, s = actions.shape[:2]
        return {"predicted_emb": torch.zeros(b, s, 4, 4)}


class _Decoder:
    def __call__(self, latents):
        return torch.zeros(len(latents), 3, 2, 2)


def test_decoded_feedback_preserves_rollout_alignment():
    context = torch.zeros(2, 3, 14)
    own = np.zeros((2, 2), dtype=np.float32)
    candidates = torch.zeros(2, 3, 5, dtype=torch.long)
    native, feedback, images = decoded_feedback_rollout(
        _Model(), _Decoder(), _Roller(), context, own, candidates
    )

    assert native.shape == (2, 3, 8, 4)
    assert feedback.shape == native.shape
    assert images.shape == (2, 3, 5, 3, 2, 2)
