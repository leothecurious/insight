import numpy as np
import torch

from insight.metrics.reversals import decoded_feedback_rollout


class _Roller:
    def pixels(self, rows):
        values = rows[..., :1, None, None].float()
        return values.expand(rows.shape[0], rows.shape[1], 3, 2, 2)

    def actions(self, actions):
        return torch.as_tensor(actions, dtype=torch.float32)[..., None]

    def encode(self, rows):
        return np.asarray(rows[..., :1]).repeat(4, axis=-1).astype(np.float32)

    def rollout(self, context, own, candidates):
        initial = self.encode(context)[:, None].repeat(candidates.shape[1], axis=1)
        future = np.zeros(
            (len(context), candidates.shape[1], candidates.shape[2], 4), dtype=np.float32
        )
        return np.concatenate([initial, future], axis=2)


class _Model:
    def rollout(self, info, actions):
        b, s = actions.shape[:2]
        value = info["pixels"][:, :, -1, 0, 0, 0] + actions[..., 0, 0]
        return {"predicted_emb": value[..., None, None].expand(b, s, 4, 4).clone()}


class _Decoder:
    def __call__(self, latents):
        return latents[:, :1, None, None].expand(len(latents), 3, 2, 2)


def test_decoded_feedback_preserves_rollout_alignment():
    context = torch.zeros(2, 3, 14)
    context[0, :, 0] = 1
    context[1, :, 0] = 2
    own = np.zeros((2, 2), dtype=np.float32)
    candidates = torch.zeros(2, 3, 5, dtype=torch.long)
    candidates[0, 1, 1:] = 1
    candidates[0, 2, 2:] = 1
    native, feedback, images = decoded_feedback_rollout(
        _Model(), _Decoder(), _Roller(), context, own, candidates
    )

    assert native.shape == (2, 3, 8, 4)
    assert feedback.shape == native.shape
    assert images.shape == (2, 3, 5, 3, 2, 2)
    assert np.array_equal(feedback[:, :, :3], native[:, :, :3])

    swapped = candidates[:, [2, 0, 1]]
    _, swapped_feedback, _ = decoded_feedback_rollout(
        _Model(), _Decoder(), _Roller(), context, own, swapped
    )
    assert np.allclose(swapped_feedback, feedback[:, [2, 0, 1]])
