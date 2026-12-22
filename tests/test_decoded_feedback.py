import numpy as np
import torch
from stable_worldmodel.wm.lewm import LeWM

from insight.metrics.reversals import Roller, decoded_feedback_rollout


class _PixelEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def forward(self, pixels, interpolate_pos_encoding):
        return type("Output", (), {"last_hidden_state": pixels[:, None, :1, 0, 0]})()


class _Translate(torch.nn.Module):
    num_frames = 1

    def forward(self, emb, act_emb):
        return emb + act_emb


class _Frames:
    def to(self, device):
        return self

    def __call__(self, batch):
        value = batch["state"][..., 0, None, None, None].float()
        return {"pixels": value.expand(*value.shape[:-3], 3, 2, 2)}


def _model_and_roller():
    model = LeWM(_PixelEncoder(), _Translate(), torch.nn.Identity())
    roller = Roller(
        model, _Frames(), lambda batch: {"action": batch["action"].float()}, {}, "cpu", 16
    )
    return model, roller


class _Decoder(torch.nn.Module):
    def forward(self, latents):
        return latents[:, :1, None, None].expand(len(latents), 3, 2, 2)


def test_decoded_feedback_uses_independent_real_lewm_rollouts():
    model, roller = _model_and_roller()
    decoder = _Decoder()
    context = torch.zeros(2, 3, 14)
    context[:, :, 0] = torch.tensor([[2.0], [4.0]])
    own = np.zeros((2, 2), dtype=np.float32)
    candidates = torch.tensor([[[1, 0, 0], [0, 0, 0]], [[0, 1, 0], [0, 0, 0]]], dtype=torch.long)

    native, feedback, images = decoded_feedback_rollout(
        model, decoder, roller, context, own, candidates
    )
    np.testing.assert_allclose(native[:, :, :3], feedback[:, :, :3])
    np.testing.assert_allclose(native[:, 0, 3:, 0], [[3, 3, 3], [4, 5, 5]])
    np.testing.assert_allclose(feedback[:, :, 3:, 0], native[:, :, 3:, 0])
    np.testing.assert_allclose(images[:, :, :, 0, 0, 0], feedback[:, :, 3:, 0])

    swapped = candidates[:, [1, 0]]
    _, swapped_feedback, _ = decoded_feedback_rollout(model, decoder, roller, context, own, swapped)
    np.testing.assert_allclose(swapped_feedback, feedback[:, [1, 0]])
    assert not np.array_equal(feedback[0, 0, 4], feedback[0, 1, 4])
