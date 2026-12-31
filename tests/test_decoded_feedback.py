import numpy as np
import torch
from stable_worldmodel.wm.lewm import LeWM

from insight.metrics.decoded_feedback import decoded_feedback_rollout
from insight.metrics.reversals import Roller


class _PixelEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def forward(self, pixels, interpolate_pos_encoding):
        return type("Output", (), {"last_hidden_state": pixels[:, None, :1, 0, 0]})()


class _SumPredictor(torch.nn.Module):
    num_frames = 3

    def forward(self, emb, act_emb):
        summed = (emb + act_emb).sum(dim=1, keepdim=True)
        return summed.expand(-1, emb.shape[1], -1)


class _Frames:
    def to(self, device):
        return self

    def __call__(self, batch):
        value = batch["state"][..., 0, None, None, None].float()
        return {"pixels": value.expand(*value.shape[:-3], 3, 2, 2)}


def _model_and_roller():
    model = LeWM(_PixelEncoder(), _SumPredictor(), torch.nn.Identity())
    roller = Roller(
        model, _Frames(), lambda batch: {"action": batch["action"].float()}, {}, "cpu", 16
    )
    return model, roller


class _OffsetDecoder(torch.nn.Module):
    def forward(self, latents):
        value = latents[:, :1] + 0.5
        return value[:, :, None, None].expand(len(latents), 3, 2, 2)


def test_decoded_feedback_is_sensitive_to_history_and_reencoding():
    model, roller = _model_and_roller()
    decoder = _OffsetDecoder()
    context = torch.zeros(1, 3, 14)
    context[0, :, 0] = torch.tensor([1.0, 2.0, 3.0])
    own = np.array([[0.1, 0.2]], dtype=np.float32)
    candidates = torch.tensor([[[0.3, 0.4], [0.5, 0.6]]])

    native, feedback, images = decoded_feedback_rollout(
        model, decoder, roller, context, own, candidates
    )
    # Native: sum of the last three frame/action pairs, then repeat with the new frame.
    np.testing.assert_allclose(native[0, 0, 3:, 0], [6.6, 12.5])
    np.testing.assert_allclose(native[0, 1, 3:, 0], [6.8, 13.1])
    # Feedback re-encodes image = latent + 0.5, so the second prediction is offset by 0.5.
    np.testing.assert_allclose(feedback[0, 0, 3:, 0], [6.6, 13.0])
    np.testing.assert_allclose(feedback[0, 1, 3:, 0], [6.8, 13.6])
    np.testing.assert_allclose(images[0, :, :, 0, 0, 0], feedback[0, :, 3:, 0] + 0.5)
    np.testing.assert_allclose(native[:, :, :3], feedback[:, :, :3])

    changed_own = own + np.array([[0.1, 0.0]], dtype=np.float32)
    changed = decoded_feedback_rollout(model, decoder, roller, context, changed_own, candidates)[1]
    assert not np.array_equal(changed, feedback)

    swapped = candidates[:, [1, 0]]
    swapped_feedback = decoded_feedback_rollout(model, decoder, roller, context, own, swapped)[1]
    np.testing.assert_allclose(swapped_feedback, feedback[:, [1, 0]])


def test_choice_export_does_not_read_or_hash_press(tmp_path):
    from insight.data import reversals as bank
    from scripts.measure import load_decoded_feedback_bank

    path = tmp_path / "bank.npz"
    decision = np.array([1, 2])
    np.savez(
        path,
        meta=np.array([1]),
        **{"decision_capped.split": decision, "press_capped.split": np.array([object()])},
    )
    selected, provenance = load_decoded_feedback_bank(path, "choice")
    assert set(selected) == {"meta", "decision_capped.split"}
    assert provenance == {}
    assert bank.digest(selected) == bank.digest(
        {"meta": np.array([1]), "decision_capped.split": decision}
    )


def test_fresh_history_retains_preceding_lamp():
    from insight.envs import dino
    from insight.metrics.reversals import fresh_press_context

    part = {
        "height": np.zeros((1, 1, 3, 2)),
        "fresh": np.zeros((1, 1, 3, 3, 14), dtype=np.float32),
        "fresh_actions": np.zeros((1, 3, 2)),
        "ctx_actions": np.array([[1, 0]]),
        "base": np.zeros((1, 3, 4)),
        "donor": np.array([[0, 1, 1, 0, 1, 0]]),
        "step": np.array([[1, 2, 3]]),
    }
    coupled, _ = fresh_press_context(part, "coupled")
    replay, _ = fresh_press_context(part, "replay")
    np.testing.assert_array_equal(coupled[:, 0, dino.LAMP], [0, 1, 0])
    np.testing.assert_array_equal(replay[:, 0, dino.LAMP], [0, 0, 1])
    np.testing.assert_array_equal(replay[:, 1:, dino.LAMP], [[0, 1], [1, 1], [1, 0]])


def test_decision_endpoint_lamp_uses_last_command():
    from insight.envs import dino
    from insight.metrics.reversals import displayed_decision_rows

    part = {
        "endpoint": np.array([2]),
        "schedules": np.array([[[1, 0], [0, 1]]]),
        "donor": np.array([[0, 0, 1, 0]]),
        "end": np.zeros((1, 4, 2, 14)),
    }
    coupled = displayed_decision_rows(part, "coupled")[0, :, :, dino.LAMP]
    replay = displayed_decision_rows(part, "replay")[0, :, :, dino.LAMP]
    np.testing.assert_array_equal(coupled, np.tile([0, 1], (4, 1)))
    np.testing.assert_array_equal(replay, np.zeros((4, 2)))
