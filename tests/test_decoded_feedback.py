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


def test_choice_bank_does_not_read_press_and_rejects_unauthorized_evaluation(tmp_path, monkeypatch):
    import pytest

    from insight.data import reversals as bank
    from insight.metrics.decoded_feedback import measure_decoded_feedback

    path = tmp_path / "bank.npz"
    np.savez(path, meta=np.array([1]), **{"decision_capped.split": [0], "press_capped.split": [1]})
    getitem = np.lib.npyio.NpzFile.__getitem__

    def guarded(archive, key):
        if key.startswith("press_"):
            raise AssertionError("press data was opened")
        return getitem(archive, key)

    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", guarded)
    selected = bank.load(path, sections=["decision_capped"])
    assert set(selected) == {"meta", "decision_capped.split"}
    assert bank.digest(selected)
    with pytest.raises(ValueError, match="explicit authorization"):
        measure_decoded_feedback(
            None,
            None,
            selected,
            None,
            None,
            None,
            split="evaluation",
            sections="choice",
            output=tmp_path / "out",
        )
    assert not (tmp_path / "out").exists()


def test_choice_rejects_invalid_authorization_and_sections(tmp_path):
    import pytest

    from insight.metrics.decoded_feedback import measure_decoded_feedback

    for options in (
        {"sections": "choice", "authorize_choice_evaluation": "false"},
        {"sections": "unknown"},
    ):
        with pytest.raises((TypeError, ValueError)):
            measure_decoded_feedback(
                None, None, {}, None, None, None, output=tmp_path / "out", **options
            )
    assert not (tmp_path / "out").exists()


def test_choice_cli_rejects_press_routes_before_setup(monkeypatch):
    import pytest
    from omegaconf import OmegaConf

    from scripts import measure

    def setup(*args):
        raise RuntimeError("setup reached")

    monkeypatch.setattr(measure, "checkpoint_dir", setup)
    base = {"decoded_feedback": {"sections": "choice", "split": "development"}}
    for extra in (
        {"reversals": {"bank": "test"}},
        {"lamp": {"bank": "test"}},
        {"decoded_feedback": {"sections": "choice", "split": "evaluation"}},
        {"decoded_feedback": {"sections": "choice", "split": "invalid"}},
        {
            "decoded_feedback": {
                "sections": "choice",
                "split": "evaluation",
                "authorize_choice_evaluation": "false",
            }
        },
        {"decoded_feedback": {"sections": "invalid", "split": "development"}},
    ):
        cfg = OmegaConf.merge(base, extra)
        with pytest.raises((ValueError, TypeError)):
            measure.run(cfg)
    for extra in ({}, {"decoded_feedback": {"sections": "joint"}, "reversals": {"bank": "test"}}):
        cfg = OmegaConf.merge({"paths": {"runs": "unused"}, "run": "unused"}, base, extra)
        with pytest.raises(RuntimeError, match="setup reached"):
            measure.run(cfg)
