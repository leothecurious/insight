import numpy as np
import pytest
import torch
from stable_worldmodel.wm.lewm import LeWM

from insight.metrics.decoded_feedback import decoded_feedback_rollout
from insight.metrics.feedback_correction import corrected_rollout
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


def test_correction_changes_only_the_selected_prediction():
    model, roller = _model_and_roller()
    decoder = _OffsetDecoder()
    context = torch.zeros(1, 3, 14)
    context[0, :, 0] = torch.tensor([1.0, 2.0, 3.0])
    own = np.array([[0.1, 0.2]], dtype=np.float32)
    plans = torch.tensor([[[0.3, 0.4, 0.5, 0.6, 0.7]]])
    native, feedback, _ = decoded_feedback_rollout(model, decoder, roller, context, own, plans)
    run = lambda correct: corrected_rollout(model, decoder, roller, context, own, plans, correct)

    np.testing.assert_allclose(run([False] * 5)[0], native[:, :, 3:], rtol=1e-6)
    np.testing.assert_allclose(run([True] * 5)[0], feedback[:, :, 3:], rtol=1e-6)
    predicted, entering = run([False, True, False, False, False])
    change = (predicted - native[:, :, 3:])[0, 0, :, 0]
    # The corrected state is offset by 0.5. Each later prediction sums the last three states.
    np.testing.assert_allclose(change, [0, 0, 0.5, 1.0, 2.0], atol=1e-5)
    np.testing.assert_allclose((entering - predicted)[0, 0, :, 0], [0, 0.5, 0, 0, 0], atol=1e-5)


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


@pytest.mark.parametrize("lamp,bits", [("coupled", [0, 1]), ("replay", [0, 0])])
def test_exported_decision_image_uses_endpoint_lamp(tmp_path, lamp, bits):
    from pathlib import Path

    import stable_pretraining as spt
    from omegaconf import OmegaConf
    from stable_pretraining.data import dataset_stats, gpu_transforms

    from insight.data import reversals as bank
    from insight.data.frames import Frames
    from insight.envs import dino
    from insight.metrics.decoded_feedback import _render, measure_decoded_feedback

    class Decoder(torch.nn.Module):
        def forward(self, latent):
            return latent[:, :1, None, None].expand(-1, 3, 112, 112)

    data = bank.build(
        seed=7, horizon=14, per_template=1, per_press=1, timings=2, stress=0, capped=(True,)
    )
    keep = (data["decision_capped.split"] == 0) & (data["decision_capped.kind"] == 0)
    index = int(np.flatnonzero(keep)[0])
    endpoint = int(data["decision_capped.endpoint"][index])
    data["decision_capped.schedules"][index, :, endpoint - 1] = [0, 1]
    data["decision_capped.donor"][index, endpoint + 1] = 0
    data = {k: v for k, v in data.items() if k == "meta" or k.startswith("decision_capped.")}
    config = OmegaConf.load(Path(__file__).parents[1] / "configs/data/dino.yaml")
    config.frames.size = bank.SIZE
    ids = OmegaConf.to_container(config.ids)
    spec = OmegaConf.to_container(config.frames, resolve=True)
    transform = spt.data.GPUCompose(
        [
            Frames(spec, ids),
            gpu_transforms.GPUNormalize(**dataset_stats.ImageNet, source="pixels", target="pixels"),
        ],
        compile=False,
    )
    model, _ = _model_and_roller()
    normalize = lambda batch: {"action": batch["action"].float()}
    result = measure_decoded_feedback(
        model,
        Decoder(),
        data,
        transform,
        normalize,
        ids,
        sections="choice",
        families=1,
        device="cpu",
        batch_size=8,
        output=tmp_path / "export",
        lamp=lamp,
    )
    record = result["records"][0]
    assert record["index"] == index
    expected = torch.as_tensor(data["decision_capped.end"][index]).clone()
    expected[:, :, dino.LAMP] = torch.tensor(bits)
    roller = Roller(model, transform, normalize, ids, "cpu", 8).for_condition(lamp)
    with np.load(tmp_path / "export" / record["artifact"], allow_pickle=False) as artifact:
        np.testing.assert_allclose(artifact["actual_selected"], _render(roller, expected))
