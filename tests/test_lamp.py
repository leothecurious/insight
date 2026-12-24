import numpy as np

from insight.metrics.lamp import scalars


def test_zero_prediction_is_retained_and_equal_references_are_unresolved():
    zero = np.zeros(2)
    lamp = np.array([1.0, 0.0])
    references = {"physical_off": zero, "lamp_wait": lamp}
    assert scalars(zero, references, 1)["score"] == -1
    assert scalars(lamp, references, 1)["score"] == 1
    result = scalars(zero, {"physical_off": zero, "lamp_wait": zero}, 1)
    assert result["score"] is None
    assert result["cosine"]["lamp_wait"] is None


def test_fresh_lamp_preserves_preceding_command_at_shifted_windows():
    from insight.envs import dino
    from insight.metrics.reversals import fresh_press_embeddings

    class Capture:
        def rollout(self, ctx, own, candidates):
            self.ctx, self.own, self.candidates = ctx.numpy(), own, candidates
            return np.zeros((len(ctx), 2, 4, 1))

    roller = Capture()
    part = {
        "height": np.zeros((1, 1, 4, 2)),
        "step": np.array([[1, 2, 3, 4]]),
        "donor": np.zeros((1, 8), dtype=np.uint8),
        "ctx_actions": np.array([[1, 0]], dtype=np.uint8),
        "base": np.array(
            [[[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]]], dtype=np.uint8
        ),
        "fresh": np.zeros((1, 1, 4, 3, 14), dtype=np.float32),
        "fresh_actions": np.array([[[1, 0], [0, 0], [0, 0], [0, 1]]], dtype=np.uint8),
    }
    fresh_press_embeddings(roller, part, "coupled", preserve_first_lamp=True)
    np.testing.assert_array_equal(
        roller.ctx[:, :, dino.LAMP], [[0, 1, 0], [1, 0, 0], [0, 0, 0], [1, 0, 1]]
    )
    np.testing.assert_array_equal(roller.candidates[:, :, 0], [[1, 0]] * 4)
