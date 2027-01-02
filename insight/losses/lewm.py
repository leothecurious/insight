"""LeWM from stable-worldmodel and flat SIGReg from motion-jepa lewm_sigreg_flattened/jepa.py."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

import torch
from einops import rearrange
from torch.utils.checkpoint import checkpoint

from insight.losses.common import log_step, observed_predictions, sigreg_embeddings

if TYPE_CHECKING:
    from stable_pretraining import Module


def _lewm_terms(
    self: Module,
    batch: dict[str, Any],
    *,
    history_size: int,
    num_preds: int,
    sigreg_weight: float,
    detach_target: bool = False,
    sigreg_flat: bool = False,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    """LeWM's loss terms on a window of ``history_size + num_preds`` frames.

    Returns the encode output with ``pred_loss``, ``sigreg_loss`` and ``loss``, the embeddings ``(B, T, D)``
    and the predictions ``(B, history_size, D)``, where prediction ``t`` is scored against frame
    ``t + num_preds``.
    """
    output, emb, pred_emb = observed_predictions(
        self.model, batch, history_size, num_preds, detach_target=detach_target
    )
    output["sigreg_loss"] = self.sigreg(sigreg_embeddings(emb, sigreg_flat))
    output["loss"] = output["pred_loss"] + sigreg_weight * output["sigreg_loss"]
    return output, emb, pred_emb


def lewm(
    self: Module,
    batch: dict[str, Any],
    stage: str,
    *,
    history_size: int,
    num_preds: int,
    sigreg_weight: float,
    sigreg_flat: bool = False,
) -> dict[str, Any]:
    """Predict the next embeddings from ``history_size`` frames and regularise the embeddings with SIGReg."""
    output, emb, _ = _lewm_terms(
        self,
        batch,
        history_size=history_size,
        num_preds=num_preds,
        sigreg_weight=sigreg_weight,
        sigreg_flat=sigreg_flat,
    )
    return log_step(self, stage, output, emb)


def _sequence_predictions(
    self: Module,
    batch: dict[str, Any],
    stage: str,
    *,
    history_size: int,
    num_preds: int,
    rollout: bool,
    reset_schedule: list[list[float]] | None,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    """Embed the window and predict the embedding of every frame but the first.

    Returns the encode output, the embeddings ``(B, T, D)`` and the predictions ``(B, T - 1, D)`` of
    frames 1 to ``num_preds``, in action order.
    """
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)
    output = self.model.encode(batch)
    emb = output["emb"]
    if emb.shape[1] != 1 + num_preds:
        raise ValueError("the window holds the first frame and one frame per prediction")
    k = num_preds
    if reset_schedule is not None:
        starts, every = zip(*reset_schedule, strict=True)
        if (
            not rollout
            or history_size != 1
            or starts[0] != 0
            or list(starts) != sorted(starts)
            or any(step != int(step) or step < 1 or num_preds % step for step in every)
        ):
            raise ValueError(
                "reset_schedule needs a rollout from a history of 1 frame, increasing fractions from 0, "
                "and a k in every pair that divides num_preds"
            )
        progress = self.trainer.global_step / max(1, self.trainer.estimated_stepping_batches)
        k = next(int(step) for start, step in reversed(reset_schedule) if progress >= start)
        if stage == "fit":
            self.log("train/reset_every", float(k), on_step=True)
    if rollout:
        b = emb.shape[0]
        # Each chunk of k transitions is rolled out from the observed embedding of its first frame. Passing
        # that embedding keeps the encoder in the graph; rollout detaches one it encodes itself.
        info = {
            "pixels": rearrange(batch["pixels"][:, :num_preds:k], "b n ... -> (b n) 1 1 ..."),
            "emb": rearrange(emb[:, :num_preds:k], "b n d -> (b n) 1 1 d"),
        }
        # The last action leaves the window.
        actions = rearrange(batch["action"][:, :-1], "b (n k) a -> (b n) 1 k a", k=k)
        pred_emb = self.model.rollout(info, actions, history_size=history_size)
        pred_emb = rearrange(pred_emb["predicted_emb"][:, 0, 1:], "(b n) k d -> b (n k) d", b=b)
    else:
        if history_size != 1:
            raise ValueError("the observed-frame loss predicts from one frame")
        b = emb.shape[0]
        # Each transition becomes its own one-frame context, so no prediction sees earlier frames.
        pred_emb = rearrange(
            self.model.predict(
                rearrange(emb[:, :-1], "b t d -> (b t) 1 d"),
                rearrange(output["act_emb"][:, :-1], "b t d -> (b t) 1 d"),
            ),
            "(b t) 1 d -> b t d",
            b=b,
        )
    return output, emb, pred_emb


def lewm_sequence(
    self: Module,
    batch: dict[str, Any],
    stage: str,
    *,
    history_size: int,
    num_preds: int,
    sigreg_weight: float,
    rollout: bool,
    reset_schedule: list[list[float]] | None = None,
) -> dict[str, Any]:
    """LeWM's loss over every transition of a window, from its own rollout or from the observed frames.

    With ``rollout``, the predictor is unrolled on its own predictions from the first frame's embedding over
    the window's actions, as in the reconstruction baseline, and each prediction is compared with the
    embedding of its frame, so the error of the last step reaches the first prediction and the encoder.
    Without it, each frame's embedding predicts the next one from a context of one frame, which is native
    LeWM's one-step loss on the same windows and updates. SIGReg is computed on every frame's embedding in
    both cases.

    ``reset_schedule`` lists [fraction of training steps, k] pairs and restarts the rollout from the observed
    embedding of every k-th frame, so each prediction is at most k steps from an encoded frame: k = 1 is the
    observed-frame loss and k = ``num_preds`` the full rollout. k is that of the last pair whose fraction
    the current step has reached; without a schedule the rollout is never restarted.
    """
    output, emb, pred_emb = _sequence_predictions(
        self,
        batch,
        stage,
        history_size=history_size,
        num_preds=num_preds,
        rollout=rollout,
        reset_schedule=reset_schedule,
    )
    output["pred_loss"] = (pred_emb - emb[:, 1:]).pow(2).mean()
    output["sigreg_loss"] = self.sigreg(rearrange(emb, "b t d -> t b d"))
    output["loss"] = output["pred_loss"] + sigreg_weight * output["sigreg_loss"]
    return log_step(self, stage, output, emb)


def _pixel_mse_stepwise(decoder, pred_emb, targets):
    """Mean squared error of decoding each predicted embedding against the frame it predicts.

    ``targets`` holds one frame per prediction. Each decode runs under ``checkpoint``, so backward
    recomputes it and only one time step's decoder activations are held at a time.
    """
    decode = partial(checkpoint, decoder, use_reentrant=False)
    total = 0
    for t in range(pred_emb.shape[1]):
        pred_pixels = decode(pred_emb[:, t]).float()
        total = total + (pred_pixels - targets[:, t].float()).pow(2).mean()
    return total / pred_emb.shape[1]


def lewm_grounded(
    self: Module,
    batch: dict[str, Any],
    stage: str,
    *,
    history_size: int,
    num_preds: int,
    sigreg_weight: float,
    beta: float,
    latent_weight: float = 1.0,
    reset_schedule: list[list[float]] | None = None,
    grad_share_every: int | None = None,
) -> dict[str, Any]:
    """``lewm_sequence``'s loss on the predictor's own rollout plus ``beta`` times its pixel error.

    The latent term, SIGReg and ``reset_schedule`` behave as ``lewm_sequence``'s. The pixel term decodes
    each predicted embedding and scores it against the frame it predicts, as the reconstruction loss does.
    ``latent_weight`` scales the latent term; at 0 the rollout is trained by its pixel error and SIGReg
    alone. On the training steps ``grad_share_every`` picks, the two prediction terms' shares of the
    gradient norm at the frame embeddings and their cosine are logged.
    """
    output, emb, pred_emb = _sequence_predictions(
        self,
        batch,
        stage,
        history_size=history_size,
        num_preds=num_preds,
        rollout=True,
        reset_schedule=reset_schedule,
    )
    output["pred_loss"] = (pred_emb - emb[:, 1:]).pow(2).mean()
    output["sigreg_loss"] = self.sigreg(rearrange(emb, "b t d -> t b d"))
    output["pixel_loss"] = _pixel_mse_stepwise(self.decoder, pred_emb, batch["pixels"][:, 1:])
    terms = {"latent": latent_weight * output["pred_loss"], "pixel": beta * output["pixel_loss"]}
    output["loss"] = sum(terms.values()) + sigreg_weight * output["sigreg_loss"]
    return log_step(self, stage, output, emb, terms, grad_share_every)


def lewm_future_pixels(
    self: Module,
    batch: dict[str, Any],
    stage: str,
    *,
    history_size: int,
    num_preds: int,
    sigreg_weight: float,
    beta: float,
    latent_weight: float = 1.0,
    detach_target: bool = False,
    grad_share_every: int | None = None,
) -> dict[str, Any]:
    """``lewm``'s loss plus ``beta`` times the pixel error of decoding its predictions.

    The predictions are the teacher-forced ones ``lewm`` scores, made from up to ``history_size`` observed
    frames. Prediction ``t`` is decoded and scored against the frame ``num_preds`` after its context
    position, the frame its latent target is the embedding of. ``latent_weight`` scales the latent
    prediction term independently of SIGReg. ``detach_target`` blocks only the latent error's direct
    gradient through the target embedding. On the training steps ``grad_share_every`` picks, the
    two prediction terms' shares of the gradient norm at the frame embeddings and their cosine are logged.
    """
    output, emb, pred_emb = _lewm_terms(
        self,
        batch,
        history_size=history_size,
        num_preds=num_preds,
        sigreg_weight=sigreg_weight,
        detach_target=detach_target,
    )
    output["pixel_loss"] = _pixel_mse_stepwise(
        self.decoder, pred_emb, batch.get("target_pixels", batch["pixels"])[:, num_preds:]
    )
    if "target_pixels" in batch:
        with torch.no_grad():
            output["observed_pixel_loss"] = _pixel_mse_stepwise(
                self.decoder, pred_emb, batch["pixels"][:, num_preds:]
            )
    latent_term = latent_weight * output["pred_loss"]
    pixel_term = beta * output["pixel_loss"]
    output["loss"] = latent_term + sigreg_weight * output["sigreg_loss"] + pixel_term
    terms = {"latent": latent_term, "pixel": pixel_term}
    return log_step(self, stage, output, emb, terms, grad_share_every)
