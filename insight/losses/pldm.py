"""PLDM: LeWM's prediction loss with VICReg-style variance and covariance, temporal alignment and an
inverse-dynamics term in place of SIGReg (Sobal et al., https://arxiv.org/abs/2502.14819).

The terms are ``stable_worldmodel.wm.loss.PLDMLoss``, used as in stable-worldmodel's
``scripts/train/pldm.py``, and an ``MLP`` inverse head on each pair of consecutive embeddings. This loss
differs from stable-worldmodel's in two ways, for every config that uses it, both following the
MotionJEPA release (mkarmann/motion-jepa at 6ac707d, ``src/models/pldm/jepa.py``; CC BY-NC 4.0, so this
module is non-commercial). The head reads the pair in chronological order [z_t; z_{t+1}], where
stable-worldmodel concatenates [z_{t+1}; z_t]. The temporal variance and covariance act on embeddings
centred over time, where stable-worldmodel centres over the batch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from insight.losses.common import log_step

if TYPE_CHECKING:
    from stable_pretraining import Module


def pldm(
    self: Module,
    batch: dict[str, Any],
    stage: str,
    *,
    history_size: int,
    num_preds: int,
    std_weight: float,
    cov_weight: float,
    temp_align_weight: float,
    std_t_weight: float,
    cov_t_weight: float,
    idm_weight: float,
) -> dict[str, Any]:
    """``lewm``'s prediction loss plus the weighted PLDM terms."""
    # NaN actions mark the start of an episode.
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)

    output = self.model.encode(batch)
    emb, act_emb = output["emb"], output["act_emb"]
    pred_emb = self.model.predict(emb[:, :history_size], act_emb[:, :history_size])
    output["pred_loss"] = (pred_emb - emb[:, num_preds:]).pow(2).mean()

    # Action t carries frame t to frame t + 1, so the window's last action has no pair.
    pred_action = self.inverse_head(torch.cat([emb[:, :-1], emb[:, 1:]], dim=-1))
    terms = self.pldm(emb, pred_action, batch["action"][:, :-1])
    if emb.shape[0] < 2:
        # The batch variance and covariance of one sample are NaN, as in a validation loader's one-sample
        # tail, and would turn the epoch mean of every logged loss into NaN. That batch scores them as zero.
        terms["std_loss"] = terms["cov_loss"] = emb.sum() * 0.0
    output.update(terms)
    # VCReg centres the first axis of its input. PLDMLoss's temporal terms reuse the batch-centred (B, T, D)
    # input and keep the time mean; given (T, B, D), VCReg centres over time.
    temporal = self.pldm.vc_reg(emb.transpose(0, 1))
    output["std_t_loss"], output["cov_t_loss"] = temporal["std_loss"], temporal["cov_loss"]

    output["loss"] = (
        output["pred_loss"]
        + std_weight * output["std_loss"]
        + cov_weight * output["cov_loss"]
        + temp_align_weight * output["temp_align_loss"]
        + std_t_weight * output["std_t_loss"]
        + cov_t_weight * output["cov_t_loss"]
        + idm_weight * output["idm_loss"]
    )
    return log_step(self, stage, output, emb)
