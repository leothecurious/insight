"""LeWM with an inverse-dynamics term.

A head reads two consecutive frame embeddings and regresses the action that was executed between them,
by MSE. The term adds to LeWM's prediction loss, and SIGReg keeps its own weight, which may be zero. The
head and the frame embeddings are undetached, so the term reaches the encoder through both ends of every
pair.

The input and the head follow action-contrastive-jepa (MIT) at 2c3716c: ``train.py``'s
``masked_transition_forward`` and ``module.py``'s ``InverseDynamics``, config ``lewm_masked``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from insight.losses.common import log_step, observed_predictions, sigreg_embeddings

if TYPE_CHECKING:
    from stable_pretraining import Module


class InverseDynamicsHead(nn.Module):
    """The action that carried one frame embedding to the next.

    ``depth`` hidden linear layers of width ``hidden_dim``, then a linear map to the action. ``act_fn``
    follows every hidden layer and ``norm_fn`` the first one; ``norm_fn=None`` leaves the norm out.
    """

    def __init__(
        self,
        latent_dim,
        action_dim,
        hidden_dim=512,
        depth=2,
        norm_fn=nn.LayerNorm,
        act_fn=nn.GELU,
    ):
        super().__init__()
        layers, dim = [], 2 * latent_dim
        for i in range(depth):
            layers.append(nn.Linear(dim, hidden_dim))
            dim = hidden_dim
            if i == 0:
                layers.append(norm_fn(hidden_dim) if norm_fn is not None else nn.Identity())
            layers.append(act_fn())
        layers.append(nn.Linear(dim, action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z_t, z_next):
        return self.net(torch.cat([z_t, z_next], dim=-1))


def inverse_dynamics(
    self: Module,
    batch: dict[str, Any],
    stage: str,
    *,
    history_size: int,
    num_preds: int,
    sigreg_weight: float,
    inverse_weight: float,
    sigreg_flat: bool = False,
) -> dict[str, Any]:
    """``lewm``'s loss plus ``inverse_weight`` times the head's squared error on the executed actions."""
    output, emb, _ = observed_predictions(self.model, batch, history_size, num_preds)
    output["sigreg_loss"] = self.sigreg(sigreg_embeddings(emb, sigreg_flat))
    # Action t carries frame t to frame t + 1, so the window's last action has no pair.
    pred_action = self.inverse_head(emb[:, :-1], emb[:, 1:])
    output["inverse_loss"] = (pred_action - batch["action"][:, :-1]).pow(2).mean()
    output["loss"] = (
        output["pred_loss"]
        + sigreg_weight * output["sigreg_loss"]
        + inverse_weight * output["inverse_loss"]
    )
    return log_step(self, stage, output, emb)


def grounded_inverse_dynamics(
    self: Module,
    batch: dict[str, Any],
    stage: str,
    *,
    history_size: int,
    num_preds: int,
    sigreg_weight: float,
    inverse_weight: float,
    beta: float,
) -> dict[str, Any]:
    """Inverse dynamics with next-image prediction from the same LeWM predictions."""
    from insight.losses.lewm import _pixel_mse_stepwise

    output, emb, pred_emb = observed_predictions(self.model, batch, history_size, num_preds)
    output["sigreg_loss"] = self.sigreg(sigreg_embeddings(emb, False))
    pred_action = self.inverse_head(emb[:, :-1], emb[:, 1:])
    output["inverse_loss"] = (pred_action - batch["action"][:, :-1]).pow(2).mean()
    output["pixel_loss"] = _pixel_mse_stepwise(
        self.decoder, pred_emb, batch["pixels"][:, num_preds:]
    )
    output["loss"] = (
        output["pred_loss"]
        + sigreg_weight * output["sigreg_loss"]
        + inverse_weight * output["inverse_loss"]
        + beta * output["pixel_loss"]
    )
    return log_step(self, stage, output, emb)
