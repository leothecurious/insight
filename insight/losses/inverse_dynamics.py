"""LeWM with an inverse-dynamics term.

A head reads two consecutive frame embeddings and regresses the action that was executed between them,
by MSE. The term adds to LeWM's prediction loss, and SIGReg keeps its own weight, which may be zero. The
head and the frame embeddings are undetached, so the term reaches the encoder through both ends of every
pair. With ``inverse_view`` the head reads the embeddings of ``batch["inverse_pixels"]``, a second view
of the same rows through the same encoder and projector, and every other term reads the ordinary ones.

The input and the head follow action-contrastive-jepa (MIT) at 2c3716c: ``train.py``'s
``masked_transition_forward`` and ``module.py``'s ``InverseDynamics``, config ``lewm_masked``.
The optional displacement input follows Delta-JEPA's input ablation, Table 2
(https://arxiv.org/html/2606.31232v1).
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
        input_mode="concat",
    ):
        super().__init__()
        if input_mode not in {"concat", "displacement"}:
            raise ValueError(f"Unknown inverse head input mode: {input_mode}")
        self.input_mode = input_mode
        layers, dim = [], latent_dim * (2 if input_mode == "concat" else 1)
        for i in range(depth):
            layers.append(nn.Linear(dim, hidden_dim))
            dim = hidden_dim
            if i == 0:
                layers.append(norm_fn(hidden_dim) if norm_fn is not None else nn.Identity())
            layers.append(act_fn())
        layers.append(nn.Linear(dim, action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z_t, z_next):
        x = (
            torch.cat([z_t, z_next], dim=-1)
            if getattr(self, "input_mode", "concat") == "concat"
            else z_next - z_t
        )
        return self.net(x)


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
    beta: float = 0.0,
    inverse_view: bool = False,
) -> dict[str, Any]:
    """``lewm``'s loss plus ``inverse_weight`` times the head's squared error on the executed actions."""
    output, emb, pred_emb = observed_predictions(self.model, batch, history_size, num_preds)
    output["sigreg_loss"] = self.sigreg(sigreg_embeddings(emb, sigreg_flat))
    pair_emb = emb
    if inverse_view:
        # ``encode`` writes into its input, and ``output`` holds the ordinary embeddings.
        pair_emb = self.model.encode({"pixels": batch["inverse_pixels"]})["emb"]
    # Action t carries frame t to frame t + 1, so the window's last action has no pair.
    pred_action = self.inverse_head(pair_emb[:, :-1], pair_emb[:, 1:])
    output["inverse_loss"] = (pred_action - batch["action"][:, :-1]).pow(2).mean()
    output["loss"] = (
        output["pred_loss"]
        + sigreg_weight * output["sigreg_loss"]
        + inverse_weight * output["inverse_loss"]
    )
    if beta:
        from insight.losses.lewm import _pixel_mse_stepwise

        output["pixel_loss"] = _pixel_mse_stepwise(
            self.decoder, pred_emb, batch["pixels"][:, num_preds:]
        )
        output["loss"] = output["loss"] + beta * output["pixel_loss"]
    return log_step(self, stage, output, emb)
