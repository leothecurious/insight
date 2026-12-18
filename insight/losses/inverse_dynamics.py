"""LeWM with an inverse-dynamics term (action-contrastive-jepa at 2c3716c, ``train.py``'s
``masked_transition_forward`` and ``module.py``'s ``InverseDynamics``, with the ``lewm_masked`` config; MIT).

A head reads two consecutive frame embeddings and regresses the action that was executed between them,
by MSE. The head's input is the concatenated pair (z_t, z_{t+1}) or the difference z_{t+1} - z_t. The term
adds to LeWM's prediction loss, and SIGReg keeps its own weight, which may be zero. The head and the
frame embeddings are undetached, so the term reaches the encoder through both ends of every pair.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from einops import rearrange
from torch import nn

from insight.losses.common import log_step

if TYPE_CHECKING:
    from stable_pretraining import Module


class InverseDynamicsHead(nn.Module):
    """The action that carried one frame embedding to the next.

    ``depth`` linear layers of width ``hidden_dim``, then a linear map to the action. ``norm_fn`` follows
    the first layer only and ``act_fn`` follows every hidden layer, as upstream's head; ``norm_fn=None``
    leaves the first layer without a norm.
    """

    def __init__(
        self,
        latent_dim,
        action_dim,
        hidden_dim=512,
        depth=2,
        input_form="pair",
        norm_fn=nn.LayerNorm,
        act_fn=nn.GELU,
    ):
        super().__init__()
        if input_form not in ("pair", "difference"):
            raise ValueError("input_form is 'pair' or 'difference'")
        self.input_form = input_form
        layers = [
            nn.Linear(latent_dim * (2 if input_form == "pair" else 1), hidden_dim),
            norm_fn(hidden_dim) if norm_fn is not None else nn.Identity(),
            act_fn(),
        ]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), act_fn()]
        layers.append(nn.Linear(hidden_dim, action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z_t, z_next):
        if self.input_form == "pair":
            return self.net(torch.cat([z_t, z_next], dim=-1))
        return self.net(z_next - z_t)


def inverse_dynamics(
    self: Module,
    batch: dict[str, Any],
    stage: str,
    *,
    history_size: int,
    num_preds: int,
    sigreg_weight: float,
    inverse_weight: float,
) -> dict[str, Any]:
    """``lewm``'s loss plus ``inverse_weight`` times the head's squared error on the executed actions."""
    # NaN actions mark the start of an episode.
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)

    output = self.model.encode(batch)
    emb, act_emb = output["emb"], output["act_emb"]
    pred_emb = self.model.predict(emb[:, :history_size], act_emb[:, :history_size])

    output["pred_loss"] = (pred_emb - emb[:, num_preds:]).pow(2).mean()
    output["sigreg_loss"] = self.sigreg(rearrange(emb, "b t d -> t b d"))
    # Action t carries frame t to frame t + 1, so the window's last action has no pair.
    pred_action = self.inverse_head(emb[:, :-1], emb[:, 1:])
    output["inverse_loss"] = (pred_action - batch["action"][:, :-1]).pow(2).mean()
    output["loss"] = (
        output["pred_loss"]
        + sigreg_weight * output["sigreg_loss"]
        + inverse_weight * output["inverse_loss"]
    )
    return log_step(self, stage, output, emb)
