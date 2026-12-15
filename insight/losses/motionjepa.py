"""MotionJEPA's difference-image terms on the LeWM objective (vivoTechResearch/motionjepa at d732c4f,
``train.py``'s ``lejepa_forward``; MIT).

LeWM predicts each frame's embedding from the frames before it. A second ViT embeds the signed difference
of consecutive normalized frames, and an MLP predicts each difference embedding from the pair of
consecutive frame embeddings it comes from; both the differences and the frames take gradient, and only
the main predictor reads actions. SIGReg regularises every frame's embedding and every difference
embedding, per time step. The upstream reconstruction, pose-probe and inverse-dynamics terms are left
out: they read detached embeddings, so they would train heads alone.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from insight.losses.common import log_step

if TYPE_CHECKING:
    from stable_pretraining import Module


class DiffImageLatentPredictor(nn.Module):
    """A frame pair's difference embedding from the pair's two embeddings (upstream ``module.py``).

    The two embeddings are concatenated and read by ``depth - 1`` blocks of linear, LayerNorm and GELU,
    then a final linear to the difference width.
    """

    def __init__(self, z_dim, diff_dim, hidden_dim=512, depth=2):
        super().__init__()
        layers, dim = [], 2 * z_dim
        for _ in range(max(depth - 1, 0)):
            layers += [nn.Linear(dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()]
            dim = hidden_dim
        layers.append(nn.Linear(dim, diff_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z_t, z_t1):
        return self.net(torch.cat([z_t, z_t1], dim=-1))


def _difference_embeddings(encoder, projector, pixels):
    """The ``(B, T - 1, D)`` embeddings of consecutive frames' signed differences, as upstream's
    ``encode_diff``.

    The differences of the normalized frames are resized bilinearly to the encoder's input size when the
    frames differ from it, flattened over batch and time, read at the CLS token with interpolated
    positional embeddings, and projected.
    """
    diff = pixels[:, 1:] - pixels[:, :-1]
    size = encoder.config.image_size
    if pixels.shape[-1] != size:
        diff = rearrange(
            F.interpolate(
                rearrange(diff, "b t c h w -> (b t) c h w"),
                size=(size, size),
                mode="bilinear",
                align_corners=False,
            ),
            "(b t) c h w -> b t c h w",
            b=diff.shape[0],
        )
    frames = rearrange(diff.to(next(encoder.parameters()).dtype), "b t ... -> (b t) ...")
    cls = encoder(frames, interpolate_pos_encoding=True).last_hidden_state[:, 0]
    return rearrange(projector(cls), "(b t) d -> b t d", b=diff.shape[0])


def motionjepa(
    self: Module,
    batch: dict[str, Any],
    stage: str,
    *,
    history_size: int,
    num_preds: int,
    sigreg_weight: float,
    diff_pred_weight: float,
    diff_sigreg_weight: float,
) -> dict[str, Any]:
    """``lewm``'s loss plus MotionJEPA's two difference-image terms.

    The main terms are ``lewm``'s. A second ViT embeds the signed difference of every consecutive pair of
    normalized frames, bilinearly resized to its input size when the frames differ from it, and an MLP
    predicts each difference embedding from the two frame embeddings of the pair; both the differences
    and the frames take gradient, and only the main predictor reads actions. SIGReg regularises every
    frame's embedding and every difference embedding, per time step.
    """
    # NaN actions mark the start of an episode.
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)

    output = self.model.encode(batch)
    emb, act_emb = output["emb"], output["act_emb"]
    pred_emb = self.model.predict(emb[:, :history_size], act_emb[:, :history_size])

    output["pred_loss"] = (pred_emb - emb[:, num_preds:]).pow(2).mean()
    output["sigreg_loss"] = self.sigreg(rearrange(emb, "b t d -> t b d"))

    diff_emb = _difference_embeddings(self.diff_encoder, self.diff_projector, batch["pixels"])
    diff_pred = self.diff_predictor(emb[:, :-1], emb[:, 1:])
    output["diff_pred_loss"] = (diff_pred - diff_emb).pow(2).mean()
    output["diff_sigreg_loss"] = self.sigreg(rearrange(diff_emb, "b t d -> t b d"))

    output["loss"] = (
        output["pred_loss"]
        + sigreg_weight * output["sigreg_loss"]
        + diff_pred_weight * output["diff_pred_loss"]
        + diff_sigreg_weight * output["diff_sigreg_loss"]
    )
    return log_step(self, stage, output, emb)
