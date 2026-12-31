"""MotionJEPA's difference-image terms on the LeWM objective (vivoTechResearch/motionjepa at d732c4f,
``train.py``'s ``lejepa_forward``; MIT).

LeWM predicts each frame's embedding from the frames before it. A second ViT embeds the signed difference
of consecutive normalized frames, and an MLP predicts each difference embedding from the pair of
consecutive frame embeddings it comes from; both the differences and the frames take gradient, and only
the main predictor reads actions. SIGReg regularises every frame's embedding and every difference
embedding, per time step. The reconstruction and pose-probe terms are left out because they read
detached embeddings and would train their heads alone; the inverse-dynamics term is off in the
released recipe.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from insight.losses.common import log_step, observed_predictions

if TYPE_CHECKING:
    from stable_pretraining import Module


class DiffImageLatentPredictor(nn.Module):
    """A frame pair's difference embedding from the pair's two embeddings (upstream ``module.py``)."""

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


def _difference_embeddings(
    encoder,
    projector,
    pixels,
    mask_tag_diff=False,
    mask_terrain_diff=False,
    mask_tint_diff=False,
):
    """The ``(B, T - 1, D)`` embeddings of consecutive frames' signed differences, as upstream's
    ``encode_diff``.

    The differences of the normalized frames are flattened over batch and time, resized bilinearly to
    the encoder's input size when the frames differ from it, read at the CLS token with interpolated
    positional embeddings, and projected.
    """
    b = pixels.shape[0]
    diff = rearrange(pixels[:, 1:] - pixels[:, :-1], "b t ... -> (b t) ...")
    if mask_tag_diff:
        if pixels.shape[-2:] != (112, 112):
            raise ValueError("tag difference ablation requires 112x112 frames")
        diff[..., 106:111, 44:54] = 0
    if mask_terrain_diff:
        if pixels.shape[-2:] != (112, 112):
            raise ValueError("terrain difference ablation requires 112x112 frames")
        diff[..., 104:112, :] = 0
    if mask_tint_diff:
        if pixels.shape[-2:] != (112, 112):
            raise ValueError("tint difference ablation requires 112x112 frames")
        # Nothing in the scene moves on the ground strip, so its change is the tint's alone.
        diff = diff - diff[..., 108:109, :1]
    size = encoder.config.image_size
    if pixels.shape[-1] != size:
        diff = F.interpolate(diff, size=(size, size), mode="bilinear", align_corners=False)
    diff = diff.to(next(encoder.parameters()).dtype)
    cls = encoder(diff, interpolate_pos_encoding=True).last_hidden_state[:, 0]
    return rearrange(projector(cls), "(b t) d -> b t d", b=b)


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
    mask_tag_diff: bool = False,
    mask_terrain_diff: bool = False,
    mask_tint_diff: bool = False,
) -> dict[str, Any]:
    """``lewm``'s loss plus the two difference terms, weighted by the config."""
    output, emb, _ = observed_predictions(self.model, batch, history_size, num_preds)
    output["sigreg_loss"] = self.sigreg(rearrange(emb, "b t d -> t b d"))

    diff_emb = _difference_embeddings(
        self.diff_encoder,
        self.diff_projector,
        batch.get("difference_pixels", batch["pixels"]),
        mask_tag_diff,
        mask_terrain_diff,
        mask_tint_diff,
    )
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
