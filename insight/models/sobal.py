"""The network of Sobal et al., arXiv 2211.10831 appendix A.7 (vladisai/JEPA_SSL_NeurIPS_2022 at 03eb1730,
models.py): their MeNet5 conv encoder, their GRU predictor over raw actions and their MeNet5Decoder, in
place of LeWM's ViT, transformer predictor and CNN decoder.
"""

import torch.nn.functional as F
from einops import rearrange
from stable_worldmodel.wm.lewm import LeWM
from torch import nn


class MeNet5(nn.Sequential):
    """The encoder of their MeNet5 (models.py:44-75), from 28 px frames to embeddings."""

    def __init__(self, in_channels, width, embed_dim):
        super().__init__(
            nn.Conv2d(in_channels, 16 * width, 5, stride=2, padding=2),
            # The ReLU comes before the BatchNorm, as in their code.
            nn.ReLU(),
            nn.BatchNorm2d(16 * width),
            nn.Conv2d(16 * width, 32 * width, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.BatchNorm2d(32 * width),
            nn.Conv2d(32 * width, 32 * width, 3, stride=1, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(32 * width),
            # 28 px frames reach a 3 by 3 map here.
            nn.AvgPool2d(2, stride=2),
            nn.Flatten(),
            nn.Linear(32 * width * 3 * 3, embed_dim),
        )


class GRUPredictor(nn.Module):
    """Their RNNPredictor (models.py:470-494): the embedding is the hidden state and the action the input.

    One GRUCell step per position is their single-layer ``nn.GRU`` run one step at a time.
    ``num_frames`` is LeWM's context length, which the rollout reads.
    """

    num_frames = 1

    def __init__(self, action_dim, embed_dim):
        super().__init__()
        self.cell = nn.GRUCell(action_dim, embed_dim)

    def forward(self, emb, act_emb):
        """``emb`` ``(B, T, D)`` and ``act_emb`` ``(B, T, A)`` to the next embedding at every position."""
        out = self.cell(rearrange(act_emb, "b t a -> (b t) a"), rearrange(emb, "b t d -> (b t) d"))
        return rearrange(out, "(b t) d -> b t d", b=emb.size(0))


class SobalWM(LeWM):
    """LeWM with their encoder, which returns the embedding itself, where LeWM's reads a ViT's CLS token."""

    def encode(self, info):
        """``emb`` ``(B, T, D)`` from the conv encoder; ``act_emb`` when ``info`` carries actions."""
        pixels = info["pixels"].to(next(self.encoder.parameters()).dtype)
        b = pixels.size(0)
        emb = self.encoder(rearrange(pixels, "b t ... -> (b t) ..."))
        info["emb"] = rearrange(emb, "(b t) d -> b t d", b=b)

        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"])

        return info


def _resize_conv(in_channels, out_channels, kernel, scale, padding):
    """Their ResizeConv2d (models.py:77-106): nearest upsampling by ``scale``, then a stride-1 convolution."""
    return nn.Sequential(
        nn.Upsample(scale_factor=scale, mode="nearest"),
        nn.Conv2d(in_channels, out_channels, kernel, stride=1, padding=padding, bias=False),
    )


class MeNet5Decoder(nn.Module):
    """Their MeNet5Decoder (models.py:108-149), reading the embedding alone and assuming 28 px frames."""

    def __init__(self, embed_dim, out_channels, width, img_size):
        super().__init__()
        # Their fc also reads the RSSM's stochastic state (models.py:139); here it reads the embedding alone.
        self.fc = nn.Linear(embed_dim, 32 * width * 3 * 3)
        self.img_size = img_size
        self.layers = nn.Sequential(
            _resize_conv(32 * width, 32 * width, 3, 1, 1),
            nn.ReLU(),
            nn.BatchNorm2d(32 * width),
            _resize_conv(32 * width, 16 * width, 5, 3, 2),
            nn.ReLU(),
            nn.BatchNorm2d(16 * width),
            _resize_conv(16 * width, out_channels, 5, 3, 2),
        )

    def forward(self, x):
        """``(B, D)`` embeddings decoded to ``(B, out_channels, img_size, img_size)``."""
        x = rearrange(F.relu(self.fc(x)), "b (c h w) -> b c h w", h=3, w=3)
        x = self.layers(F.interpolate(x, scale_factor=2, mode="nearest"))  # 6 by 6, undo the pool
        return F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear")
