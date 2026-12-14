"""The reconstruction baseline of Sobal et al., arXiv 2211.10831 (section 2 and appendix A, eq. 17).

The rollout starts from the first frame's embedding alone, the predictor is unrolled on its own predictions
over the window's actions, and every predicted embedding is decoded against its frame, with the gradient
running back through the unroll. The latent terms are logged on validation only. The decoder is a module of
the loss config, beside the model.
"""

from functools import partial

import torch
from einops import rearrange
from torch.utils.checkpoint import checkpoint

from insight.losses.common import log_step


def reconstruction(self, batch, stage, *, own_weight=0.0):
    """Pixel error of the open-loop rollout from the first frame, decoded at every later frame.

    With ``own_weight`` > 0, every frame's own embedding is decoded against its frame too, and
    ``own_weight`` times that pixel MSE is added to the loss.
    """
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)
    validating = stage == "validate"
    if validating or own_weight > 0:
        output = self.model.encode(batch)
        emb = output["emb"]
        first = emb[:, :1]
    else:
        # The objective needs only the first frame; it is also what the training-time monitors read.
        output = self.model.encode({"pixels": batch["pixels"][:, :1]})
        emb = first = output["emb"]
    # Passing the first embedding keeps the encoder in the graph; rollout detaches one it encodes itself.
    info = {"pixels": batch["pixels"][:, None, :1], "emb": first[:, None]}
    # The last action leaves the window.
    pred_emb = self.model.rollout(info, batch["action"][:, None, :-1])["predicted_emb"][:, 0, 1:]

    if validating:
        output["pred_loss"] = (pred_emb - emb[:, 1:]).pow(2).mean()
        output["sigreg_loss"] = self.sigreg(rearrange(emb, "b t d -> t b d"))
    # With the own-frame term both decodes are recomputed in backward, so only one decoder's activations
    # are held at a time.
    decode = (
        partial(checkpoint, self.decoder, use_reentrant=False) if own_weight > 0 else self.decoder
    )
    pred_pixels = decode(pred_emb.flatten(0, 1)).float()
    output["pixel_loss"] = (
        (pred_pixels - batch["pixels"][:, 1:].flatten(0, 1).float()).pow(2).mean()
    )
    output["loss"] = output["pixel_loss"]
    if own_weight > 0:
        own_pixels = decode(emb.flatten(0, 1)).float()
        output["own_pixel_loss"] = (
            (own_pixels - batch["pixels"].flatten(0, 1).float()).pow(2).mean()
        )
        output["loss"] = output["loss"] + own_weight * output["own_pixel_loss"]
    return log_step(self, stage, output, emb)
