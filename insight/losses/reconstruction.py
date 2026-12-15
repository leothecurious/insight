"""The reconstruction baseline of Sobal et al., arXiv 2211.10831 (section 2 and appendix A, eq. 17).

The rollout starts from the first frame's embedding alone, the predictor is unrolled on its own predictions
over the window's actions, and every predicted embedding is decoded against its frame, with the gradient
running back through the unroll. The latent terms are logged on validation only. The decoder is a module of
the loss config, beside the model.
"""

from functools import partial

import torch
from einops import rearrange
from torch.func import functional_call
from torch.utils.checkpoint import checkpoint

from insight.losses.common import log_step


def _step_predictions(model, emb, act_emb):
    """The predictor's one-step prediction of every frame's successor, from that frame's own embedding
    alone, with the prediction path's parameters held out of the graph.

    Each prediction runs on a one-frame context, so no prediction sees earlier frames. The predictor
    and the prediction head run through ``torch.func.functional_call`` on detached copies of their
    parameters, and the action conditioning is detached: the pixel gradient reaches the encoder
    through the prediction, and the prediction path is left to the rollout term. The head's buffers
    go in as copies, so its BatchNorm running statistics — what an eval-mode prediction reads — are
    updated by the rollout term alone.
    """
    frozen = {name: param.detach() for name, param in model.predictor.named_parameters()}
    preds = functional_call(
        model.predictor,
        frozen,
        (
            rearrange(emb[:, :-1], "b t d -> (b t) 1 d"),
            rearrange(act_emb.detach()[:, :-1], "b t d -> (b t) 1 d"),
        ),
    )
    head = {name: param.detach() for name, param in model.pred_proj.named_parameters()}
    # A train-mode BatchNorm updates its running statistics in place; the copies absorb the step
    # call's updates, leaving the module's statistics to the rollout term.
    head.update({name: buffer.clone() for name, buffer in model.pred_proj.named_buffers()})
    preds = functional_call(model.pred_proj, head, rearrange(preds, "b t d -> (b t) d"))
    return rearrange(preds, "(b t) d -> b t d", b=emb.shape[0])


def reconstruction(self, batch, stage, *, own_weight=0.0, step_weight=0.0):
    """Pixel error of the open-loop rollout from the first frame, decoded at every later frame.

    With ``own_weight`` > 0, every frame's own embedding is decoded against its frame too, and
    ``own_weight`` times that pixel MSE is added to the loss. With ``step_weight`` > 0, the predictor's
    one-step prediction of every frame's successor, made from that frame's own embedding alone, is
    decoded against the successor, and ``step_weight`` times that pixel MSE is added to the loss. The
    predictor, the prediction head and the action encoder are held out of that term's graph, so they
    are trained by the rollout term alone.
    """
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)
    validating = stage == "validate"
    if step_weight > 0 or validating or own_weight > 0:
        output = self.model.encode(batch)
        emb = output["emb"]
        if step_weight > 0:
            step_pred = _step_predictions(self.model, emb, output["act_emb"])
    else:
        # The objective needs only the first frame; it is also what the training-time monitors read.
        output = self.model.encode({"pixels": batch["pixels"][:, :1]})
        emb = output["emb"]
    first = emb[:, :1]
    # Passing the first embedding keeps the encoder in the graph; rollout detaches one it encodes itself.
    info = {"pixels": batch["pixels"][:, None, :1], "emb": first[:, None]}
    # The last action leaves the window.
    pred_emb = self.model.rollout(info, batch["action"][:, None, :-1])["predicted_emb"][:, 0, 1:]

    if validating:
        output["pred_loss"] = (pred_emb - emb[:, 1:]).pow(2).mean()
        output["sigreg_loss"] = self.sigreg(rearrange(emb, "b t d -> t b d"))
    # With an own-frame or one-step term every decode is recomputed in backward, so only one decoder's
    # activations are held at a time.
    decode = (
        partial(checkpoint, self.decoder, use_reentrant=False)
        if own_weight > 0 or step_weight > 0
        else self.decoder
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
    if step_weight > 0:
        step_pixels = decode(step_pred.flatten(0, 1)).float()
        output["step_pixel_loss"] = (
            (step_pixels - batch["pixels"][:, 1:].flatten(0, 1).float()).pow(2).mean()
        )
        output["loss"] = output["loss"] + step_weight * output["step_pixel_loss"]
    return log_step(self, stage, output, emb)
