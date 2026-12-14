"""The logging, gradient diagnostics, monitor embeddings and decoded pixel error the objectives share."""

import torch
import torch.nn.functional as F


def pixel_mse(decoder, pred_emb, pixels):
    """Mean squared error of decoding predicted embeddings against the frames they predict.

    ``pixels`` holds the first frame and one frame per prediction; prediction ``t`` is scored
    against frame ``t + 1``.
    """
    pred_pixels = decoder(pred_emb.flatten(0, 1)).float()
    return (pred_pixels - pixels[:, 1:].flatten(0, 1).float()).pow(2).mean()


def grad_shares(terms, emb):
    """The gradient at ``emb`` of each scalar in ``terms``, and each term's share of its norm.

    ``terms`` maps names to scalar losses, already scaled by their weights. The shares sum to one.
    """
    grads = {}
    for name, term in terms.items():
        (grad,) = torch.autograd.grad(term, emb, retain_graph=True)
        grads[name] = grad.detach().float()
    norms = {name: grad.norm() for name, grad in grads.items()}
    total = sum(norms.values()).clamp_min(torch.finfo(torch.float32).tiny)
    return {name: norm / total for name, norm in norms.items()}, grads


def log_step(self, stage, output, emb, terms=None, grad_share_every=None):
    """Log the losses of ``output`` and set the embeddings the training-time monitors read.

    ``terms`` holds exactly two scalar losses. On the training steps whose ``global_step + 1`` is a
    multiple of ``grad_share_every``, log each term's share of the gradient norm at the frame
    embeddings and the cosine between the two gradients.
    """
    prefix = {"fit": "train", "validate": "val"}.get(stage, stage)
    # Lightning flushes step metrics only when (global_step + 1) % log_every_n_steps == 0, so a
    # diagnostic computed on any other step never reaches the loggers.
    if (
        terms
        and grad_share_every
        and stage == "fit"
        and (self.trainer.global_step + 1) % grad_share_every == 0
        and (self.trainer.global_step + 1) % self.trainer.log_every_n_steps == 0
    ):
        shares, grads = grad_shares(terms, emb)
        for name, share in shares.items():
            self.log(f"{prefix}/{name}_grad_share", share, on_step=True, sync_dist=True)
        first, second = grads.values()
        self.log(
            f"{prefix}/grad_cosine",
            F.cosine_similarity(first.flatten(), second.flatten(), dim=0),
            on_step=True,
            sync_dist=True,
        )
    # Every frame's embedding, (B * T, D), for the training-time monitors.
    output["embedding"] = emb.flatten(0, 1)
    self.log_dict(
        {f"{prefix}/{k}": v.detach() for k, v in output.items() if "loss" in k},
        on_step=True,
        sync_dist=True,
    )
    return output
