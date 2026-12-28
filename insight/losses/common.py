"""The logging, gradient diagnostics and monitor embeddings the objectives share."""

import torch
import torch.nn.functional as F
from einops import rearrange


def sigreg_embeddings(emb, flat):
    """Group frame embeddings for SIGReg, optionally pooling time with batch."""
    if flat:
        return rearrange(emb, "b t d -> 1 (b t) d")
    return rearrange(emb, "b t d -> t b d")


def observed_predictions(model, batch, history_size, num_preds, *, detach_target=False):
    """Encode the window and predict targets from the observed context."""
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)
    output = model.encode(batch)
    emb, act_emb = output["emb"], output["act_emb"]
    pred_emb = model.predict(emb[:, :history_size], act_emb[:, :history_size])
    target = emb[:, num_preds:]
    if detach_target:
        target = target.detach()
    output["pred_loss"] = (pred_emb - target).pow(2).mean()
    return output, emb, pred_emb


def grad_shares(terms, emb):
    """Each of two losses' share of their summed gradient norms at ``emb``, and the cosine of the
    two gradients.

    ``terms`` maps two names to scalar losses, already scaled by their weights. The shares sum to
    one.
    """
    first, second = (
        torch.autograd.grad(term, emb, retain_graph=True)[0].detach().float().flatten()
        for term in terms.values()
    )
    norms = torch.stack([first.norm(), second.norm()])
    shares = norms / norms.sum().clamp_min(torch.finfo(torch.float32).tiny)
    return dict(zip(terms, shares, strict=True)), F.cosine_similarity(first, second, dim=0)


def log_step(self, stage, output, emb, terms=None, grad_share_every=None):
    """Log the losses of ``output`` and set the embeddings the training-time monitors read.

    ``terms`` holds exactly two scalar losses. On the training steps whose ``global_step + 1`` is a
    multiple of ``grad_share_every``, log each term's share of the gradient norm at the frame
    embeddings and the cosine between the two gradients.
    """
    prefix = {"fit": "train", "validate": "val"}.get(stage, stage)
    # global_step counts optimizer steps, so the gate assumes accumulation 1, as reset_schedule's
    # fractions do. Lightning flushes step metrics only on steps whose global_step + 1 is a multiple
    # of log_every_n_steps, so the diagnostics need grad_share_every to be a multiple of it.
    if terms and grad_share_every and stage == "fit":
        if self.trainer.log_every_n_steps < 1 or grad_share_every % self.trainer.log_every_n_steps:
            raise ValueError(
                "grad_share_every must be a positive multiple of trainer.log_every_n_steps, whose "
                "steps Lightning flushes; diagnostics computed on other steps would be dropped"
            )
        if (self.trainer.global_step + 1) % grad_share_every == 0:
            shares, cosine = grad_shares(terms, emb)
            for name, share in shares.items():
                self.log(f"{prefix}/{name}_grad_share", share, on_step=True, sync_dist=True)
            self.log(f"{prefix}/grad_cosine", cosine, on_step=True, sync_dist=True)
    # Every frame's embedding, (B * T, D), for the training-time monitors.
    output["embedding"] = emb.flatten(0, 1)
    self.log_dict(
        {f"{prefix}/{k}": v.detach() for k, v in output.items() if "loss" in k},
        on_step=True,
        sync_dist=True,
    )
    return output
