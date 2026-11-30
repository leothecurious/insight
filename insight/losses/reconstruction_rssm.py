"""The reconstruction objective of Sobal et al.'s RSSM, arXiv 2211.10831 code (vladisai/JEPA_SSL_NeurIPS_2022 at
03eb1730, rssm.py:240-290).

Every frame of the window is encoded. ``h`` starts as the first frame's embedding and is unrolled over the
window's actions, taking the previous step's ``z``: the first ``z`` is a prior sample, later ones are posterior
samples of the frame just seen. Each frame is decoded from a prior sample and ``h``. The loss adds the KL
of each step, floored at ``free_nats``. ``kl_direction`` ``prior_posterior`` is their KL(prior || posterior), the
forward KL (rssm.py:270); ``posterior_prior`` is the reverse KL(posterior || prior) of the variational bound, as in
PlaNet and Dreamer (Hafner et al.), which charges a posterior sharper than the prior far less. ``kl_floor_over`` sets
what the floor applies to: ``dims_mean`` is the mean over batch and latent dimensions (their rssm.py:270-271), ``dims_sum`` the sum
over latent dimensions and mean over the batch, as the free bits of Dreamer (Hafner et al.).
Their code draws samples with ``.sample()`` (rssm.py:264), which carries no gradient; here they are the
reparameterized samples (``rsample()``) of a standard RSSM, so the reconstruction error reaches the heads.
The latent terms are logged on validation only.
"""

import torch
from torch.distributions import kl_divergence

from insight.losses.common import log_step


def reconstruction_rssm(
    self, batch, stage, *, free_nats, kl_floor_over="dims_mean", kl_direction="prior_posterior"
):
    """Pixel error of every frame decoded from ``(z, h)``, plus the floored KL of each later step."""
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)
    output = self.model.encode(batch)
    emb, act_emb = output["emb"], output["act_emb"]
    n_frames = emb.shape[1]
    assert kl_floor_over in ("dims_mean", "dims_sum"), kl_floor_over
    assert kl_direction in ("prior_posterior", "posterior_prior"), kl_direction

    h = emb[:, 0]
    z = self.model.prior(h).rsample()
    beliefs, states, kls = [h], [z], []
    for t in range(n_frames - 1):
        h = self.model.step(h, act_emb[:, t], z)
        prior = self.model.prior(h, self.model.min_var)
        posterior = self.model.posterior(emb[:, t + 1], h)
        pair = (prior, posterior) if kl_direction == "prior_posterior" else (posterior, prior)
        kl = kl_divergence(*pair)
        kls.append(kl.mean() if kl_floor_over == "dims_mean" else kl.sum(-1).mean())
        beliefs.append(h)
        states.append(prior.rsample())
        z = posterior.rsample()
    beliefs = torch.stack(beliefs, 1)
    kls = torch.stack(kls)

    output["kl_loss"] = kls.detach().mean()
    if stage == "validate":
        output["pred_loss"] = (beliefs[:, 1:] - emb[:, 1:]).pow(2).mean()
        output["sigreg_loss"] = self.sigreg(emb.transpose(0, 1))
    latent = torch.cat([torch.stack(states, 1), beliefs], -1)
    pred_pixels = self.decoder(latent.flatten(0, 1)).float()
    output["pixel_loss"] = (pred_pixels - batch["pixels"].flatten(0, 1).float()).pow(2).mean()
    # Their loss sums the frame errors and the KLs and divides by the number of steps.
    output["loss"] = (n_frames * output["pixel_loss"] + kls.clamp(min=free_nats).sum()) / (
        n_frames - 1
    )
    return log_step(self, stage, output, emb)
