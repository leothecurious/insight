"""Supervised one-frame position reference, LeWM's encoder and projector trained to regress the dot's position.

It gives how well one frame of a condition determines the position, to set the objectives' rollouts against.
The linear head is a module of the loss config, beside the model.
"""

from insight.losses.common import log_step


def position(self, batch, stage):
    """Squared error of the position read from each frame's own embedding, in units of the frame's side."""
    output = self.model.encode({"pixels": batch["pixels"]})
    emb = output["emb"]
    output["position_loss"] = (self.head(emb) - batch["state"]).pow(2).mean()
    output["loss"] = output["position_loss"]
    return log_step(self, stage, output, emb)
