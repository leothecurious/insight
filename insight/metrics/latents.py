"""Encode rendered evaluation windows once for reuse across probes."""

from dataclasses import dataclass

import torch

PRECISION = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}


@dataclass
class Latents:
    """Per-window latents and labels.

    z        (N, T, D)  encoded frames at the selected embedding layer
    action   (N, T, A)  normalized actions, action t follows frame t
    valid    (N, T)     real (unpadded) frames, always a prefix
    target   (N, T, M)  probe targets in dataset units
    episode  (N,)       dataset episode of each window
    train    (N,)       probe-train side of the episode split
    predicted_z (N, T, D) optional open-loop rollout from the first ``history`` frames; those frames
                are the encoded context and the rest are predictions
    shuffled_z  (N, T, D) optional rollout over the same actions from another window's context
    history     context frames the rollout reads, the predictor's ``num_frames``
    embedding selected encoder output, projector or backbone_cls
    """

    z: torch.Tensor
    action: torch.Tensor
    valid: torch.Tensor
    target: torch.Tensor
    episode: torch.Tensor
    train: torch.Tensor
    target_names: list
    target_angle: list
    target_group: list
    predicted_z: torch.Tensor | None = None
    embedding: str = "projector"
    shuffled_z: torch.Tensor | None = None
    history: int = 1
    provenance: dict | None = None

    def save(self, path):
        torch.save(vars(self), path)

    @classmethod
    def load(cls, path):
        return cls(**torch.load(path, weights_only=False))


@torch.inference_mode()
def extract(
    model,
    loader,
    transform,
    precision="fp32",
    rollout=False,
    *,
    embedding="projector",
    shuffled=True,
):
    """Draw and encode every frame of each window. Returns z, action and valid.

    ``transform`` is the dataset's ``gpu_transform``, which turns the state rows of a batch into
    the normalized frames the model trained on. ``embedding`` selects the projected embedding or
    the backbone CLS token. With ``rollout``, the model also predicts each window from its first
    ``history`` frames and the actions after them, as LeWM's rollout takes them: ``history - 1``
    executed action blocks, then the candidates from the block that leaves the last context frame.
    ``predicted_z`` holds the projected embeddings. ``shuffled_z`` holds the same rollout started from
    the context frames and executed actions of the previous window of the batch, followed by this
    window's candidates. With ``rollout`` the result also holds ``history``, which the readouts use
    to start at the last context frame.
    """
    device = next(model.parameters()).device
    transform.to(device)
    dtype = PRECISION[precision]
    if embedding not in ("projector", "backbone_cls"):
        raise ValueError(f"unknown embedding layer: {embedding}")
    if rollout and embedding != "projector":
        raise ValueError("rollout extraction requires embedding=projector")
    out = {"z": [], "action": [], "valid": []}
    if rollout:
        history = model.predictor.num_frames
        out["predicted_z"] = []
        if shuffled:
            out["shuffled_z"] = []
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        pixels = transform(batch)["pixels"]
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            if embedding == "backbone_cls":
                z = _encode_backbone_cls(model, pixels)
            else:
                z = model.encode({"pixels": pixels})["emb"]
            if rollout:
                if pixels.shape[1] <= history:
                    raise ValueError(f"rollout needs more than {history} frames per window")
                context = pixels[:, None, :history]
                # The last action leaves the window.
                actions = batch["action"][:, None, :-1]
                past, candidates = actions[:, :, : history - 1], actions[:, :, history - 1 :]
                # The fork gives both rollouts the same random draws, for models that sample.
                if shuffled:
                    with torch.random.fork_rng([device] if device.type == "cuda" else []):
                        shuffled_result = model.rollout(
                            {"pixels": context.roll(1, 0), "action_history": past.roll(1, 0)},
                            candidates,
                        )
                predicted = model.rollout({"pixels": context, "action_history": past}, candidates)
                out["predicted_z"].append(predicted["predicted_emb"][:, 0].float().cpu())
                if shuffled:
                    out["shuffled_z"].append(shuffled_result["predicted_emb"][:, 0].float().cpu())
        out["z"].append(z.float().cpu())
        out["action"].append(batch["action"].cpu())
        out["valid"].append(batch["valid"].cpu())
    # Pop each list as it is joined so the chunks and the joined tensor are never all held at once.
    joined = {k: torch.cat(out.pop(k)) for k in list(out)}
    return {**joined, "history": history} if rollout else joined


def _encode_backbone_cls(model, pixels):
    """Read the CLS tensor LeWM passes to its projector during encoding."""
    captured = []

    def capture(_module, args):
        captured.append(args[0])

    with model.projector.register_forward_pre_hook(capture):
        model.encode({"pixels": pixels})
    return captured[0].unflatten(0, pixels.shape[:2])
