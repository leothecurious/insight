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
    split=None,
):
    """Draw and encode every frame of each window. Returns z, action and valid.

    ``transform`` is the dataset's ``gpu_transform``, which turns the state rows of a batch into
    the normalized frames the model trained on. ``embedding`` selects the projected embedding or
    the backbone CLS token. With ``rollout``, the model also predicts each window from its first
    ``history`` frames and the actions after them, as LeWM's rollout takes them: ``history - 1``
    executed action blocks, then the candidates from the block that leaves the last context frame.
    ``predicted_z`` holds the projected embeddings. ``shuffled_z`` holds the same rollout started from
    the context frames and executed actions of another window on the same split, followed by this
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
    donors = None
    if rollout and shuffled:
        if split is None or len(split) != len(loader.dataset):
            raise ValueError("shuffled rollout requires a split for every window")
        if not isinstance(loader.sampler, torch.utils.data.SequentialSampler) or loader.drop_last:
            raise ValueError("shuffled rollout requires sequential, complete windows")
        split = torch.as_tensor(split, dtype=torch.bool)
        donors = torch.empty(len(split), dtype=torch.long)
        if loader.batch_size is None:
            raise ValueError("shuffled rollout requires a fixed batch size")
        for side in (False, True):
            indices = torch.where(split == side)[0]
            if len(indices) < 2:
                raise ValueError("shuffled rollout requires at least two windows per split")
            groups = [
                indices[indices // loader.batch_size == batch]
                for batch in torch.unique(indices // loader.batch_size)
            ]
            singles = []
            for group in groups:
                if len(group) > 1:
                    donors[group] = group.roll(1)
                else:
                    singles.append(group.item())
            if len(singles) > 1:
                singles = torch.tensor(singles)
                donors[singles] = singles.roll(1)
            elif singles:
                i = singles[0]
                j = next(group[0].item() for group in groups if len(group) > 1)
                donors[i] = donors[j]
                donors[j] = i
        offset = 0
    out = {"z": [], "action": [], "valid": []}
    if rollout:
        history = model.predictor.num_frames
        out["predicted_z"] = []
        if shuffled:
            out["shuffled_z"] = []
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        pixels = transform(batch)["pixels"]
        if donors is not None:
            count = len(pixels)
            selected = donors[offset : offset + count]
            local = (selected >= offset) & (selected < offset + count)
            partner = torch.where(local, selected - offset, 0).to(device)
            donor_pixels = pixels[partner, :history]
            donor_past = batch["action"][partner, : history - 1]
            for i in torch.where(~local)[0].tolist():
                donor = torch.utils.data.default_collate([loader.dataset[selected[i].item()]])
                donor = {k: v[:, :history].to(device, non_blocking=True) for k, v in donor.items()}
                with torch.random.fork_rng([device] if device.type == "cuda" else []):
                    donor_pixels[i] = transform(donor)["pixels"][0]
                donor_past[i] = donor["action"][0, : history - 1]
            offset += count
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
                            {
                                "pixels": donor_pixels[:, None, :history],
                                "action_history": donor_past[:, None],
                            },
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
