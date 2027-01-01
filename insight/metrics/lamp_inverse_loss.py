"""Validation inverse-dynamics error of a lamp fit with its own lamp on screen and with the other one."""

import json

import stable_worldmodel as swm
import torch
from omegaconf import OmegaConf

from insight.data.build import build
from insight.provenance import digest

LAMPS = ("replay", "coupled")


@torch.inference_mode()
def measure(*, run_dir, checkpoint, data_root, output_dir, device="cuda", batch_size=128):
    """The training files hold the same rows and differ only in the lamp, as do the validation files.

    ``constant`` is the error of always predicting the mean action, the scale a head without
    information about the action would reach.
    """
    cfg = OmegaConf.load(run_dir / "config.yaml")
    cfg.data.dataset.cache_dir = str(data_root)

    def load(part):
        return (
            swm.wm.utils.load_pretrained(
                f"{run_dir.name}/{part}{checkpoint.name}", cache_dir=str(run_dir.parent.parent)
            )
            .to(device)
            .eval()
        )

    model, head = load(""), load("inverse_head/")
    result = {
        "training_lamp": cfg.data.frames.kwargs.lamp,
        "inverse_head_sha256": digest(run_dir / "inverse_head" / checkpoint.name),
        "displays": {},
    }
    for lamp in LAMPS:
        data = cfg.data.copy()
        data.pop("inverse_view", None)
        data.frames.kwargs.lamp = lamp
        data.dataset.name, data.split.val.name = f"train_{lamp}.h5", f"val_{lamp}.h5"
        _, val = build(data, cfg.seed)
        transform = val.gpu_transform.to(device)
        errors, actions = [], []
        for batch in torch.utils.data.DataLoader(val, batch_size=batch_size):
            batch = transform({key: value.to(device) for key, value in batch.items()})
            action = batch["action"][:, :-1]
            with torch.autocast(device, dtype=torch.bfloat16):
                emb = model.encode({"pixels": batch["pixels"]})["emb"]
                predicted = head(emb[:, :-1], emb[:, 1:])
            errors.append((predicted - action).double().square().mean(dim=(1, 2)))
            actions.append(action.double())
        result["displays"][lamp] = {
            "inverse": torch.cat(errors).mean().item(),
            "constant": torch.cat(actions).flatten(0, 1).var(0, correction=0).mean().item(),
            "windows": len(val),
        }
    (output_dir / "inverse_loss.json").write_text(json.dumps(result, allow_nan=False) + "\n")
    return {"artifacts": {"inverse_loss": "inverse_loss.json"}}
