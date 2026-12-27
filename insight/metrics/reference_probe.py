"""MotionJEPA state readout protocol (mkarmann/motion-jepa at 6ac707d, ``train_probes.py`` and
``src/models/probes/state_residual_mlp_probe.py``).

The release is copyright 2026 the MotionJEPA authors under CC BY-NC 4.0. This module adapts its probe, so
it carries that attribution and the non-commercial restriction.
"""

import torch


class ResidualBlock(torch.nn.Module):
    """Two pre-activation layers added to the input."""

    def __init__(self, width):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.BatchNorm1d(width),
            torch.nn.ReLU(),
            torch.nn.Linear(width, width),
            torch.nn.BatchNorm1d(width),
            torch.nn.ReLU(),
            torch.nn.Linear(width, width),
        )

    def forward(self, x):
        return x + self.layers(x)


def _head(kind, dim, outputs):
    if kind == "linear":
        return torch.nn.Linear(dim, outputs)
    if kind == "residual_mlp":
        return torch.nn.Sequential(
            torch.nn.Linear(dim, 128),
            *(ResidualBlock(128) for _ in range(3)),
            torch.nn.BatchNorm1d(128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, outputs),
        )
    raise ValueError(kind)


def reference_probe(
    lat,
    groups,
    horizon,
    kinds=("linear", "residual_mlp"),
    max_train=1000000,
    max_test=10000,
    batch_size=128,
    device="cuda",
    precision="bf16",
    seed=0,
    required_history=None,
):
    """Fit jointly on raw states and score pooled group NMSE; zero baseline returns NaN."""
    if lat.predicted_z is None:
        raise ValueError("reference_probe requires rollout extraction")
    if required_history is not None and lat.history != required_history:
        raise ValueError(f"reference_probe requires history {required_history}, got {lat.history}")
    end = lat.history + horizon
    if horizon < 1 or end > lat.valid.shape[1]:
        raise ValueError("invalid rollout horizon")
    indices = {name: [lat.target_names.index(col) for col in cols] for name, cols in groups.items()}
    indices["avg"] = list(dict.fromkeys(i for cols in indices.values() for i in cols))
    valid = lat.valid[:, :end].all(dim=1)
    generator = torch.Generator().manual_seed(seed)
    sides = []
    counts = {}
    for name, side, cap in (("train", lat.train, max_train), ("test", ~lat.train, max_test)):
        usable = torch.where(valid & side)[0]
        selected = usable[torch.randperm(len(usable), generator=generator)[:cap]]
        counts[name] = {"usable": len(usable), "selected": len(selected)}
        sides.append(selected)
    tr, te = sides
    used = len(tr) // batch_size * batch_size
    if used == 0 or not len(te):
        raise ValueError("reference_probe needs a full training batch and test windows")
    counts["train"].update(used=used, dropped=len(tr) - used)
    counts["test"].update(used=len(te), dropped=0)
    dev = torch.device(device)
    dtype = {"bf16": torch.bfloat16, "fp32": None}[precision]
    result = {
        "counts": counts,
        "horizon": horizon,
        "history": lat.history,
        "seed": seed,
        "precision": precision,
        "budget": {"train": max_train, "test": max_test},
        "scores": {},
    }
    for source, values, sl in (
        ("encoder", lat.predicted_z, slice(0, lat.history)),
        ("rollout", lat.predicted_z, slice(lat.history, end)),
    ):
        result["scores"][source] = {}
        for kind in kinds:
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(seed)
                head = _head(kind, values.shape[-1], lat.target.shape[-1]).to(dev)
                opt = torch.optim.AdamW(head.parameters(), lr=0.003, weight_decay=0.001)
                for start in range(0, used, batch_size):
                    rows = tr[start : start + batch_size]
                    x = values[rows, sl].to(dev).float()
                    y = lat.target[rows, sl].to(dev).float()
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(dev.type, dtype=dtype, enabled=dtype is not None):
                        pred = head(x.flatten(0, 1)).reshape(*y.shape)
                        loss = (pred - y).square().mean()
                    loss.backward()
                    opt.step()
                head.eval()
                predictions, targets = [], []
                with torch.no_grad():
                    for start in range(0, len(te), batch_size):
                        rows = te[start : start + batch_size]
                        x = values[rows, sl].to(dev).float()
                        y = lat.target[rows, sl].float()
                        with torch.autocast(dev.type, dtype=dtype, enabled=dtype is not None):
                            p = head(x.flatten(0, 1)).reshape(*y.shape)
                        predictions.append(p.float().cpu())
                        targets.append(y)
                p, y = torch.cat(predictions), torch.cat(targets)
                baseline = (y - y.mean((0, 1), keepdim=True)).square()
                errors = (p - y).square()
                scores = {}
                for name, cols in indices.items():
                    den = baseline[..., cols].mean().item()
                    scores[name] = (
                        errors[..., cols].mean().item() / den if den > 0 else float("nan")
                    )
                result["scores"][source][kind] = scores
    return result
