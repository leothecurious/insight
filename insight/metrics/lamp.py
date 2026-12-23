"""Development-only paired lamp and physical contrasts on fresh Dino press histories."""

import json

import numpy as np
import torch

from insight.data import reversals as bank_lib
from insight.envs import dino as d
from insight.metrics import reversals

EPS = 1e-6


def spread(lat):
    if lat.embedding != "projector":
        raise ValueError("lamp contrasts require projector embeddings")
    valid = lat.valid & ~lat.train[:, None]
    z = lat.z[valid].double().numpy()
    if len(z) < 2:
        raise ValueError("at least two valid held frames are required")
    value = float(np.sqrt(z.var(axis=0).sum()))
    if not np.isfinite(value) or value <= 0:
        raise ValueError("held embedding spread must be finite and positive")
    return value, len(z)


def scalars(pred, refs, scale):
    vectors = {"predicted": pred, **refs}
    if not all(np.isfinite(v).all() for v in vectors.values()):
        raise ValueError("nonfinite embedding contrast")
    lengths = {k: float(np.linalg.norm(v) / scale) for k, v in vectors.items()}
    distance, cosine = {}, {}
    for name, ref in refs.items():
        distance[name] = float(np.linalg.norm(pred - ref) / scale)
        cosine[name] = (
            float(np.clip(np.dot(pred, ref) / (np.linalg.norm(pred) * np.linalg.norm(ref)), -1, 1))
            if lengths["predicted"] > EPS and lengths[name] > EPS
            else None
        )
    p, lamp = distance["physical_off"], distance["lamp_wait"]
    separated = np.linalg.norm(refs["physical_off"] - refs["lamp_wait"]) / scale > EPS
    score = (p - lamp) / (p + lamp) if separated and p + lamp > EPS else None
    return {"length": lengths, "distance": distance, "cosine": cosine, "score": score}


def measure(model, lat, bank, transform, normalize, ids, frames, device, batch_size=32):
    if reversals.check_frames(frames, ("coupled",), bank) != "capped":
        raise ValueError("lamp diagnostic requires capped Dino frames")
    scale, count = spread(lat)
    part = bank_lib.section(bank, "press_capped")
    keep = part["split"] == bank_lib.SPLITS.index("development")
    part = {k: v[keep] for k, v in part.items()}
    if not len(part["family"]):
        raise ValueError("no development cases")
    roller = reversals.Roller(model, transform, normalize, ids, device, batch_size).for_condition(
        "coupled"
    )
    predicted = reversals.fresh_press_embeddings(roller, part, "coupled", preserve_first_lamp=True)
    n, w, s = part["height"].shape[:3]
    successors = reversals.real_press_rows(part, capped=True)
    states = successors[..., None, :].expand(-1, -1, -1, -1, 2, -1).clone()
    states[..., d.LAMP] = torch.tensor([0.0, 1.0])
    physical_pixels = []
    flat = states.reshape(-1, 4, len(d.FIELDS))
    for rows in flat.split(max(1, batch_size // 4)):
        pixels = roller.pixels(rows.reshape(-1, 1, len(d.FIELDS))).cpu()
        _, _, _, h, width = pixels.shape
        if h != width:
            raise ValueError("expected square Dino frames")
        pixels = pixels.reshape(len(rows), 2, 2, 3, h, width)
        xy = torch.arange(h) + 0.5
        region = (xy[None, :] - 0.07 * h).square() + (xy[:, None] - 0.07 * h).square() <= max(
            2.0, 0.03 * h
        ) ** 2
        toggle = (pixels[:, :, 1] != pixels[:, :, 0]).any(2)
        physical = (pixels[:, 0] != pixels[:, 1]).any(2)
        if (
            not toggle[..., region].any(-1).all()
            or toggle[..., ~region].any()
            or physical[..., region].any()
        ):
            raise ValueError("lamp or physical pixel contrast violates its region")
        physical_pixels.append(physical[..., ~region].any(-1).any(-1))
    physical_pixels = torch.cat(physical_pixels).reshape(n, w, s).numpy()
    nonlamp = [i for i in range(len(d.FIELDS)) if i != d.LAMP]
    state_changed = (successors[..., 0, nonlamp] != successors[..., 1, nonlamp]).any(-1).numpy()
    acting = (successors[..., 0, d.DINO_Y] - successors[..., 1, d.DINO_Y]).abs().numpy() > 1e-6
    names = np.array(bank_lib.STRATA)[part["stratum"]]
    ignored = np.broadcast_to((names == "ignored")[:, None, :], acting.shape)
    landed = np.broadcast_to((names == "landed")[:, None, :], acting.shape)
    if acting[ignored].any() or not acting[landed].all():
        raise ValueError("press control classification does not match simulation")
    if (state_changed[~acting] | physical_pixels[~acting]).any():
        raise ValueError("ignored press changes physical state or pixels")
    if not physical_pixels[acting].all():
        raise ValueError("acting press lacks changed physical pixels")
    encoded = roller.encode(states).astype(np.float64)
    predicted = predicted.astype(np.float64)
    records = []
    for i in range(n):
        for j in range(w):
            for k in range(s):
                p0, p1 = encoded[i, j, k, 0]
                w0, w1 = encoded[i, j, k, 1]
                donor_bit = int(part["donor"][i, part["step"][i, k] + 1])
                refs = {
                    "lamp_wait": w1 - w0,
                    "lamp_press": p1 - p0,
                    "physical_off": p0 - w0,
                    "physical_on": p1 - w1,
                    "coupled": p1 - w0,
                    "replay": (p0 - w0) if donor_bit == 0 else (p1 - w1),
                }
                records.append(
                    {
                        "family": int(part["family"][i]),
                        "template": str(part["template"][i]),
                        "world": j,
                        "stratum": str(names[i, k]),
                        "acting": bool(acting[i, j, k]),
                        "donor_bit": donor_bit,
                        **scalars(predicted[i, j, k, 0] - predicted[i, j, k, 1], refs, scale),
                    }
                )
    return {
        "bank": bank_lib.digest(bank),
        "spread": scale,
        "held_frames": count,
        "expected_records": n * w * s,
        "context_display": "coupled",
        "pixel_checks": "passed",
        "records": records,
    }


def template_mean(templates, index, category, metric=None):
    available = []
    for group in templates.values():
        values = [
            pair[index][category] if metric is None else pair[index][category][metric]
            for pair in group
        ]
        available.append([v for v in values if v is not None])
    return {
        "mean": float(np.mean([np.mean(group) for group in available if group]))
        if any(available)
        else None,
        "resolved": sum(map(len, available)),
        "templates": sum(bool(group) for group in available),
    }


def compare(coupled, replay):
    if coupled.get("arm") != "coupled" or replay.get("arm") != "replay":
        raise ValueError("expected coupled then replay training arms")
    if coupled.get("pixel_checks") != "passed" or replay.get("pixel_checks") != "passed":
        raise ValueError("pixel checks did not pass")
    if coupled.get("checkpoint_sha256") == replay.get("checkpoint_sha256"):
        raise ValueError("paired checkpoints have identical content")
    for key in (
        "bank",
        "context_display",
        "frame_identity",
        "transform_identity",
        "held_identity",
        "recipe_identity",
        "sampling_identity",
    ):
        if coupled[key] != replay[key]:
            raise ValueError(f"pair differs in {key}")

    def keyed(result):
        out = {}
        for row in result["records"]:
            key = (row["family"], row["world"], row["stratum"])
            if key in out:
                raise ValueError("duplicate case")
            out[key] = row
        if len(out) != result["expected_records"]:
            raise ValueError("incomplete case records")
        return out

    a, b = map(keyed, (coupled, replay))
    if not a or a.keys() != b.keys():
        raise ValueError("paired case support differs")
    groups = {}
    for key in sorted(a):
        x, y = a[key], b[key]
        if (x["template"], x["acting"], x["donor_bit"]) != (
            y["template"],
            y["acting"],
            y["donor_bit"],
        ):
            raise ValueError("paired case labels differ")
        group = x["stratum"] + ("_acting" if x["acting"] else "_ignored")
        groups.setdefault(group, []).append((x, y))
    out = {}
    for name, rows in groups.items():
        templates = {}
        for x, y in rows:
            templates.setdefault(x["template"], []).append((x, y))

        resolved = sum(x["score"] is not None and y["score"] is not None for x, y in rows)
        means = {
            label: template_mean(templates, index, "score")["mean"]
            if resolved == len(rows)
            else None
            for label, index in (("coupled", 0), ("replay", 1))
        }
        geometry = {
            category: {
                metric: {
                    label: template_mean(templates, index, category, metric)
                    for label, index in (("coupled", 0), ("replay", 1))
                }
                for metric in rows[0][0][category]
            }
            for category in ("length", "distance", "cosine")
        }
        out[name] = {
            "geometry": geometry,
            "cases": len(rows),
            "templates": len(templates),
            "resolved_pairs": resolved,
            **means,
            "difference": means["coupled"] - means["replay"]
            if means["coupled"] is not None
            else None,
        }
    return out


def write_json(path, value):
    with open(path, "x") as f:
        json.dump(value, f, allow_nan=False, indent=1)
        f.write("\n")
