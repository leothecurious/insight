"""Frozen development readouts for the ordinary Dino moving-tag pilot."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from sklearn.metrics import r2_score
from stable_pretraining.data import dataset_stats, gpu_transforms
from stable_worldmodel.wm.utils import load_pretrained
from torch.utils.data import DataLoader

from insight.data.build import _load
from insight.data.frames import Frames
from insight.data.nuisance import MovingTag
from insight.losses.motionjepa import _difference_embeddings
from insight.metrics.data import Windows, sample_windows, window_rows
from insight.metrics.probes import fit_probe
from insight.provenance import digest, source_digest

ARMS = {
    "absent": (None, False),
    "static": (False, False),
    "dynamic": (True, False),
    "dynamic-ablated": (True, True),
}
LAYERS = ("projector", "backbone_cls")
LABELS = ("dino_y", "cactus_x", "identity_rgb")
SLOT = (slice(106, 111), slice(44, 54))
N_FRAMES = 2
BATCH_SIZE = 32


def check(ok, message):
    if not ok:
        raise ValueError(message)


def arrays_sha256(*values):
    h = hashlib.sha256()
    for value in values:
        data = np.ascontiguousarray(value)
        h.update(f"{data.dtype}:{data.shape}".encode())
        h.update(data.tobytes())
    return h.hexdigest()


def read_split(data, path, n_windows, sample_seed, color_seed):
    columns = ["state", data["ids"]["episode"], data["ids"]["step"]]
    ds = _load(data, name=str(path), num_steps=N_FRAMES, keys_to_load=columns, keys_to_cache=[])
    windows = sample_windows(
        ds, np.arange(len(ds.lengths)), N_FRAMES, N_FRAMES, "any_start", n_windows, sample_seed
    )
    check(len(windows) == n_windows, f"insufficient full windows in {path}")
    rows = window_rows(ds, windows, N_FRAMES)
    batches = list(DataLoader(Windows(ds, windows, N_FRAMES, columns), batch_size=BATCH_SIZE))
    batch = {col: torch.cat([b[col] for b in batches]) for col in columns}
    # The source row index is independent of the window loader's placement of labels.
    flat = rows.ravel()
    order = np.argsort(flat)
    recorded = ds.get_row_data(flat[order].tolist())
    for col, value in batch.items():
        expected = recorded[col][np.argsort(order)].reshape(value.shape)
        check(np.array_equal(value.numpy(), expected), f"misaligned {col} in {path}")
    episode, step = (batch[data["ids"][key]].long() for key in ("episode", "step"))
    check(
        (episode[:, :1] == episode).all()
        and len(episode[:, 0].unique()) == n_windows
        and np.array_equal(step.numpy(), rows - ds.offsets[np.array(windows)[:, :1]]),
        f"unexpected episode or step IDs in {path}",
    )
    state = batch["state"]
    check(state.shape == (n_windows, N_FRAMES, 14), f"unexpected state shape in {path}")
    name_to_index = {c["name"]: c["index"] for c in data["measure"]["targets"]}
    physical = state[..., [name_to_index[name] for name in LABELS[:2]]]
    rgb = MovingTag(True, color_seed).colour(episode)
    labels = torch.cat((physical, rgb.float() / 255), dim=-1)
    receipt = {
        "file": str(path),
        "file_sha256": digest(path),
        "windows": n_windows,
        "frames": n_windows * N_FRAMES,
        "selection_seed": sample_seed,
        "color_seed": color_seed,
        "rows_ids_labels_sha256": arrays_sha256(rows, episode, step, state, labels),
    }
    return batch, episode, step, labels, receipt


def pairing(n, seed):
    """A seeded cycle, so each window has one donor from a different episode."""
    order = np.random.default_rng(seed).permutation(n)
    donors = np.empty_like(order)
    donors[order] = np.roll(order, 1)
    return torch.from_numpy(donors)


def tag_pixels(tag, clean, scene, episode, step, rgb, other_rgb):
    native = tag(clean.clone(), episode, step)
    swapped_scene = tag(scene.clone(), episode, step)
    swapped_rgb = native.clone()
    side = tag.side(episode, step)
    yy, xx = SLOT
    clean_slots = clean[..., yy, xx, :]
    check((clean_slots == clean_slots[0, 0, 0, 0]).all(), "tag would cover scene pixels")
    check(
        torch.equal(native[..., :106, :, :], clean[..., :106, :, :])
        and torch.equal(native[..., 111:, :, :], clean[..., 111:, :, :])
        and torch.equal(native[..., yy, :44, :], clean[..., yy, :44, :])
        and torch.equal(native[..., yy, 54:, :], clean[..., yy, 54:, :]),
        "tag touched pixels outside the slots",
    )
    for i, start in enumerate((44, 49)):
        xx = slice(start, start + 5)
        active = (side == i)[..., None, None, None]
        clean_slot = clean[..., yy, xx, :]
        expected = torch.where(active, rgb[..., None, None, :], clean_slot)
        check(torch.equal(native[..., yy, xx, :], expected), "tag RGB or phase mismatch")
        check(torch.equal(swapped_scene[..., yy, xx, :], expected), "scene swap changed tag")
        swapped_rgb[..., yy, xx, :] = torch.where(active, other_rgb[..., None, None, :], clean_slot)
    return native, swapped_rgb, swapped_scene


def linear_r2(train_z, train_y, val_z, val_y):
    features, targets = train_z.flatten(0, 1).numpy(), train_y.flatten(0, 1).numpy()
    test, truth = val_z.flatten(0, 1).numpy(), val_y.flatten(0, 1).numpy()
    check(len(features) > features.shape[1], "linear fit has fewer rows than dimensions")
    result = {}
    for name, sl in zip(LABELS, (slice(0, 1), slice(1, 2), slice(2, 5)), strict=True):
        predicted = fit_probe("linear", features, targets[:, sl]).predict(test)
        result[name] = float(
            r2_score(truth[:, sl], predicted, multioutput="variance_weighted", force_finite=False)
        )
    return result


def sensitivity(original, identity, scene):
    def rms(other):
        return (original.double() - other.double()).square().mean().sqrt().item()

    identity_rms, scene_rms = rms(identity), rms(scene)
    return {
        "identity_rms": identity_rms,
        "scene_rms": scene_rms,
        "identity_over_scene": identity_rms / scene_rms if scene_rms else None,
    }


@torch.inference_mode()
def score(model, diff_modules, renderer, fit, val, moving, mask_diff):
    diff_encoder, diff_projector, diff_head = diff_modules
    normalize = gpu_transforms.GPUNormalize(
        **dataset_stats.ImageNet, source="pixels", target="pixels"
    )

    def pixels(frames):
        return normalize({"pixels": frames.permute(0, 1, 4, 2, 3).float().div_(255)})["pixels"]

    def encode(frames, differences=False):
        values = {}
        x = pixels(frames)

        def capture(_module, args):
            values["backbone_cls"] = args[0].unflatten(0, x.shape[:2])

        with model.projector.register_forward_pre_hook(capture):
            z = model.encode({"pixels": x})["emb"]
        values["projector"] = z
        if differences:
            values["diff_target"] = _difference_embeddings(
                diff_encoder, diff_projector, x, mask_tag_diff=mask_diff
            )
            values["diff_head"] = diff_head(z[:, :-1], z[:, 1:])
        return values

    fitted = {key: [] for key in LAYERS}
    views = ("base", "identity_swap", "scene_swap")
    scored = {key: {} for key in views}
    pixel_digests = {view: hashlib.sha256() for view in (*views, "probe")}
    fit_batch, fit_ep, fit_step, fit_labels, fit_receipt = fit
    val_batch, val_ep, val_step, val_labels, val_receipt = val
    scene_donor, rgb_donor = pairing(len(val_ep), 314), pairing(len(val_ep), 159)
    check(
        (val_labels[:, 0, 2:] != val_labels[rgb_donor, 0, 2:]).any(-1).all(),
        "identity swap includes unchanged RGB",
    )
    fit_tag, val_tag = (
        (None, None)
        if moving is None
        else (
            MovingTag(moving, fit_receipt["color_seed"]),
            MovingTag(moving, val_receipt["color_seed"]),
        )
    )
    for batch, ep, step, tag in (
        (fit_batch, fit_ep, fit_step, fit_tag),
        (val_batch, val_ep, val_step, val_tag),
    ):
        is_fit = batch is fit_batch
        for start in range(0, len(ep), BATCH_SIZE):
            sl = slice(start, start + BATCH_SIZE)
            clean = renderer.draw({key: value[sl] for key, value in batch.items()})
            if is_fit:
                native = clean if tag is None else tag(clean, ep[sl], step[sl])
                pixel_digests["probe"].update(native.numpy().tobytes())
                for name, values in encode(native).items():
                    fitted[name].append(values)
                continue
            donor = scene_donor[sl]
            scene = renderer.draw({key: value[donor] for key, value in batch.items()})
            check((clean != scene).flatten(2).any(-1).all(), "scene swap includes identical frames")
            if tag is None:
                stimuli = clean, clean, scene
            else:
                rgb = tag.colour(ep)
                stimuli = tag_pixels(
                    tag, clean, scene, ep[sl], step[sl], rgb[sl], rgb[rgb_donor[sl]]
                )
            for view, frames in zip(views, stimuli, strict=True):
                pixel_digests[view].update(frames.numpy().tobytes())
                for name, values in encode(frames, differences=True).items():
                    scored[view].setdefault(name, []).append(values)
    fitted = {name: torch.cat(values) for name, values in fitted.items()}
    scored = {view: {k: torch.cat(v) for k, v in values.items()} for view, values in scored.items()}
    check(
        (moving is True and not mask_diff)
        or torch.equal(scored["base"]["diff_target"], scored["identity_swap"]["diff_target"]),
        "identity swap changed the difference target in a clean, static or masked display",
    )
    return {
        "r2": {
            key: linear_r2(fitted[key], fit_labels, scored["base"][key], val_labels)
            for key in LAYERS
        },
        "swaps": {
            name: sensitivity(*(scored[view][name] for view in views)) for name in scored["base"]
        },
        "swap_donors_sha256": arrays_sha256(scene_donor, rgb_donor),
        "pixels_sha256": {name: h.hexdigest() for name, h in pixel_digests.items()},
    }


def measure(*, run_dir, checkpoint, data_root, output_dir):
    """Measure the frozen development pilot on its two ordinary Dino splits."""
    run_dir, checkpoint, data_root, output_dir = map(
        Path, (run_dir, checkpoint, data_root, output_dir)
    )
    check(checkpoint.parent == run_dir and checkpoint.suffix == ".pt", "expected run checkpoint")
    config_path = run_dir / "config.yaml"
    config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    data = config["data"]
    data["dataset"]["cache_dir"] = str(data_root)
    preflight(data_root)
    spec = dict(data["frames"])
    overlays = spec.pop("nuisance", None) or {}
    tag = overlays.get("tag")
    moving = None if tag is None else tag["moving"]
    mask_diff = config["loss"]["forward"].get("mask_tag_diff", False)
    check(set(overlays) == (set() if moving is None else {"tag"}), "unexpected overlays")
    check(not mask_diff or moving is True, "mask requires moving tag")
    arm = (
        "absent"
        if moving is None
        else "static"
        if not moving
        else "dynamic-ablated"
        if mask_diff
        else "dynamic"
    )
    check(
        spec["env"] == "Dino"
        and spec["size"] == 112
        and "zscore_rows" not in data
        and data["dataset"]["frameskip"] == 1
        and not any(spec["kwargs"].get(k) for k in ("decoy", "ceiling", "lamp"))
        and spec["kwargs"].get("cloud_scale", 1) == 1,
        "expected ordinary Dino geometry and ImageNet normalization",
    )
    files = {"model": checkpoint}
    for name in ("diff_encoder", "diff_projector", "diff_predictor"):
        files[name] = run_dir / name / checkpoint.name
    models = {
        name: load_pretrained(str(path), cache_dir=str(run_dir.parent)).eval()
        for name, path in files.items()
    }
    fit = read_split(data, data_root / "datasets/dino_probe.h5", 512, 22, 1201)
    val = read_split(data, data_root / "datasets/dino_val.h5", 192, 23, 1202)
    check(not (set(fit[1][:, 0].tolist()) & set(val[1][:, 0].tolist())), "episode IDs overlap")
    fit_rgb, val_rgb = (set(map(tuple, split[3][:, 0, 2:].tolist())) for split in (fit, val))
    check(not fit_rgb & val_rgb, "RGB identities overlap")
    fit[4].pop("file")
    val[4].pop("file")
    renderer = Frames(spec, data["ids"])
    diff_modules = [models[name] for name in ("diff_encoder", "diff_projector", "diff_predictor")]
    native = score(models["model"], diff_modules, renderer, fit, val, moving, mask_diff)
    displays = {"native": native}
    if moving is not None:
        displays["common_moving"] = (
            native
            if moving
            else score(models["model"], diff_modules, renderer, fit, val, True, mask_diff)
        )
    result = {
        "arm": arm,
        "checkpoint_config_sha256": digest(config_path),
        "weights": {
            name: {
                "weights_sha256": digest(path),
                "config_sha256": digest(path.parent / "config.json"),
            }
            for name, path in files.items()
        },
        "source_sha256": source_digest(),
        "probe": fit[4],
        "validation": val[4],
        "displays": displays,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "tag_motion.json"
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    return {"artifacts": {"score": path.name}}


def preflight(data_root, *, preview=False, **_):
    """Verify the pilot's development datasets."""
    if preview:
        return [data_root / "datasets" / name for name in ("dino_probe.h5", "dino_val.h5")]
    for name, expected in (
        ("dino_probe.h5", "b001a54f890d73d6c57786d207999ffac0ff982904811bbe9ee06ddb706ffbf0"),
        ("dino_val.h5", "93a2eaa8a10d80c4d906ec242be0ef4d0182a99b168d5b68d6faab472a81a5ec"),
    ):
        check(
            digest(data_root / "datasets" / name) == expected,
            f"incorrect development dataset: {name}",
        )
