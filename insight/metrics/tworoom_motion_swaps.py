"""Measure frozen TwoRoom motion-head swaps on disjoint pairs of validation episodes."""

import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from stable_worldmodel.wm.utils import load_pretrained

from insight.data.build import build
from insight.losses.motionjepa import _difference_embeddings
from insight.provenance import dataset_hashes, digest, revision, source_digest

DATASET_HASH = "94ad698c6c550c6ad4426da5bb8da66798c223b24cab83a3b3a8bd908b7ae726"
MODULES = ("model", "diff_encoder", "diff_projector", "diff_predictor")


def load(run, series):
    """Load the epoch-10 modules and hash the files that a receipt records for them."""
    models, hashes = {}, {"config.yaml": digest(run / "config.yaml")}
    for name in MODULES:
        folder = run if name == "model" else run / name
        path = (folder / f"{series}_epoch_10.pt").resolve()
        models[name] = load_pretrained(str(path), cache_dir=str(run.parent.parent)).eval()
        hashes[name] = digest(path)
        hashes[name + "_config"] = digest(path.parent / "config.json")
    return models, hashes


def check_pair(bob, steady):
    data = OmegaConf.to_container(steady.data)
    view = data["frames"].pop("steady_difference", None)
    if (
        view != {"camera": {"rate": 0}}
        or data != OmegaConf.to_container(bob.data)
        or bob.loss != steady.loss
        or bob.model != steady.model
    ):
        raise ValueError("bob and steady configs must differ only in the difference view")


def sample(cfg, n):
    """Draw one validation window from each of ``n`` episodes."""
    _, val = build(cfg.data, cfg.seed)
    dataset = val.dataset
    rng = np.random.default_rng(20270101)
    selected = {}
    for index in rng.permutation(val.indices):
        ep, _ = dataset.clip_indices[index]
        selected.setdefault(ep, index)
        if len(selected) == n:
            break
    rows = torch.utils.data.default_collate([dataset[i] for i in selected.values()])
    return rows, dataset.gpu_transform


def partner(x):
    return x.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)


def views(batch, transform, check):
    """Yield the model's and the difference encoder's frames with factors exchanged within pairs.

    ``check`` compares the unswapped and fully swapped views with the training transform.
    """
    frames = transform.transforms[0]
    wood, bob = frames.nuisance
    _, steady = frames.steady
    main_norm, steady_norm = transform.transforms[1:3]

    def pixels(rgb, key, norm):
        x = rgb.permute(0, 1, 4, 2, 3).float().div_(255)
        return norm({key: x})[key]

    scene = frames.draw(batch, overlays=[])
    ep, step = batch["ep_idx"], batch["step_idx"]
    for name, wood_ep, camera_ep, camera_step in (
        ("native", ep, ep, step),
        ("wood", partner(ep), ep, step),
        ("phase", ep, partner(ep), partner(step)),
        ("both_nuisances", partner(ep), partner(ep), partner(step)),
    ):
        base = wood(scene, wood_ep, step)
        main = pixels(bob(base, camera_ep, camera_step), "pixels", main_norm)
        stable = pixels(steady(base, camera_ep, camera_step), "difference_pixels", steady_norm)
        if check and name in ("native", "both_nuisances"):
            ref = dict(batch)
            if name == "both_nuisances":
                ref.update(ep_idx=partner(ep), step_idx=partner(step))
            rendered = transform(ref)
            if not (
                torch.equal(main, rendered["pixels"])
                and torch.equal(stable, rendered["difference_pixels"])
            ):
                raise ValueError(f"{name} view does not match the training renderer")
        yield name, main, stable


def record(arm, models, x, stable):
    """Stack the predicted and target motion embeddings, ``(B, 2, T - 1, D)``."""
    z = models["model"].encode({"pixels": x})["emb"]
    h = models["diff_predictor"](z[:, :-1], z[:, 1:])
    d = _difference_embeddings(
        models["diff_encoder"], models["diff_projector"], x if arm == "bob" else stable
    )
    if not (torch.isfinite(d).all() and torch.isfinite(h).all()):
        raise ValueError("nonfinite motion embeddings")
    return torch.stack([h, d], dim=1).double()


@torch.inference_mode()
def measure(*, bob, steady, receipt, seed, windows, output):
    """Write the swapped embeddings to ``output.npz`` and their provenance to ``output.json``."""
    arrays, manifest = output.with_suffix(".npz"), output.with_suffix(".json")
    if arrays.exists() or manifest.exists():
        raise FileExistsError("measurement output already exists")
    runs = {"bob": bob.resolve(), "steady": steady.resolve()}
    receipt = json.loads(receipt.read_text())
    cfg = {arm: OmegaConf.load(run / "config.yaml") for arm, run in runs.items()}
    if {receipt["seed"], cfg["bob"].seed, cfg["steady"].seed} != {seed}:
        raise ValueError("seed mismatch between the request, receipt and configs")
    check_pair(cfg["bob"], cfg["steady"])
    inputs = dataset_hashes(cfg["steady"].data, cfg["steady"].paths.data)
    if set(inputs.values()) != {DATASET_HASH}:
        raise ValueError("TwoRoom dataset hash mismatch")
    info = {
        "torch": str(torch.__version__),
        "windows": windows,
        "source_sha256": source_digest(),
        "revision": revision(),
        "lock_sha256": digest(Path(__file__).resolve().parents[2] / "uv.lock"),
        "torch_threads": torch.get_num_threads(),
        "dataset_sha256": inputs,
        "runs": {},
        "seed": seed,
        "epoch": 10,
    }
    nets = {}
    for arm, run in runs.items():
        nets[arm], hashes = load(run, cfg[arm].series)
        if receipt["runs"][arm]["sha256"] != hashes:
            raise ValueError(f"{arm} config or checkpoints differ from the receipt")
        info["runs"][arm] = {"name": run.name, "sha256": hashes}
    rows, transform = sample(cfg["steady"], windows)
    results = {arm: {} for arm in runs}
    for i in range(0, windows, 4):
        batch = {k: v[i : i + 4] for k, v in rows.items()}
        for name, x, stable in views(batch, transform, i == 0):
            for arm in runs:
                results[arm].setdefault(name, []).append(record(arm, nets[arm], x, stable))
    raw = {k: rows[k].numpy() for k in ("ep_idx", "step_idx", "pos_agent")}
    for arm in runs:
        values = {k: torch.cat(v) for k, v in results[arm].items()}
        # Each pair contains both directed swaps. The partner of (P, N') is (P', N).
        values["path"] = partner(values["both_nuisances"])
        values["all"] = partner(values["native"])
        raw.update({f"{arm}_{k}": v.numpy() for k, v in values.items()})
    np.savez_compressed(arrays, **raw)
    info["raw_sha256"] = digest(arrays)
    manifest.write_text(json.dumps(info, indent=2) + "\n")
