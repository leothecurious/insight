"""Measure a trained model: ``uv run scripts/measure.py run=<run> weights=<series>_epoch_N.pt``.

Ported from le-wm 189a36c measure.py. The run's ``config.yaml`` gives the dataset, the frames and the
episode split; windows of its training and validation episodes are drawn through the run's frames,
encoded once, and every metric reads those latents. The pair metric and the colour probe stamp their
own tag on dataset frames (``insight.metrics.pairs``). Results are appended to
``<run>/<results>`` and, when the run used W&B, written to its summary.
"""

import hashlib
import itertools
import json
import time
from importlib.metadata import distribution
from pathlib import Path

import hydra
import stable_worldmodel as swm
import torch
from joblib import parallel_config
from omegaconf import OmegaConf

from insight.data import reversals as bank
from insight.data.build import build
from insight.metrics import data, pairs, predictor, reversals, stimuli, suite
from insight.metrics.latents import Latents, extract
from insight.provenance import dataset_hashes, digest, revision, source_digest


def cache_identity(cfg, train, run_dir):
    """Identify extraction inputs; probe choices do not change the extracted tensors."""
    data_cfg = OmegaConf.to_container(train.data, resolve=True)
    measure = OmegaConf.merge(train.data.measure, OmegaConf.select(cfg, "data.measure") or {})
    data_cfg["measure"] = OmegaConf.to_container(measure, resolve=True)
    files = OmegaConf.select(cfg, "data.measure.files") or train.data.measure.get("files")
    data_cfg["measure"]["files"] = list(files) if files else None
    data_cfg["dataset"].pop("cache_dir", None)
    inputs = dataset_hashes(data_cfg, cfg.paths.data, data_cfg["measure"].get("files") or [])
    texture = (data_cfg["frames"].get("nuisance") or {}).get("wood")
    texture_hash = digest(Path(texture["texture"]).expanduser()) if texture else None
    if texture and texture.get("sha256") and texture_hash != texture["sha256"]:
        raise ValueError("wood texture does not match configured sha256")
    weights = (
        {"random_model": OmegaConf.to_container(train.model, resolve=True), "seed": cfg.seed}
        if cfg.weights == "random"
        else {
            "sha256": digest(run_dir / cfg.weights),
            "model_config": digest(run_dir / "config.json"),
        }
    )
    return {
        "version": 1,
        "weights": weights,
        "data": data_cfg,
        "inputs": inputs,
        "split_seed": train.seed,
        "seed": cfg.seed,
        "windows": OmegaConf.to_container(cfg.windows, resolve=True),
        "embedding": cfg.embedding,
        "source_sha256": source_digest(),
        "lock_sha256": digest(Path(__file__).resolve().parents[1] / "uv.lock"),
        "texture_sha256": texture_hash,
        "device": cfg.device,
        "versions": {
            name: (distribution(name).version, distribution(name).read_text("direct_url.json"))
            for name in ("torch", "numpy", "stable-worldmodel", "stable-pretraining", "stable-envs")
        },
    }


def needs_live_setup(cfg):
    """Only known probe-only settings can bypass model and dataset construction."""
    probe_only = {
        "run",
        "weights",
        "latents_path",
        "wandb",
        "summary",
        "results",
        "paths",
        "seed",
        "probe_jobs",
        "device",
        "embedding",
        "windows",
        "metrics",
        "tag_size",
        "data",
        "launcher",
        "local",
        "pred_copy",
        "pairs",
        "colour",
        "reversals",
    }
    return any(cfg.get(name) for name in ("pred_copy", "pairs", "colour", "reversals")) or any(
        name not in probe_only and cfg[name] is not None for name in cfg
    )


def get_latents(cfg, train, model, path, train_set, val_set, identity):
    if cfg.latents_path:
        lat = Latents.load(cfg.latents_path)
        if not lat.provenance or lat.provenance.get("identity") != identity:
            raise ValueError(
                f"{cfg.latents_path} is legacy or does not match the extraction inputs; "
                "remove latents_path to extract a new verified cache"
            )
        return lat

    measure = OmegaConf.merge(train.data.measure, OmegaConf.select(cfg, "data.measure") or {})
    frame_columns = {leaf.column for leaf in train.data.frames.leaves.values()}
    if train.data.frames.get("nuisance"):
        frame_columns |= set(train.data.ids.values())
    frame_columns = sorted(frame_columns)
    loader, target, episode, is_train = data.windows_loader(
        train_set, val_set, frame_columns, measure, cfg.windows, cfg.seed
    )
    targets = measure.targets
    out = extract(
        model,
        loader,
        data.side(train_set)[0].gpu_transform,
        cfg.windows.precision,
        cfg.windows.rollout,
        embedding=cfg.embedding,
        shuffled=cfg.windows.shuffled,
    )
    windows = [d.windows for d in loader.dataset.datasets]
    windows_sha256 = hashlib.sha256(json.dumps(windows).encode()).hexdigest()
    lat = Latents(
        **out,
        target=torch.from_numpy(target),
        episode=torch.from_numpy(episode),
        train=torch.from_numpy(is_train),
        target_names=[t.name for t in targets],
        target_angle=[bool(t.get("angle", False)) for t in targets],
        target_group=[t.get("group", "state") for t in targets],
        embedding=cfg.embedding,
        provenance={
            "identity": identity,
            "source": revision(),
            "device": cfg.device,
            "windows": windows,
            "windows_sha256": windows_sha256,
        },
    )
    with path.open("xb") as f:
        lat.save(f)
    return lat


def stamping(cfg, train, leaves=None):
    return pairs.stamping(
        OmegaConf.to_container(train.data, resolve=True), train.seed, cfg.tag_size, leaves
    )


def measure_pairs(cfg, train, model, ds):
    """Pair cosines: dataset frames stamped with the tag's colours, or the t_position scenes."""
    if cfg.pairs.suite == "t_position":
        frames, tag = stamping(cfg, train, stimuli.GOAL_LEAVES)
        return pairs.measure_t_position(model, frames, cfg.pairs.n, tag, cfg.device, cfg.seed)
    frames, tag = stamping(cfg, train)
    sample = pairs.sample_frames(frames, ds, cfg.pairs.n, cfg.seed, cfg.device)
    return pairs.measure(model, sample, tag, cfg.seed)


def measure_colour(cfg, train, model, ds):
    """Colour probe on dataset frames, each stamped with its own colour."""
    frames, tag = stamping(cfg, train)
    sample = pairs.sample_frames(frames, ds, cfg.colour.n, cfg.seed, cfg.device)
    return pairs.measure_colour(
        model, sample, tag, cfg.colour.kinds, cfg.colour.train_fraction, cfg.seed
    )


def measure_reversals(cfg, train, model, lat, ds, records_stem, weights_path):
    """Score the model on the Dino bank, with the readouts fitted on the latents, and write a record per family to a new
    numbered file, so that the results of an earlier call keep theirs."""
    path = Path(
        swm.data.utils.get_cache_dir(cfg.paths.data, "datasets"), f"{cfg.reversals.bank}.npz"
    )
    params = OmegaConf.to_container(cfg.reversals, resolve=True)
    params.pop("bank")
    scores, records = reversals.measure(
        model,
        lat,
        bank.load(path),
        ds.gpu_transform,
        ds.transform,
        OmegaConf.to_container(train.data.ids),
        OmegaConf.to_container(train.data.frames, resolve=True),
        checkpoint=f"{cfg.run}/{cfg.weights}",
        checkpoint_hash=None
        if cfg.weights == "random"
        else hashlib.sha256(weights_path.read_bytes()).hexdigest(),
        device=cfg.device,
        seed=cfg.seed,
        **params,
    )
    paths = (Path(f"{records_stem}_{i}.jsonl") for i in itertools.count())
    records_path = next(p for p in paths if not p.exists())
    with records_path.open("x") as f:
        f.writelines(json.dumps(record) + "\n" for record in records)
    return {**scores, "records": str(records_path)}


@hydra.main(version_base=None, config_path="../configs", config_name="measure")
def run(cfg):
    if cfg.get("pred_copy") and cfg.embedding != "projector":
        raise ValueError("pred_copy requires embedding=projector")
    run_dir = Path(swm.data.utils.get_cache_dir(cfg.paths.runs, sub_folder="checkpoints"), cfg.run)
    run_dir = run_dir.resolve()
    train = OmegaConf.load(run_dir / "config.yaml")
    train.data.dataset.cache_dir = cfg.paths.data

    identity = cache_identity(cfg, train, run_dir)
    live = needs_live_setup(cfg)
    model = None
    if not cfg.latents_path or live:
        if cfg.weights == "random":
            torch.manual_seed(cfg.seed)
            model = hydra.utils.instantiate(train.model)
        else:
            model = swm.wm.utils.load_pretrained(
                f"{cfg.run}/{cfg.weights}", cache_dir=cfg.paths.runs
            )
        model = model.to(cfg.device).eval().requires_grad_(False)
    torch.manual_seed(cfg.seed)
    stem = Path(cfg.weights).stem
    if cfg.embedding != "projector":
        stem = f"{stem}_{cfg.embedding}"
    latents_path = run_dir / f"{stem}_latents.pt"
    if not cfg.latents_path and latents_path.exists():
        paths = (run_dir / f"{stem}_latents_{i}.pt" for i in itertools.count(1))
        latents_path = next(p for p in paths if not p.exists())

    start = time.perf_counter()
    train_set = val_set = None
    if not cfg.latents_path or live:
        files = OmegaConf.select(cfg, "data.measure.files") or train.data.measure.get("files")
        train_set, val_set = build(train.data, train.seed, files)
    lat = get_latents(cfg, train, model, latents_path, train_set, val_set, identity)
    with parallel_config(n_jobs=cfg.probe_jobs):
        metrics = suite.run(lat, OmegaConf.to_container(cfg.metrics, resolve=True))
        if cfg.get("pred_copy"):
            metrics["pred_copy"] = predictor.measure(model, lat, **cfg.pred_copy)
        dataset = data.side(train_set)[0] if live else None
        if cfg.get("pairs"):
            metrics["pairs"] = measure_pairs(cfg, train, model, dataset)
        if cfg.get("colour"):
            metrics["colour_probe"] = measure_colour(cfg, train, model, dataset)
        if cfg.get("reversals"):
            metrics["reversals"] = measure_reversals(
                cfg,
                train,
                model,
                lat,
                dataset,
                run_dir / f"{stem}_reversals",
                run_dir / cfg.weights,
            )
    seconds = time.perf_counter() - start

    print(json.dumps(metrics, indent=1))
    record = {
        "weights": cfg.weights,
        "latents": str(cfg.latents_path or latents_path),
        "measure_seconds": round(seconds, 1),
        "config": OmegaConf.to_container(cfg, resolve=True),
        "metrics": metrics,
        "provenance": {
            "extraction": {
                "identity": lat.provenance["identity"],
                "source": lat.provenance["source"],
                "window_counts": [len(w) for w in lat.provenance["windows"]],
                "windows_sha256": lat.provenance["windows_sha256"],
            },
            "scoring": revision(),
        },
    }
    if cfg.wandb and train.wandb.enabled:
        import wandb

        # The public API merges these keys into the summary on the server, where they show up
        # about a minute later. A resumed wandb.init uploads its whole summary at exit, so two
        # measures in a row could drop the first one's keys.
        wb = train.wandb.config
        api_run = wandb.Api().run(f"{wb.entity}/{wb.project}/{wb.id}")
        if cfg.summary:
            api_run.summary.update(
                {f"{cfg.summary}/{name}": value for name, value in metrics.items()}
            )
        else:
            api_run.summary.update({f"measure/{stem}": metrics})

    # Written last, so a record in the file means the W&B summary was sent too.
    with (run_dir / cfg.results).open("a") as f:
        f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    run()
