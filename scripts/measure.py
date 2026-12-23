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
from pathlib import Path

import hydra
import numpy as np
import stable_worldmodel as swm
import torch
from joblib import parallel_config
from omegaconf import OmegaConf

from insight.data import reversals as bank
from insight.data.build import build
from insight.envs import dino
from insight.metrics import data, lamp, pairs, predictor, reversals, stimuli, suite
from insight.metrics.latents import Latents, extract


def held_identity(val_set, windows, seed):
    """Identity of sampled held rows, with only the native lamp bit excluded."""
    ds, episodes = data.side(val_set)
    sampled = data.sample_windows(
        ds, episodes, windows.frames, windows.min_frames, windows.start, windows.n_val, seed
    )
    rows = data.window_rows(ds, sampled, windows.frames)
    state = np.asarray(ds.get_col_data("state"))[rows].copy()
    state[..., dino.LAMP] = 0
    actions = np.asarray(ds.get_col_data("action"))[rows]
    digest = hashlib.sha256(str(sampled).encode())
    for value in (rows, state, actions):
        array = np.ascontiguousarray(value)
        digest.update(f"{array.dtype}|{array.shape}".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def get_latents(cfg, train, model, path, train_set, val_set):
    if cfg.latents_path:
        if cfg.get("lamp"):
            raise ValueError("lamp diagnostic requires fresh native latents")
        lat = Latents.load(cfg.latents_path)
        targets = OmegaConf.select(cfg, "data.measure.targets")
        if targets is not None and lat.target_names != [t.name for t in targets]:
            raise ValueError(f"{cfg.latents_path} target names do not match measure override")
        if lat.embedding != cfg.embedding:
            raise ValueError(f"{cfg.latents_path} stores {lat.embedding}, expected {cfg.embedding}")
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
    lat = Latents(
        **out,
        target=torch.from_numpy(target),
        episode=torch.from_numpy(episode),
        train=torch.from_numpy(is_train),
        target_names=[t.name for t in targets],
        target_angle=[bool(t.get("angle", False)) for t in targets],
        target_group=[t.get("group", "state") for t in targets],
        embedding=cfg.embedding,
    )
    lat.save(path)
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


def measure_lamp(cfg, train, model, lat, ds, records_stem, weights_path, held_identity):
    if cfg.weights == "random":
        raise ValueError("lamp diagnostic requires a frozen checkpoint")
    path = Path(swm.data.utils.get_cache_dir(cfg.paths.data, "datasets"), f"{cfg.lamp.bank}.npz")
    result = lamp.measure(
        model,
        lat,
        bank.load(path),
        ds.gpu_transform,
        ds.transform,
        OmegaConf.to_container(train.data.ids),
        OmegaConf.to_container(train.data.frames, resolve=True),
        cfg.device,
        cfg.lamp.batch_size,
    )
    frame_identity = OmegaConf.to_container(train.data.frames, resolve=True)
    result["arm"] = frame_identity["kwargs"].pop("lamp")
    result["frame_identity"] = frame_identity
    action = ds.transform({"action": torch.tensor([[0.0], [1.0]])})["action"]
    pixels = {"pixels": torch.tensor([0.0, 0.5, 1.0], device=cfg.device).reshape(1, 1, 3, 1, 1)}
    for transform in ds.gpu_transform.transforms[1:]:
        pixels = transform(pixels)
    result["transform_identity"] = {
        "action": action.tolist(),
        "pixels": pixels["pixels"].cpu().tolist(),
    }
    result["recipe_identity"] = {
        key: OmegaConf.to_container(train[key], resolve=True)
        if OmegaConf.is_config(train[key])
        else train[key]
        for key in ("model", "loss", "seed", "optimizer", "schedule", "loader", "trainer")
    }
    result["sampling_identity"] = {
        "windows": OmegaConf.to_container(cfg.windows, resolve=True),
        "seed": cfg.seed,
    }
    result["held_identity"] = held_identity
    result["checkpoint"] = f"{cfg.run}/{cfg.weights}"
    result["checkpoint_sha256"] = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    result["train_config"] = OmegaConf.to_container(train, resolve=True)
    result["measure_config"] = OmegaConf.to_container(cfg, resolve=True)
    paths = (Path(f"{records_stem}_{i}.json") for i in itertools.count())
    output = next(p for p in paths if not p.exists())
    lamp.write_json(output, result)
    return {"records": str(output), "spread": result["spread"]}


def measure_decoded_feedback(cfg, train, model, ds, weights_path):
    """Export aligned native and decoded-image feedback artifacts for capped Dino."""
    if not cfg.get("decoded_feedback"):
        return None
    if cfg.weights == "random":
        raise ValueError("decoded_feedback requires a trained LeWM checkpoint")
    target = str(train.model.get("_target_", ""))
    if target != "stable_worldmodel.wm.lewm.LeWM":
        raise ValueError("decoded_feedback requires the pinned LeWM model")
    environment = str(train.data.frames.get("env", ""))
    if environment.lower() != "dino":
        raise ValueError("decoded_feedback requires the Dino environment")
    if train.data.dataset.get("frameskip", 1) != 1:
        raise ValueError("decoded_feedback requires frameskip=1")
    if train.wm.get("history_size") != 3 or train.model.predictor.get("num_frames") != 3:
        raise ValueError("decoded_feedback requires three-frame LeWM history")
    if (train.data.frames.kwargs or {}).get("lamp") not in (None, "off"):
        raise ValueError("decoded_feedback only supports lamp-off training frames")
    from insight.metrics.decoded_feedback import measure_decoded_feedback as export_feedback

    decoder_path = weights_path.parent / "decoder" / weights_path.name
    decoder = swm.wm.utils.load_pretrained(
        f"{cfg.run}/decoder/{cfg.weights}", cache_dir=cfg.paths.runs
    )
    bank_path = (
        Path(swm.data.utils.get_cache_dir(cfg.paths.data, sub_folder="datasets"))
        / f"{cfg.decoded_feedback.bank}.npz"
    )
    bank_data = bank.load(bank_path)
    if reversals.check_frames(train.data.frames, ["off"], bank_data) != "capped":
        raise ValueError("decoded_feedback requires capped Dino training frames")
    files = OmegaConf.select(cfg, "data.measure.files") or train.data.measure.get("files")
    out = Path(cfg.decoded_feedback.output or weights_path.parent / "decoded_feedback")
    return export_feedback(
        model,
        decoder,
        bank_data,
        ds.gpu_transform,
        ds.transform,
        OmegaConf.to_container(train.data.ids),
        split=cfg.decoded_feedback.split,
        families=cfg.decoded_feedback.families,
        device=cfg.device,
        batch_size=cfg.decoded_feedback.batch_size,
        output=out,
        provenance={
            "model_sha256": hashlib.sha256(weights_path.read_bytes()).hexdigest(),
            "decoder_sha256": hashlib.sha256(decoder_path.read_bytes()).hexdigest(),
            "bank_sha256": hashlib.sha256(bank_path.read_bytes()).hexdigest(),
            "measure_files": [str(Path(f)) for f in files] if files else None,
        },
    )


@hydra.main(version_base=None, config_path="../configs", config_name="measure")
def run(cfg):
    if cfg.get("pred_copy") and cfg.embedding != "projector":
        raise ValueError("pred_copy requires embedding=projector")
    run_dir = Path(swm.data.utils.get_cache_dir(cfg.paths.runs, sub_folder="checkpoints"), cfg.run)
    run_dir = run_dir.resolve()
    train = OmegaConf.load(run_dir / "config.yaml")
    train.data.dataset.cache_dir = cfg.paths.data

    if cfg.weights == "random":
        torch.manual_seed(cfg.seed)
        model = hydra.utils.instantiate(train.model)
    else:
        model = swm.wm.utils.load_pretrained(f"{cfg.run}/{cfg.weights}", cache_dir=cfg.paths.runs)
    model = model.to(cfg.device).eval().requires_grad_(False)
    torch.manual_seed(cfg.seed)
    stem = Path(cfg.weights).stem
    if cfg.embedding != "projector":
        stem = f"{stem}_{cfg.embedding}"
    latents_path = run_dir / f"{stem}_latents.pt"

    start = time.perf_counter()
    # a measure config may score other files than the run was trained to be measured on (validation)
    files = OmegaConf.select(cfg, "data.measure.files") or train.data.measure.get("files")
    train_set, val_set = build(train.data, train.seed, files)
    lat = get_latents(cfg, train, model, latents_path, train_set, val_set)
    held = held_identity(val_set, cfg.windows, cfg.seed) if cfg.get("lamp") else None
    with parallel_config(n_jobs=cfg.probe_jobs):
        metrics = suite.run(lat, OmegaConf.to_container(cfg.metrics, resolve=True))
        if cfg.get("pred_copy"):
            metrics["pred_copy"] = predictor.measure(model, lat, **cfg.pred_copy)
        dataset = data.side(train_set)[0]
        if cfg.get("pairs"):
            metrics["pairs"] = measure_pairs(cfg, train, model, dataset)
        if cfg.get("colour"):
            metrics["colour_probe"] = measure_colour(cfg, train, model, dataset)
        if cfg.get("lamp"):
            metrics["lamp"] = measure_lamp(
                cfg,
                train,
                model,
                lat,
                dataset,
                run_dir / f"{stem}_lamp",
                run_dir / cfg.weights,
                held,
            )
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
        decoded = measure_decoded_feedback(cfg, train, model, dataset, run_dir / cfg.weights)
        if decoded is not None:
            metrics["decoded_feedback"] = {
                "manifest": decoded["manifest"],
                "records": len(decoded["records"]),
                "bank_digest": decoded["bank_digest"],
            }
    seconds = time.perf_counter() - start

    print(json.dumps(metrics, indent=1))
    record = {
        "weights": cfg.weights,
        "latents": str(cfg.latents_path or latents_path),
        "measure_seconds": round(seconds, 1),
        "config": OmegaConf.to_container(cfg, resolve=True),
        "metrics": metrics,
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
