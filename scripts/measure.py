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
import numpy as np
import stable_worldmodel as swm
import torch
from joblib import parallel_config
from omegaconf import OmegaConf

from insight.checkpoints import load_config
from insight.checkpoints import run_dir as checkpoint_dir
from insight.data import reversals as bank
from insight.data.build import build
from insight.data.frames import frame_columns
from insight.envs import dino
from insight.metrics import data, lamp, pairs, predictor, reversals, stimuli, suite
from insight.metrics.decoded_feedback import validate_sections
from insight.metrics.latents import Latents, extract
from insight.provenance import append_record, dataset_hashes, digest, revision, source_digest


def check_saved_validation(cfg, train):
    val = OmegaConf.select(train, "data.split.val.name")
    files = OmegaConf.select(cfg, "data.measure.files")
    if (
        OmegaConf.select(train, "data.frames.env") == "Dino"
        and val
        and Path(val).name == "dino_test.h5"
        and not (files and len(files) > 1 and Path(files[1]).name == "dino_test.h5")
    ):
        raise ValueError(
            "Saved Dino validation selects dino_test.h5; explicitly select it as the held "
            "measurement file or use a saved config with development validation"
        )


def measure_config(cfg, train):
    check_saved_validation(cfg, train)
    measure = OmegaConf.merge(train.data.measure, OmegaConf.select(cfg, "data.measure") or {})
    measure.files = measure.get("files") or train.data.measure.get("files") or None
    override = OmegaConf.select(cfg, "data.measure.files")
    if (
        OmegaConf.select(train, "data.frames.env") == "Dino"
        and not override
        and measure.files
        and Path(measure.files[1]).name == "dino_test.h5"
    ):
        raise ValueError(
            "Saved Dino config selects dino_test.h5; explicitly select data.measure.files "
            "or an experiment preset before measurement"
        )
    return measure


def texture_digest(data_cfg):
    texture = (data_cfg["frames"].get("nuisance") or {}).get("wood")
    value = digest(Path(texture["texture"]).expanduser()) if texture else None
    if texture and texture.get("sha256") and value != texture["sha256"]:
        raise ValueError("wood texture does not match configured sha256")
    return value


def package_versions():
    versions = {}
    for name in ("torch", "numpy", "stable-worldmodel", "stable-pretraining", "stable-envs"):
        package = distribution(name)
        versions[name] = (package.version, package.read_text("direct_url.json"))
    return versions


def cache_identity(cfg, train, run_dir, hash_file=digest):
    """Identify extraction inputs; probe choices do not change the extracted tensors."""
    data_cfg = OmegaConf.to_container(train.data, resolve=True)
    data_cfg["measure"] = OmegaConf.to_container(measure_config(cfg, train), resolve=True)
    data_cfg["dataset"].pop("cache_dir", None)
    inputs = dataset_hashes(
        data_cfg, cfg.paths.data, data_cfg["measure"].get("files") or [], hash_file=hash_file
    )
    weights = (
        {"random_model": OmegaConf.to_container(train.model, resolve=True), "seed": cfg.seed}
        if cfg.weights == "random"
        else {
            "sha256": hash_file(run_dir / cfg.weights),
            "model_config": hash_file(run_dir / "config.json"),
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
        "lock_sha256": hash_file(Path(__file__).resolve().parents[1] / "uv.lock"),
        "texture_sha256": texture_digest(data_cfg),
        "device": cfg.device,
        "versions": package_versions(),
    }


def needs_live_setup(cfg):
    """Add diagnostics here when they require a live model or dataset."""
    return any(
        cfg.get(name)
        for name in ("pred_copy", "pairs", "colour", "reversals", "decoded_feedback", "lamp")
    )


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
    h = hashlib.sha256(str(sampled).encode())
    for value in (rows, state, actions):
        array = np.ascontiguousarray(value)
        h.update(f"{array.dtype}|{array.shape}".encode())
        h.update(array.tobytes())
    return h.hexdigest()


def get_latents(cfg, train, model, path, train_set, val_set, identity):
    if cfg.latents_path:
        if cfg.get("lamp"):
            raise ValueError("lamp diagnostic requires fresh native latents")
        lat = Latents.load(cfg.latents_path)
        if not lat.provenance or lat.provenance.get("identity") != identity:
            raise ValueError(
                f"{cfg.latents_path} is legacy or does not match the extraction inputs; "
                "remove latents_path to extract a new verified cache"
            )
        return lat

    measure = measure_config(cfg, train)
    columns = frame_columns(train.data.frames, train.data.ids, train.data.frames.get("nuisance"))
    loader, target, episode, is_train = data.windows_loader(
        train_set, val_set, columns, measure, cfg.windows, cfg.seed
    )
    targets = measure.targets
    transfer = any(
        metric.name in ("transfer_probe", "representation_probe") for metric in cfg.metrics
    )
    split_files = data.split_identity(loader, train.data.ids.episode) if transfer else None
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
            "split_files": split_files,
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


def measure_reversals(cfg, train, model, lat, ds, records_stem, checkpoint_hash):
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
        checkpoint_hash=checkpoint_hash,
        device=cfg.device,
        seed=cfg.seed,
        **params,
    )
    paths = (Path(f"{records_stem}_{i}.jsonl") for i in itertools.count())
    records_path = next(p for p in paths if not p.exists())
    with records_path.open("x") as f:
        f.writelines(json.dumps(record) + "\n" for record in records)
    return {**scores, "records": str(records_path)}


def measure_lamp(cfg, train, model, lat, ds, records_stem, checkpoint_hash, held_identity):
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
    result["checkpoint_sha256"] = checkpoint_hash
    result["train_config"] = OmegaConf.to_container(train, resolve=True)
    result["measure_config"] = OmegaConf.to_container(cfg, resolve=True)
    paths = (Path(f"{records_stem}_{i}.json") for i in itertools.count())
    output = next(p for p in paths if not p.exists())
    lamp.write_json(output, result)
    return {"records": str(output), "spread": result["spread"]}


def check_decoded_feedback_sections(cfg):
    feedback = cfg.get("decoded_feedback")
    if not feedback:
        return None
    sections = validate_sections(feedback.get("sections", "joint"))
    if sections == "choice" and (cfg.get("reversals") or cfg.get("lamp")):
        raise ValueError("choice export cannot run reversals or lamp diagnostics")
    return sections


def load_decoded_feedback_bank(path, sections):
    bank_data = bank.load(path, sections=["decision_capped"] if sections == "choice" else None)
    provenance = {"bank_sha256": digest(path)} if sections == "joint" else {}
    return bank_data, provenance


def measure_decoded_feedback(
    cfg, train, model, ds, weights_path, checkpoint_hash, files, inputs, sections
):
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
    from insight.metrics.decoded_feedback import measure_decoded_feedback as export_feedback

    decoder_path = weights_path.parent / "decoder" / weights_path.name
    decoder = swm.wm.utils.load_pretrained(
        f"{cfg.run}/decoder/{cfg.weights}", cache_dir=cfg.paths.runs
    )
    bank_path = (
        Path(swm.data.utils.get_cache_dir(cfg.paths.data, sub_folder="datasets"))
        / f"{cfg.decoded_feedback.bank}.npz"
    )
    bank_data, bank_provenance = load_decoded_feedback_bank(bank_path, sections)
    lamp = (train.data.frames.kwargs or {}).get("lamp") or "off"
    requested = cfg.decoded_feedback.get("display")
    if requested is not None and requested != lamp:
        raise ValueError(
            f"decoded_feedback display {requested} does not match training lamp {lamp}"
        )
    checked = ("decision",) if sections == "choice" else ("decision", "press")
    if reversals.check_frames(train.data.frames, [lamp], bank_data, sections=checked) != "capped":
        raise ValueError("decoded_feedback requires capped Dino training frames")
    return export_feedback(
        model,
        decoder,
        bank_data,
        ds.gpu_transform,
        ds.transform,
        OmegaConf.to_container(train.data.ids),
        split=cfg.decoded_feedback.split,
        sections=sections,
        families=cfg.decoded_feedback.families,
        device=cfg.device,
        batch_size=cfg.decoded_feedback.batch_size,
        output=Path(cfg.decoded_feedback.output or weights_path.parent / "decoded_feedback"),
        unique_output=not bool(cfg.decoded_feedback.output),
        lamp=lamp,
        provenance={
            "model_sha256": checkpoint_hash,
            "decoder_sha256": digest(decoder_path),
            **bank_provenance,
            "measure_files": [str(Path(f)) for f in files] if files else None,
            **({"training_inputs": inputs} if inputs is not None else {}),
        },
    )


@hydra.main(version_base=None, config_path="../configs", config_name="measure")
def run(cfg):
    sections = check_decoded_feedback_sections(cfg)
    if cfg.get("pred_copy") and cfg.embedding != "projector":
        raise ValueError("pred_copy requires embedding=projector")
    run_dir = checkpoint_dir(cfg.paths.runs, cfg.run)
    if (
        cfg.get("decoded_feedback")
        and cfg.decoded_feedback.output
        and Path(cfg.decoded_feedback.output).exists()
    ):
        raise FileExistsError(cfg.decoded_feedback.output)
    train = load_config(cfg.paths.runs, cfg.run, cfg.paths.data)
    check_saved_validation(cfg, train)
    if cfg.command_indicator is not None:
        if cfg.command_indicator != "off" or not train.data.frames.get("command_indicator"):
            raise ValueError("command_indicator=off requires an indicator-trained model")
        train.data.frames.command_indicator = "off"

    export_only = bool(
        cfg.get("decoded_feedback")
        and OmegaConf.select(cfg, "data.measure.files") is None
        and not any(
            (
                cfg.metrics,
                cfg.get("pred_copy"),
                cfg.get("reversals"),
                cfg.get("lamp"),
                cfg.get("pairs"),
                cfg.get("colour"),
            )
        )
    )
    if export_only and cfg.latents_path:
        raise ValueError("latents_path requires a latent-based measurement")
    if export_only and cfg.weights == "random":
        raise ValueError("decoded_feedback requires a trained LeWM checkpoint")
    identity = cache_identity(cfg, train, run_dir) if not export_only else None
    files = measure_config(cfg, train).files if not export_only else None
    inputs = None
    if export_only:
        data_cfg = OmegaConf.to_container(train.data, resolve=True)
        inputs = {
            "datasets": dataset_hashes(data_cfg, cfg.paths.data),
            "config_sha256": digest(run_dir / "config.yaml"),
            "texture_sha256": texture_digest(data_cfg),
            "model_config_sha256": digest(run_dir / "config.json"),
            "decoder_config_sha256": digest(run_dir / "decoder" / "config.json"),
            "source_sha256": source_digest(),
            "lock_sha256": digest(Path(__file__).resolve().parents[1] / "uv.lock"),
            "versions": package_versions(),
        }
    checkpoint_hash = (
        identity["weights"].get("sha256") if identity else digest(run_dir / cfg.weights)
    )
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
    if not export_only and not cfg.latents_path and latents_path.exists():
        paths = (run_dir / f"{stem}_latents_{i}.pt" for i in itertools.count(1))
        latents_path = next(p for p in paths if not p.exists())

    start = time.perf_counter()
    train_set = val_set = None
    if not cfg.latents_path or live:
        train_set, val_set = build(train.data, train.seed, files)
    lat = (
        get_latents(cfg, train, model, latents_path, train_set, val_set, identity)
        if not export_only
        else None
    )
    held = held_identity(val_set, cfg.windows, cfg.seed) if cfg.get("lamp") else None
    with parallel_config(n_jobs=cfg.probe_jobs):
        metrics = suite.run(lat, OmegaConf.to_container(cfg.metrics, resolve=True)) if lat else {}
        if cfg.get("pred_copy"):
            metrics["pred_copy"] = predictor.measure(model, lat, **cfg.pred_copy)
        dataset = data.side(train_set)[0] if live else None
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
                checkpoint_hash,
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
                checkpoint_hash,
            )
        decoded = measure_decoded_feedback(
            cfg,
            train,
            model,
            dataset,
            run_dir / cfg.weights,
            checkpoint_hash,
            files,
            inputs,
            sections,
        )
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
        "latents": str(cfg.latents_path or latents_path) if lat else None,
        "measure_seconds": round(seconds, 1),
        "config": OmegaConf.to_container(cfg, resolve=True),
        "metrics": metrics,
        "provenance": {
            "extraction": (
                {
                    "identity": lat.provenance["identity"],
                    "source": lat.provenance["source"],
                    "window_counts": [len(w) for w in lat.provenance["windows"]],
                    "windows_sha256": lat.provenance["windows_sha256"],
                    **(
                        {
                            "windows": lat.provenance["windows"],
                            "split_files": lat.provenance["split_files"],
                        }
                        if "transfer_probe" in metrics
                        else {}
                    ),
                }
                if lat
                else None
            ),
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
            summary_key = f"measure/{stem}"
            if cfg.command_indicator == "off":
                summary_key += "_indicator_off"
            api_run.summary.update({summary_key: metrics})

    # Written last, so a record in the file means the W&B summary was sent too.
    append_record(run_dir / cfg.results, record)


if __name__ == "__main__":
    run()
