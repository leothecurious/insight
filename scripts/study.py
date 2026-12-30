"""Run a study: every cell of ``configs/study/<study>.yaml`` as train.py and measure.py runs.

    uv run scripts/study.py run <study> cell=<cell> [seed=<n>] [overrides...]  # or run=<cell>_<seed>
    uv run scripts/study.py run <study> cell=<cell> --dry-run  # compare resolved recipes
    uv run scripts/study.py sweep <study> [--cells 'msl_*,pmsl_*'] [--seeds 0,1] [overrides...]

``run`` trains one run, records the final weights' sha256 and the code revision, then measures the weights
on each split the experiment's ``measure`` config names. Matching training and measurements are skipped;
unverifiable old results are preserved. A directory without
``train.ok`` is an interrupted run: it is moved to ``<runs>/interrupted/`` and the run restarts, unless it
holds the final weights (a failure between training and ``train.ok``), which are left for you to inspect;
add ``train.ok`` by hand only after checking them. Runs without study evidence must be moved aside before
repeating them. Full-state checkpoints are deleted after
training, so a study run cannot be resumed with ``resume=true``. A run that another invocation is training or
measuring is skipped. Trailing Hydra overrides go to train.py (``++trainer.max_steps=30`` for a smoke run);
``paths.*`` overrides go to measure.py too, which reads everything else from the run's saved config. Runs
are named ``<cell>_<seed>``; with ``--trial`` the run is a tuning trial named ``<cell>_<W&B run id>`` that
measures only the ``val`` split. Without a seed, ``run`` and ``--dry-run`` use the first seed the cell (or
else the study) lists.

Measure results land in the W&B summary as ``measure/<split>/<metric>`` (``measure/val/rollout_probe.r``).

``sweep`` creates a W&B grid sweep over the study's runs (cells x their seeds, or x ``--seeds``) and prints
the agent command, to run from the checkout; the agents schedule ``run`` and log it. Under an agent
(``WANDB_SWEEP_ID`` set) training logs to W&B, in the group named after the study unless ``wandb.config.group``
is given.
"""

import argparse
import fcntl
import fnmatch
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from functools import cache
from pathlib import Path

import wandb
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from insight.checkpoints import filename, load_config
from insight.provenance import cache_path, dataset_hashes, digest, input_hash

ROOT = Path(__file__).resolve().parents[1]


def resolved(config_name, overrides, action_dim=None):
    return resolved_config(config_name, config(config_name, overrides), action_dim)


def resolved_config(config_name, cfg, action_dim=None):
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    if config_name == "train" and OmegaConf.is_missing(cfg.model.action_encoder, "input_dim"):
        cfg.model.action_encoder.input_dim = (
            action_dim if action_dim is not None else "<derived from dataset at training>"
        )
    return normalized(config_name, OmegaConf.to_container(cfg, resolve=True))


def normalized(config, data):
    # Paths and logging do not define the experiment; dataset paths are interpolated separately.
    data.pop("paths", None)
    data.pop("wandb", None)
    data.pop("summary", None)
    data.pop("results", None)
    if config == "train":
        data.pop("measure", None)
        data.get("data", {}).get("dataset", {}).pop("cache_dir", None)
    return data


def differences(left, right, prefix=""):
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(left.keys() | right.keys()):
            path = f"{prefix}.{key}" if prefix else key
            if key not in left or key not in right:
                yield path, left.get(key, "<missing>"), right.get(key, "<missing>")
            else:
                yield from differences(left[key], right[key], path)
    elif left != right:
        yield prefix, left, right


def preview(study, name, seed, trial, extra):
    cell = study.cells[name]
    comparator = cell.get("comparator")
    print(f"{name}: {cell.get('intent', '<no intent specified>')}")
    if not comparator:
        print("No comparator specified")
        return
    if comparator not in study.cells:
        raise SystemExit(f"unknown comparator: {comparator}")
    current = resolved_config("train", plan(study, name, seed, trial, extra)[5])
    baseline = resolved_config("train", plan(study, comparator, seed, trial, extra)[5])
    for key in ("run", "series"):
        current.pop(key, None)
        baseline.pop(key, None)
    print(f"Compared with {comparator}:")
    for key, before, after in differences(baseline, current):
        print(f"  {key}: {before!r} -> {after!r}")


def cell_seeds(study, name):
    return study.cells[name].get("seeds", study.seeds)


def training_args(study, name, seed, trial, extra):
    cell = study.cells[name]
    if trial and "WANDB_RUN_ID" not in os.environ:
        raise SystemExit("--trial names the run by WANDB_RUN_ID: run it under a W&B sweep agent")
    run = f"{name}_{os.environ['WANDB_RUN_ID']}" if trial else f"{name}_{seed}"
    train = [
        f"run={run}",
        f"seed={seed}",
        f"+experiment={cell.experiment}",
        *cell.overrides,
        *cell.recipe,
        *(["wandb.enabled=true"] if "WANDB_SWEEP_ID" in os.environ else []),
        *extra,
    ]
    return run, train


def plan(study, name, seed, trial, extra):
    """Return the run name, directory, checkpoint, and train and measure arguments."""
    cell = study.cells[name]
    run, train = training_args(study, name, seed, trial, extra)
    cfg = config("train", train)
    measures = OmegaConf.select(cfg, "measure")
    if not measures:
        raise SystemExit(
            f"experiment {cell.experiment} names no measure configs: add `measure: {{<split>: <config>}}`"
            " to its base config"
        )
    if trial:
        # The test split stays held out from tuning.
        measures = {split: config for split, config in measures.items() if split == "val"}
        if not measures:
            raise SystemExit(
                f"experiment {cell.experiment} names no val measure config for --trial"
            )
    run_dir = (cache_path(cfg.paths.runs, "checkpoints") / run).resolve()
    epochs = cfg.trainer.max_epochs
    weights = filename(name, epochs, epochs)
    measure = {
        split: [
            f"run={run}",
            f"weights={weights}",
            f"+experiment={config}",
            f"summary=measure/{split}",
            *[o for o in extra if o.startswith("paths.")],
        ]
        for split, config in measures.items()
    }
    return run, run_dir, weights, train, measure, cfg


def call(script, args, *, log_to_stderr=False):
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script), *args],
        check=True,
        cwd=ROOT,
        stdout=sys.stderr if log_to_stderr else None,
    )


def training_proof(run_dir, recipe, weights_digest, inputs, texture):
    return {
        "recipe": recipe,
        "inputs": inputs,
        "texture_sha256": texture,
        "weights_sha256": weights_digest,
        "config_sha256": digest(run_dir / "config.yaml"),
        "model_config_sha256": digest(run_dir / "config.json"),
    }


def config(name, overrides):
    import stable_pretraining  # noqa: F401  # registers the resolvers used by train.py

    with initialize_config_dir(str(ROOT / "configs"), version_base=None):
        return compose(name, overrides)


def training_inputs(run_dir, cfg, hash_file):
    records = (run_dir / "provenance.jsonl").read_text().splitlines()
    recorded = [json.loads(line)["inputs"] for line in records]
    if not recorded:
        raise ValueError("missing training provenance")
    current = dataset_hashes(cfg.data, cfg.paths.data, hash_file=hash_file)
    # The configured names and their roles are in the recipe; paths may move.
    if any(list(segment.values()) != list(current.values()) for segment in recorded):
        raise ValueError("training data differs from recorded provenance")
    return list(recorded[0].values())


def measurement_identity(cfg, train, run_dir, weights_digest, hash_file, extraction=None):
    if __package__:
        from . import measure as measurement
    else:
        import measure as measurement

    sections = measurement.check_decoded_feedback_sections(cfg)
    measurement.check_saved_validation(cfg, train)
    settings = normalized("measure", OmegaConf.to_container(cfg, resolve=True))
    export_only = bool(
        cfg.get("decoded_feedback")
        and OmegaConf.select(cfg, "data.measure.files") is None
        and not any(
            cfg.get(key) for key in ("metrics", "pred_copy", "reversals", "lamp", "pairs", "colour")
        )
    )
    # Export-only paths are always rerun; in particular choice-only exports must not
    # hash held sections of the bank.
    if export_only or cfg.latents_path:
        return {"settings": settings, "weights_sha256": weights_digest}, False
    extraction = extraction or measurement.cache_identity(cfg, train, run_dir, hash_file=hash_file)
    extraction["inputs"] = list(extraction["inputs"].values())
    banks = {}
    for key in ("reversals", "lamp", "decoded_feedback"):
        value = cfg.get(key)
        if value and not (key == "decoded_feedback" and sections == "choice"):
            banks[key] = next(iter(input_hash(f"{value.bank}.npz", cfg.paths.data).values()))
    if cfg.get("decoded_feedback"):
        decoder = run_dir / "decoder"
        banks["decoder"] = [digest(decoder / cfg.weights), digest(decoder / "config.json")]
    identity = {
        "settings": settings,
        "weights_sha256": weights_digest,
        "extraction": extraction,
        "banks": banks,
    }
    return json.loads(json.dumps(identity)), sections != "choice"


def valid_measurement(record, weights, settings):
    return (
        record["weights"] == weights
        and isinstance(record["metrics"], dict)
        and bool(record["metrics"])
        and normalized("measure", record["config"]) == settings
    )


@contextmanager
def locked(tag, run_dir, *, skip=False):
    lock = run_dir.with_name(f"{tag}.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if not skip:
                raise ValueError(f"run is locked: {tag}") from None
            yield False
            return
        yield True


def run(study, name, seed, trial, extra):
    tag, run_dir, weights, train, measure, train_cfg = plan(study, name, seed, trial, extra)
    with locked(tag, run_dir, skip=True) as acquired:
        if not acquired:
            print(f"skipped {tag}: another process holds {run_dir.with_name(tag + '.lock')}")
            return
        finish(tag, run_dir, weights, train, measure, train_cfg)


def finish(
    tag,
    run_dir,
    weights,
    train,
    measure,
    train_cfg,
    *,
    require_trained=False,
    training_only=False,
    log_to_stderr=False,
):
    hash_file = cache(digest)
    recipe = resolved_config("train", train_cfg)
    if __package__:
        from .measure import texture_digest
    else:
        from measure import texture_digest

    if recipe.get("resume"):
        raise SystemExit("study runs cannot use resume=true")
    evidence = run_dir / "study_train.json"
    pending = run_dir / "study_launch.json"
    finished = (run_dir / "train.ok").exists()
    final_checkpoint = run_dir / "final_checkpoint.txt"
    if final_checkpoint.exists():
        weights = final_checkpoint.read_text().strip()
    has_weights = (run_dir / weights).exists()
    if finished and not has_weights:
        raise SystemExit(f"skipped {tag}: {run_dir} has train.ok but not {weights}")
    if has_weights and not finished:
        raise SystemExit(
            f"skipped {tag}: {run_dir} has {weights} but no train.ok; inspect it, then add train.ok"
            " or move the directory away"
        )
    if finished:
        weights_digest = hash_file(run_dir / weights)
        recovering = not evidence.exists() and pending.exists()
        if recovering:
            try:
                launch = json.loads(pending.read_text())
                saved = normalized(
                    "train",
                    OmegaConf.to_container(OmegaConf.load(run_dir / "config.yaml"), resolve=True),
                )
            except (OSError, ValueError) as exc:
                raise SystemExit(f"{tag}: invalid recovery evidence {pending}") from exc
            expected = resolved("train", train, saved["model"]["action_encoder"]["input_dim"])
            if launch["recipe"] != recipe or saved != expected:
                raise SystemExit(f"{tag}: recovery recipe differs from {pending}")
            checksum = run_dir / "weights.sha256"
            revision = run_dir / "revision"
            if checksum.exists():
                if checksum.read_text().split()[:1] != [weights_digest]:
                    raise SystemExit(f"{tag}: existing checksum differs from weights")
            else:
                checksum.write_text(f"{weights_digest}  {run_dir / weights}\n")
            if revision.exists():
                if revision.read_text() != launch["revision"]:
                    raise SystemExit(f"{tag}: existing revision differs from launch")
            else:
                revision.write_text(launch["revision"])
        else:
            try:
                recorded = json.loads(evidence.read_text())
            except (OSError, ValueError) as exc:
                raise SystemExit(
                    f"{tag}: missing or invalid {evidence}; inspect and move the run aside"
                ) from exc
        if not recovering and recorded.get("recipe") != recipe:
            raise SystemExit(f"{tag}: training recipe differs from {evidence}")
        if __package__:
            from .measure import check_saved_validation
        else:
            from measure import check_saved_validation
        for args in measure.values():
            measure_cfg = config("measure", args)
            saved_train = load_config(
                measure_cfg.paths.runs, measure_cfg.run, measure_cfg.paths.data
            )
            check_saved_validation(measure_cfg, saved_train)
        texture = texture_digest(OmegaConf.to_container(train_cfg.data, resolve=True))
        try:
            inputs = training_inputs(run_dir, train_cfg, hash_file)
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise SystemExit(f"{tag}: invalid or changed training inputs: {exc}") from exc
        wood = (recipe["data"]["frames"].get("nuisance") or {}).get("wood")
        pinned_texture = bool(wood and wood.get("sha256") == texture)
        if (
            recovering
            and launch.get("texture_sha256") != texture
            and not ("texture_sha256" not in launch and pinned_texture)
        ):
            raise SystemExit(f"{tag}: recovery training texture differs from launch")
        proof = training_proof(run_dir, recipe, weights_digest, inputs, texture)
        if recovering:
            evidence.write_text(json.dumps(proof))
            pending.unlink()
        elif recorded != proof:
            legacy = {
                key: proof[key]
                for key in ("recipe", "weights_sha256", "config_sha256", "model_config_sha256")
            }
            if (texture is not None and not pinned_texture) or recorded != legacy:
                raise SystemExit(f"{tag}: training recipe or weights differ from {evidence}")
            evidence.write_text(json.dumps(proof))
    if not finished and require_trained:
        raise SystemExit(f"{tag}: completed verified training is required")
    if not finished:
        texture = texture_digest(OmegaConf.to_container(train_cfg.data, resolve=True))
        if run_dir.exists():
            # train.py refuses an existing directory.
            aside = run_dir.parents[1] / "interrupted" / f"{tag}-{int(time.time())}"
            aside.parent.mkdir(parents=True, exist_ok=True)
            run_dir.rename(aside)
        # Read before training: a failure after it would leave a finished run without train.ok.
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True)
        os.environ["INSIGHT_STUDY_LAUNCH"] = json.dumps(
            {"recipe": recipe, "revision": revision, "texture_sha256": texture}
        )
        try:
            if log_to_stderr:
                call("train.py", train, log_to_stderr=True)
            else:
                call("train.py", train)
        finally:
            del os.environ["INSIGHT_STUDY_LAUNCH"]
        weights = final_checkpoint.read_text().strip()
        weights_digest = digest(run_dir / weights)
        (run_dir / "weights.sha256").write_text(f"{weights_digest}  {run_dir / weights}\n")
        (run_dir / "revision").write_text(revision)
        try:
            inputs = training_inputs(run_dir, train_cfg, hash_file)
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise SystemExit(f"{tag}: invalid or changed training inputs: {exc}") from exc
        evidence.write_text(
            json.dumps(training_proof(run_dir, recipe, weights_digest, inputs, texture))
        )
        step_files = list(run_dir.glob(f"{train_cfg.series}_step_*.pt"))
        if step_files:
            paths = [*step_files, run_dir / "config.json"]
            for module in train_cfg.loss.get("modules", {}):
                paths.append(run_dir / module / "config.json")
                paths.extend((run_dir / module / path.name) for path in step_files)
            if any(not path.is_file() for path in paths):
                raise SystemExit(f"{tag}: missing step checkpoint or sidecar")
            (run_dir / "study_checkpoints.json").write_text(
                json.dumps(
                    {str(path.relative_to(run_dir)): digest(path) for path in paths}, sort_keys=True
                )
                + "\n"
            )
        (run_dir / "train.ok").touch()
        pending.unlink()
        # The full-state checkpoints only serve resuming a training by hand.
        for checkpoints in run_dir.glob("spt/runs/*/*/*/checkpoints"):
            shutil.rmtree(checkpoints)
    if training_only:
        return weights
    measure = {
        split: [f"weights={weights}" if arg.startswith("weights=") else arg for arg in args]
        for split, args in measure.items()
    }
    for split, args in measure.items():
        measure_cfg = config("measure", args)
        saved_train = load_config(measure_cfg.paths.runs, measure_cfg.run, measure_cfg.paths.data)
        settings = normalized("measure", OmegaConf.to_container(measure_cfg, resolve=True))
        candidates = [
            run_dir / f"measure_{split}.jsonl",
            *sorted(run_dir.glob(f"measure_{split}_*.jsonl")),
        ]
        identity = None
        reusable = False
        if any(result.with_suffix(".ok").exists() for result in candidates):
            identity, reusable = measurement_identity(
                measure_cfg, saved_train, run_dir, weights_digest, hash_file
            )
        for result in candidates:
            try:
                proof = json.loads(result.with_suffix(".ok").read_text())
                record = json.loads(result.read_text())
                if (
                    reusable
                    and proof == {**identity, "result_sha256": digest(result)}
                    and valid_measurement(record, weights, settings)
                ):
                    break
            except (OSError, ValueError, KeyError, TypeError):
                pass
        else:
            result = run_dir / f"measure_{split}.jsonl"
            i = 0
            while result.exists() or result.with_suffix(".ok").exists():
                result = run_dir / f"measure_{split}_{i}.jsonl"
                i += 1
            embedding = settings["embedding"]
            stem = Path(weights).stem + (f"_{embedding}" if embedding != "projector" else "")
            latents = run_dir / f"{stem}_latents.pt"
            if latents.exists():
                raise SystemExit(f"{tag}: move existing {latents} before measurement")
            result.touch(exist_ok=False)
            try:
                if log_to_stderr:
                    call("measure.py", [*args, f"results={result.name}"], log_to_stderr=True)
                else:
                    call("measure.py", [*args, f"results={result.name}"])
                record = json.loads(result.read_text())
                if not valid_measurement(record, weights, settings):
                    raise ValueError("missing weights or metrics")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise SystemExit(f"invalid measurement {result}: {exc}") from exc
            finally:
                latents.unlink(missing_ok=True)
            if identity is None:
                extraction = (record.get("provenance", {}).get("extraction") or {}).get("identity")
                identity, reusable = measurement_identity(
                    measure_cfg, saved_train, run_dir, weights_digest, hash_file, extraction
                )
            if reusable:
                result.with_suffix(".ok").write_text(
                    json.dumps({**identity, "result_sha256": digest(result)})
                )


def sweep(study_name, study, cells, seeds, extra):
    # One parameter enumerates the runs, since a cell x seed grid cannot give cells their own seeds.
    runs = [
        f"{name}_{seed}"
        for name in study.cells
        if any(fnmatch.fnmatch(name, pattern) for pattern in cells)
        for seed in seeds or cell_seeds(study, name)
    ]
    # Only wandb settings decide where the sweep lives, so other overrides need no experiment to compose.
    wandb_overrides = [o for o in extra if o.lstrip("+").startswith("wandb.")]
    with initialize_config_dir(str(ROOT / "configs"), version_base=None):
        target = compose("train", wandb_overrides).wandb.config
    # The agent's own interpreter runs the study, and a group given on the command line wins.
    given = any(o.lstrip("+").startswith("wandb.config.group=") for o in wandb_overrides)
    group = [] if given else [f"+wandb.config.group={study_name}"]
    config = {
        "name": study_name,
        "method": "grid",
        "parameters": {"run": {"values": runs}},
        "command": [
            "${env}",
            "${interpreter}",
            "scripts/study.py",
            "run",
            study_name,
            "${args_no_hyphens}",
            *group,
            *extra,
        ],
    }
    sweep_id = wandb.sweep(config, entity=target.entity, project=target.project)
    print(
        f"CUDA_VISIBLE_DEVICES=<i> uv run --project . wandb agent {target.entity}/{target.project}/{sweep_id}"
    )


def main():
    if __package__:
        from . import results
    else:
        import results

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("run")
    p.add_argument("study")
    p.add_argument("--trial", action="store_true")
    p.add_argument(
        "--dry-run", action="store_true", help="show resolved differences from comparator"
    )
    p = commands.add_parser("sweep")
    p.add_argument("study")
    p.add_argument("--cells", default="*", type=lambda s: s.split(","))
    p.add_argument(
        "--seeds",
        type=lambda s: [int(x) for x in s.split(",")],
        help="seeds to run for every selected cell instead of the cells' own",
    )
    for command in ("analyze", "measure", "reproduce"):
        results.add_arguments(commands.add_parser(command))
    args, overrides = parser.parse_known_args()
    if args.command in ("analyze", "measure", "reproduce"):
        if overrides:
            parser.error(f"unrecognized arguments: {overrides}")
        return results.main(args.command, args)
    study = OmegaConf.load(ROOT / "configs" / "study" / f"{args.study}.yaml")
    if args.command == "sweep":
        sweep(args.study, study, args.cells, args.seeds, overrides)
        return
    # W&B passes a sweep's parameters as key=value, so the run is given that way: run=<cell>_<seed> from
    # a study sweep, cell=<cell> [seed=<n>] from a tuning sweep or by hand.
    keys = ("cell=", "seed=", "run=")
    ids = dict(o.split("=", 1) for o in overrides if o.startswith(keys))
    extra = [o for o in overrides if not o.startswith(keys)]
    if "run" in ids:
        ids["cell"], ids["seed"] = ids["run"].rsplit("_", 1)
    if ids.get("cell") not in study.cells:
        raise SystemExit(
            f"give cell=<cell> or run=<cell>_<seed>, a cell of {args.study}: {ids.get('cell')}"
        )
    seed = int(ids["seed"] if "seed" in ids else cell_seeds(study, ids["cell"])[0])
    if args.dry_run:
        preview(study, ids["cell"], seed, args.trial, extra)
    else:
        run(study, ids["cell"], seed, args.trial, extra)


if __name__ == "__main__":
    main()
