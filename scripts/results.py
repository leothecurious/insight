"""Run named study results from verified records or checkpoints."""

import hashlib
import json
import shutil
import sys
import tempfile
from contextlib import redirect_stdout
from importlib.metadata import distribution
from pathlib import Path

from hydra.utils import instantiate
from omegaconf import OmegaConf

from insight.provenance import dataset_files, digest, hash_sources, source_digest
from insight.provenance import revision as source_revision

if __package__:
    from . import study as runner
else:
    import study as runner


def select(name, result_name, root):
    folder = root / "configs" / "study"
    direct = folder / f"{name}.yaml"
    candidates = [direct] if direct.is_file() else sorted(folder.glob("*.yaml"))
    matches = []
    for path in candidates:
        config = OmegaConf.load(path)
        results = config.get("results", {})
        chosen = result_name if direct.is_file() else name
        if chosen is None and len(results) == 1:
            chosen = next(iter(results))
        if chosen is not None and chosen in results:
            matches.append((config, chosen, results[chosen], path))
    if len(matches) != 1:
        raise ValueError(f"result {name!r} is missing or ambiguous; specify a study and --result")
    return matches[0]


def seeds_for(config, result, cell):
    return list(result.seeds) if "seeds" in result else list(runner.cell_seeds(config, cell))


def safe_file(root, name):
    root = root.resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"invalid or missing artifact: {name}")
    return path


def recipe(config, result, cell, seed):
    _, overrides = runner.training_args(
        config, cell, seed, False, list(result.get("train_overrides", []))
    )
    return runner.resolved("train", overrides)


def recipes_for(config, result):
    return {
        cell: {
            str(seed): recipe(config, result, cell, seed)
            for seed in seeds_for(config, result, cell)
        }
        for cell in result.cells
    }


def identity(config, result, recipes=None):
    keys = (
        "cells",
        "seeds",
        "checkpoints",
        "training_inputs",
        "train_overrides",
        "measurement",
        "checkpoint_modules",
    )
    data = {
        key: OmegaConf.to_container(result[key], resolve=True)
        if OmegaConf.is_config(result[key])
        else result[key]
        for key in keys
        if key in result
    }
    data["recipes"] = recipes if recipes is not None else recipes_for(config, result)
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def read_records(config, result, folder, *, allow_archive=False, pin=None, recipes=None):
    manifest_bytes = (folder / "manifest.json").read_bytes()
    manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
    if allow_archive and (not pin or manifest_digest != pin):
        raise ValueError("missing or mismatched archive manifest checksum")
    manifest = json.loads(manifest_bytes)
    if recipes is None:
        recipes = recipes_for(config, result)
    if manifest["identity"] != identity(config, result, recipes):
        raise ValueError("record manifest does not match the selected result")
    archived = manifest.get("kind") == "archived"
    if archived and not allow_archive:
        raise ValueError("archived evidence cannot be used for checkpoint reuse")
    if not archived and not manifest.get("measurement_source_sha256"):
        raise ValueError("missing measurement source identity")
    entries = manifest["records"]
    if set(entries) != set(result.cells):
        raise ValueError("record cells do not match the selected result")
    records = {}
    for cell in result.cells:
        seeds = seeds_for(config, result, cell)
        if set(entries[cell]) != {str(seed) for seed in seeds}:
            raise ValueError(f"record seeds do not match: {cell}")
        for seed in seeds:
            if set(entries[cell][str(seed)]) != set(result.checkpoints):
                raise ValueError(f"record checkpoints do not match: {cell} {seed}")
            for checkpoint in result.checkpoints:
                entry = entries[cell][str(seed)][checkpoint]
                if not entry["artifacts"] or not entry.get("weights_sha256"):
                    raise ValueError("missing artifact or checkpoint identity")
                if len(entry["revision"]) != 40:
                    raise ValueError("missing training revision")
                if archived:
                    if len(entry["config_sha256"]) != 64 or len(entry["weights_sha256"]) != 64:
                        raise ValueError("missing historical config or weights digest")
                else:
                    proof = entry["training_proof"]
                    expected_recipe = recipes[cell][str(seed)]
                    if proof["recipe"] != expected_recipe:
                        raise ValueError(f"training recipe mismatch: {cell} {seed}")
                    names = (
                        expected_recipe["data"]["dataset"]["name"],
                        expected_recipe["data"]["split"]["val"]["name"],
                    )
                    if proof["inputs"] != [result.training_inputs[name] for name in names]:
                        raise ValueError(f"training inputs mismatch: {cell} {seed}")
                    if (
                        result.checkpoints[checkpoint] == "final"
                        and proof["weights_sha256"] != entry["weights_sha256"]
                    ):
                        raise ValueError(f"training weights mismatch: {cell} {seed}")
                    if not entry["checkpoint_files"]:
                        raise ValueError("missing checkpoint files")
                artifacts = {}
                for name, artifact in entry["artifacts"].items():
                    path = safe_file(folder, artifact["path"])
                    if digest(path) != artifact["sha256"]:
                        raise ValueError(f"artifact hash mismatch: {path}")
                    artifacts[name] = path
                records.setdefault(cell, {}).setdefault(seed, {})[checkpoint] = {
                    **entry,
                    "artifacts": artifacts,
                }
    return manifest, records, manifest_digest


def checkpoint_files(run_dir, selector, final, modules=()):
    if selector == "final":
        name = final
    elif selector in ("step_0", "step_5000", "step_19530"):
        cfg = OmegaConf.load(run_dir / "config.yaml")
        name = f"{cfg.series}_{selector}.pt"
    else:
        raise ValueError(f"unsupported checkpoint selector: {selector}")
    files = [run_dir / name, run_dir / "config.json"]
    if selector != "final":
        cfg = OmegaConf.load(run_dir / "config.yaml")
        for module in cfg.loss.get("modules", {}):
            files.extend((run_dir / module / name, run_dir / module / "config.json"))
    for module in modules:
        if Path(module).name != module or module in (".", ".."):
            raise ValueError("invalid checkpoint module")
        files.extend((run_dir / module / name, run_dir / module / "config.json"))
    if any(not p.is_file() for p in files):
        raise ValueError(f"missing checkpoint or sidecar: {name}")
    return files


def verified_revision(run_dir, segments=None):
    revision = (run_dir / "revision").read_text().strip()
    segments = (
        segments
        if segments is not None
        else [json.loads(line) for line in (run_dir / "provenance.jsonl").read_text().splitlines()]
    )
    if (
        len(revision) != 40
        or not segments
        or any(
            segment.get("source", {}).get("revision") != revision
            or segment.get("source", {}).get("dirty") is not False
            for segment in segments
        )
    ):
        raise ValueError(f"unverifiable training revision: {run_dir.name}")
    return revision


def measurement_dependencies(root):
    if __package__:
        from .measure import package_versions
    else:
        from measure import package_versions

    versions = package_versions()
    for name in ("scikit-learn", "scipy", "h5py", "pillow", "torchvision"):
        package = distribution(name)
        versions[name] = (package.version, package.read_text("direct_url.json"))
    return json.loads(
        json.dumps(
            {
                "source_sha256": source_digest(),
                "lock_sha256": digest(root / "uv.lock"),
                "versions": versions,
            }
        )
    )


def plans_for(config, result, data_root, runs_root):
    extra = [*result.get("train_overrides", [])]
    if data_root:
        extra.append(f"paths.data={data_root}")
    if runs_root:
        extra.append(f"paths.runs={runs_root}")
    return [
        (cell, seed, runner.plan(config, cell, seed, False, extra))
        for cell in result.cells
        for seed in seeds_for(config, result, cell)
    ]


def produce(config, result, args, train, activity=None):
    if activity is None:
        activity = []
    defaults = runner.config("train", []).paths
    data_root = args.data_root or (Path(defaults.data) if defaults.data else None)
    runs_root = args.runs_root or (Path(defaults.runs) if defaults.runs else None)
    if not data_root or not runs_root:
        raise ValueError(
            "configure paths.data and paths.runs, or provide --data-root and --runs-root"
        )
    data_root, runs_root = data_root.resolve(), runs_root.resolve()
    plans = plans_for(config, result, data_root, runs_root)
    missing = [
        tag for _, _, (tag, run_dir, _, _, _, _) in plans if not (run_dir / "train.ok").is_file()
    ]
    if missing and args.records.exists():
        raise ValueError(
            "existing records require completed fits; restore the original runs: "
            + ", ".join(missing)
        )
    if missing and not train:
        raise ValueError(
            "completed fits are required; run reproduce or restore runs: " + ", ".join(missing)
        )
    if missing:
        source = source_revision()
        if source["revision"] is None or source["dirty"] is not False:
            raise ValueError(
                "training requires a clean, verifiable Git checkout; commit changes or use a clean checkout"
            )
    recipes = {}
    for cell, seed, (_, _, _, _, _, cfg) in plans:
        recipes.setdefault(cell, {})[str(seed)] = runner.resolved_config("train", cfg)
    measurement = instantiate(result.measurement)
    if result.get("preflight"):
        instantiate(result.preflight)(data_root=data_root)
    checked = {}
    for _, _, (_, _, _, _, _, train_cfg) in plans:
        for name, path in dataset_files(train_cfg.data, train_cfg.paths.data):
            if name not in result.training_inputs:
                raise ValueError(f"unregistered training input: {name}")
            path = path.resolve()
            if path not in checked:
                checked[path] = digest(path)
            actual = checked[path]
            if actual != result.training_inputs[name]:
                raise ValueError(f"training input hash mismatch: {name} ({path})")
    dependencies = measurement_dependencies(runner.ROOT)
    folder = args.records.resolve()
    existing = None
    if folder.exists():
        envelope, existing, manifest_digest = read_records(config, result, folder, recipes=recipes)
        if envelope.get("measurement_dependencies") != dependencies:
            raise ValueError(
                "existing measurements were produced with different source or dependencies"
            )
    else:
        folder.parent.mkdir(parents=True, exist_ok=True)
    stage = None if existing else Path(tempfile.mkdtemp(prefix=".result-", dir=folder.parent))
    manifest = {}
    try:
        for cell, seed, (tag, run_dir, weights, train_args, measure_args, train_cfg) in plans:
            with runner.locked(tag, run_dir):
                completed_before = (run_dir / "train.ok").exists()
                weights = runner.finish(
                    tag,
                    run_dir,
                    weights,
                    train_args,
                    measure_args,
                    train_cfg,
                    require_trained=not train or existing is not None,
                    training_only=True,
                    log_to_stderr=True,
                )
                activity.append(
                    {
                        "cell": cell,
                        "seed": seed,
                        "fit": "verified reuse" if completed_before else "trained",
                    }
                )
                files = {
                    name: checkpoint_files(
                        run_dir, selector, weights, result.get("checkpoint_modules", [])
                    )
                    for name, selector in result.checkpoints.items()
                }
                checkpoint_proof = run_dir / "study_checkpoints.json"
                hashes = {
                    str(path.relative_to(run_dir)): digest(path)
                    for group in files.values()
                    for path in group
                }
                if any(selector != "final" for selector in result.checkpoints.values()):
                    if not checkpoint_proof.is_file():
                        raise ValueError(f"missing checkpoint proof: {tag}")
                    saved = json.loads(checkpoint_proof.read_text())
                    if any(saved.get(path) != value for path, value in hashes.items()):
                        raise ValueError(f"mismatched checkpoint proof: {tag}")
                proof = json.loads((run_dir / "study_train.json").read_text())
                segments = [
                    json.loads(line)
                    for line in (run_dir / "provenance.jsonl").read_text().splitlines()
                ]
                revision = verified_revision(run_dir, segments)
                trackers = [segment.get("tracker") for segment in segments]
                for name, group in files.items():
                    checkpoint = group[0]
                    expected = {
                        "weights_sha256": digest(checkpoint),
                        "training_proof": proof,
                        "revision": revision,
                        "checkpoint_files": hashes,
                    }
                    if existing:
                        entry = existing[cell][seed][name]
                        if any(entry.get(k) != v for k, v in expected.items()):
                            raise ValueError(
                                f"existing record differs from verified run: {tag} {name}"
                            )
                        continue
                    output = stage / cell / str(seed) / name
                    output.mkdir(parents=True)
                    entry = measurement(
                        run_dir=run_dir,
                        checkpoint=checkpoint,
                        data_root=data_root,
                        output_dir=output,
                    )
                    artifacts = {}
                    for key, relative in entry["artifacts"].items():
                        path = safe_file(output, relative)
                        artifacts[key] = {
                            "path": str(path.relative_to(stage)),
                            "sha256": digest(path),
                        }
                    if not artifacts:
                        raise ValueError("measurement returned no artifacts")
                    manifest.setdefault(cell, {}).setdefault(str(seed), {})[name] = {
                        **entry,
                        **expected,
                        "tracker": trackers[-1] if trackers else None,
                        "artifacts": artifacts,
                    }
        if existing:
            activity.append({"measurements": "verified reuse"})
            return envelope, existing, manifest_digest
        envelope = {
            "identity": identity(config, result, recipes),
            "measurement_source_sha256": dependencies["source_sha256"],
            "measurement_dependencies": dependencies,
            "records": manifest,
        }
        (stage / "manifest.json").write_text(json.dumps(envelope, indent=2, allow_nan=False) + "\n")
        envelope, records, manifest_digest = read_records(config, result, stage, recipes=recipes)
        stage.rename(folder)
        for seeds in records.values():
            for checkpoints in seeds.values():
                for record in checkpoints.values():
                    record["artifacts"] = {
                        key: folder / path.relative_to(stage)
                        for key, path in record["artifacts"].items()
                    }
        activity.append({"measurements": "created"})
        stage = None
        return envelope, records, manifest_digest
    finally:
        if stage is not None:
            shutil.rmtree(stage)


def add_arguments(parser):
    parser.add_argument("name")
    parser.add_argument("--result")
    parser.add_argument("--records", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--archive-sha256")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--runs-root", type=Path)
    parser.add_argument("--output", type=Path)


def preview_fit(run_dir, result, fallback_weights):
    if not run_dir.is_dir():
        return "missing run"
    missing = [
        name
        for name in ("train.ok", "provenance.jsonl", "revision", "config.yaml", "config.json")
        if not (run_dir / name).is_file()
    ]
    if not (run_dir / "study_train.json").is_file():
        if (run_dir / "study_launch.json").is_file():
            missing.append("study_train.json (recovery evidence present)")
        else:
            missing.append("study_train.json")
    final_file = run_dir / "final_checkpoint.txt"
    final = fallback_weights
    if final_file.is_file():
        final = final_file.read_text().strip()
        if not final or Path(final).name != final:
            missing.append("valid final_checkpoint.txt")
            final = fallback_weights
    if not (run_dir / final).is_file():
        missing.append("completion checkpoint")
    for name, selector in result.checkpoints.items():
        try:
            checkpoint_files(run_dir, selector, final, result.get("checkpoint_modules", []))
        except (OSError, ValueError, KeyError, AttributeError):
            missing.append(f"{name} checkpoint or sidecars")
    if (
        any(selector != "final" for selector in result.checkpoints.values())
        and not (run_dir / "study_checkpoints.json").is_file()
    ):
        missing.append("study_checkpoints.json")
    return "missing " + ", ".join(missing) if missing else "candidate, unverified"


def preview(command, config, name, result, args):
    defaults = runner.config("train", []).paths
    data_root = args.data_root or (Path(defaults.data) if defaults.data else None)
    runs_root = args.runs_root or (Path(defaults.runs) if defaults.runs else None)
    print(f"{command} {name}: preview only; candidates are not verified")
    print(f"checkpoints: {dict(result.checkpoints)}")
    plans = plans_for(config, result, data_root, runs_root) if command != "analyze" else []
    if command != "analyze":
        print("training inputs (sha256):")
        paths = {}
        if data_root:
            for _, _, (_, _, _, _, _, cfg) in plans:
                for file, path in dataset_files(cfg.data, cfg.paths.data):
                    paths.setdefault(file, set()).add(path)
        for file, sha in result.training_inputs.items():
            candidates = paths.get(file, set())
            state = (
                ", ".join(
                    f"{path}: present, unverified" if path.is_file() else f"{path}: missing"
                    for path in sorted(candidates)
                )
                if candidates
                else "root not configured"
            )
            print(f"  {file}: {sha} ({state})")
        if result.get("preflight"):
            print("measurement inputs:")
            root = data_root or Path(".")
            for path in instantiate(result.preflight)(data_root=root, preview=True):
                state = (
                    ("present, unverified" if path.is_file() else "missing")
                    if data_root
                    else "root not configured"
                )
                print(f"  {path.relative_to(root)}: {state}")
    if command == "analyze":
        for cell in result.cells:
            for seed in seeds_for(config, result, cell):
                print(f"  {cell}, seed {seed}: not required for analysis")
    else:
        for cell, seed, (_, run_dir, weights, _, _, _) in plans:
            state = (
                preview_fit(run_dir, result, weights) if runs_root else "runs root not configured"
            )
            print(f"  {cell}, seed {seed}: {state}")
    folder = args.archive or args.records
    if folder and folder.is_dir():
        state = (
            "candidate, unverified"
            if (folder / "manifest.json").is_file()
            else "missing manifest.json"
        )
    else:
        state = "missing"
    print(f"records: {state}")


def analysis_settings(result):
    import inspect

    analyze = instantiate(result.analysis)
    bound = inspect.signature(analyze).bind(records=None)
    bound.apply_defaults()
    bound.arguments.pop("records")
    return {
        "target": result.analysis._target_,
        "arguments": OmegaConf.to_container(OmegaConf.create(dict(bound.arguments)), resolve=True),
    }


def analysis_source(root):
    from insight.provenance import revision

    files = [
        *root.glob("insight/**/*.py"),
        *root.glob("scripts/*.py"),
        *(
            p
            for p in root.glob("configs/**/*.yaml")
            if "local" not in p.relative_to(root / "configs").parts
        ),
        root / "pyproject.toml",
        root / "uv.lock",
    ]
    return {**revision(), "code_sha256": hash_sources(root, files)}


def existing_provenance(path, expected):
    try:
        actual = json.loads(path.read_text())
        if not isinstance(actual, dict):
            raise TypeError("expected an object")
        keys = (
            "result",
            "recipe",
            "records_manifest_sha256",
            "measurement_source_sha256",
            "analysis_parameters",
            "fits",
        )
        if any(actual.get(key) != expected[key] for key in keys):
            raise ValueError("manifest-derived fields differ")
        source = actual["analysis_source"]
        invocation = actual["invocation"]
        work = actual["work_performed"]
        if (
            set(source) != {"revision", "dirty", "code_sha256"}
            or len(source["code_sha256"]) != 64
            or bytes.fromhex(source["code_sha256"]).hex() != source["code_sha256"]
            or (
                source["revision"] is not None
                and (
                    len(source["revision"]) != 40
                    or bytes.fromhex(source["revision"]).hex() != source["revision"]
                )
            )
            or source["dirty"] not in (True, False, None)
            or invocation["mode"] not in ("analyze", "measure", "reproduce")
            or not isinstance(invocation["command"], str)
            or not invocation["command"]
            or not isinstance(work, list)
        ):
            raise ValueError("invalid generating metadata")
        if (
            source.get("revision") == expected["analysis_source"]["revision"]
            and source.get("dirty") is False
            and source["code_sha256"] != expected["analysis_source"]["code_sha256"]
            and expected["analysis_source"]["dirty"] is False
        ):
            raise ValueError("analysis source differs at the same clean revision")
        return actual
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"invalid existing provenance: {path}") from exc


def provenance(command, name, result, args, envelope, records, manifest_digest, activity, study):
    invocation = f"uv run scripts/study.py {command} {name}"
    if args.archive:
        invocation += ' --archive "$RECORDS"'
        if args.archive_sha256:
            invocation += f" --archive-sha256 {args.archive_sha256}"
    elif command == "analyze":
        invocation += ' --records "$RECORDS"'
    else:
        invocation += ' --data-root "$DATA_ROOT" --runs-root "$RUNS_ROOT"'
        if args.custom_records:
            invocation += ' --records "$RECORDS"'
    fits = []
    for cell, seeds in records.items():
        for seed, checkpoints in seeds.items():
            for checkpoint, record in checkpoints.items():
                fits.append(
                    {
                        "cell": cell,
                        "seed": seed,
                        "checkpoint": checkpoint,
                        "weights_sha256": record["weights_sha256"],
                        "training_revision": record["revision"],
                        "tracker": record.get("tracker"),
                    }
                )
    return {
        "result": name,
        "recipe": str(study.relative_to(runner.ROOT)),
        "invocation": {"mode": command, "command": invocation},
        "work_performed": activity,
        "records_manifest_sha256": manifest_digest,
        "measurement_source_sha256": envelope.get("measurement_source_sha256"),
        "analysis_source": analysis_source(runner.ROOT),
        "analysis_parameters": analysis_settings(result),
        "fits": fits,
    }


def main(command, args):
    config, name, result, study = select(args.name, args.result, runner.ROOT)
    if args.archive is not None and args.records is not None:
        raise ValueError("select only one of --archive or --records")
    if args.archive_sha256 and args.archive is None:
        raise ValueError("--archive-sha256 requires --archive")
    if args.result and not (runner.ROOT / "configs" / "study" / f"{args.name}.yaml").is_file():
        raise ValueError("--result requires a study name")
    args.custom_records = args.records is not None
    if args.archive is None:
        args.records = args.records or Path("results") / name / "records"
    mode = "archive" if args.archive else "fresh"
    args.output = args.output or Path("results") / name / mode
    if command != "analyze" and args.archive:
        raise ValueError("archived inputs are only for analyze")
    if args.dry_run:
        preview(command, config, name, result, args)
        return
    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    activity = [{"records": "verified"}] if command == "analyze" else []
    if command == "analyze":
        if args.archive:
            pin = args.archive_sha256 or result.get("archive_sha256")
            envelope, records, manifest_digest = read_records(
                config, result, args.archive, allow_archive=True, pin=pin
            )
        else:
            envelope, records, manifest_digest = read_records(config, result, args.records)
    else:
        with redirect_stdout(sys.stderr):
            envelope, records, manifest_digest = produce(
                config, result, args, train=command == "reproduce", activity=activity
            )
    analysis = instantiate(result.analysis)(records=records)
    with tempfile.TemporaryDirectory(prefix=".insight-output-", dir=args.output.parent) as staging:
        output = Path(staging)
        (output / "analysis.json").write_text(
            json.dumps(analysis, indent=2, allow_nan=False) + "\n"
        )
        from importlib import import_module

        tables = import_module(result.analysis._target_.rsplit(".", 1)[0]).write_tables

        tables(name, analysis, output)
        info = provenance(
            command, name, result, args, envelope, records, manifest_digest, activity, study
        )
        invocation = info["invocation"]["command"]
        (output / "provenance.json").write_text(json.dumps(info, indent=2) + "\n")
        output_reused = args.output.exists()
        if output_reused:
            old_provenance = args.output / "provenance.json"
            if (
                not args.output.is_dir()
                or not old_provenance.is_file()
                or {p.name for p in output.iterdir()} != {p.name for p in args.output.iterdir()}
                or any(
                    not (args.output / p.name).is_file()
                    or digest(p) != digest(args.output / p.name)
                    for p in output.iterdir()
                    if p.name != "provenance.json"
                )
            ):
                raise ValueError(f"output already exists and differs: {args.output}")
            info = existing_provenance(old_provenance, info)
        else:
            output.rename(args.output)
    print(json.dumps(analysis, indent=2, allow_nan=False))
    print(
        "Output:",
        args.output,
        "(verified existing)" if output_reused else "(created)",
        file=sys.stderr,
    )
    print("Invocation:", invocation, file=sys.stderr)
    print("Generating mode:", info["invocation"]["mode"], file=sys.stderr)
    print("Records manifest SHA-256:", info["records_manifest_sha256"], file=sys.stderr)
    print("Recipe:", info["recipe"], file=sys.stderr)
    source = info["analysis_source"]
    state = (
        "dirty" if source["dirty"] is True else "clean" if source["dirty"] is False else "unknown"
    )
    print("Analysis source:", source["revision"] or "unavailable", f"({state})", file=sys.stderr)
    print(
        "Measurement source SHA-256:",
        info["measurement_source_sha256"] or "unavailable",
        file=sys.stderr,
    )
    tracked = sum(bool(fit["tracker"]) for fit in info["fits"])
    print(
        "W&B:",
        tracked,
        "of",
        len(info["fits"]),
        "checkpoint records have trackers",
        file=sys.stderr,
    )
