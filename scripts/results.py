"""Run the selected study result from its verified records or checkpoints."""

import fcntl
import json
from pathlib import Path

from hydra.utils import instantiate
from omegaconf import OmegaConf

from insight.provenance import digest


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
        if chosen in results:
            matches.append((config, chosen, results[chosen]))
    if len(matches) != 1:
        raise ValueError(
            f"result selection {name!r} is missing or ambiguous; specify a study and --result"
        )
    return matches[0]


def safe_file(root, name):
    root = root.resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"invalid or missing artifact: {name}")
    return path


def archived(result, folder):
    records = {}
    for cell in result.cells:
        for seed in result.seeds:
            name = f"primary/s{seed}/{result.archive_names[cell]}.npz"
            path = safe_file(folder, name)
            if digest(path) != result.archive_inputs[name]:
                raise ValueError(f"archive hash mismatch: {name}")
            records.setdefault(cell, {}).setdefault(seed, {})["final"] = {
                "artifacts": {"predictions": path}
            }
    return records


def read_records(result, folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    records = {}
    for cell in result.cells:
        for seed in result.seeds:
            for checkpoint in result.checkpoints:
                entry = manifest[cell][str(seed)][checkpoint]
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
    return records


def produce(config, result, args, train, runner):
    if not args.data_root or not args.runs_root:
        raise ValueError("--data-root and --runs-root are required")
    data_root, runs_root = args.data_root.resolve(), args.runs_root.resolve()
    for name, expected in result.training_inputs.items():
        path = safe_file(data_root / "datasets", name)
        if digest(path) != expected:
            raise ValueError(f"training input hash mismatch: {name}")
    folder = args.records.resolve()
    if folder.exists():
        raise ValueError(f"records directory already exists: {folder}")
    folder.mkdir(parents=True)
    manifest = {}
    measurement = instantiate(result.measurement)
    extra = [f"paths.data={data_root}", f"paths.runs={runs_root}"]
    for cell in result.cells:
        for seed in result.seeds:
            tag, run_dir, weights, train_args, measure_args = runner.plan(
                config, cell, seed, False, extra
            )
            lock = run_dir.with_name(f"{tag}.lock")
            lock.parent.mkdir(parents=True, exist_ok=True)
            with lock.open("w") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise ValueError(f"run is locked: {tag}") from exc
                weights = runner.finish(
                    tag,
                    run_dir,
                    weights,
                    train_args,
                    measure_args,
                    require_trained=not train,
                    training_only=True,
                )
                for name, selector in result.checkpoints.items():
                    if selector != "final":
                        raise ValueError(f"unsupported checkpoint selector: {selector}")
                    checkpoint = run_dir / weights
                    output = folder / cell / str(seed) / name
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
                            "path": str(path.relative_to(folder)),
                            "sha256": digest(path),
                        }
                    entry["artifacts"] = artifacts
                    entry["weights_sha256"] = digest(checkpoint)
                    manifest.setdefault(cell, {}).setdefault(str(seed), {})[name] = entry
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return read_records(result, folder)


def add_arguments(parser):
    parser.add_argument("name")
    parser.add_argument("--result")
    parser.add_argument("--records", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--published", action="store_true")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--runs-root", type=Path)
    parser.add_argument("--output", type=Path)


def main(command, args, runner):
    config, name, result = select(args.name, args.result, runner.ROOT)
    args.records = args.records or Path("results") / name / "records"
    args.output = args.output or Path("results") / name / "analysis"
    if args.published:
        raise ValueError(f"no published bundle is configured for {name}")
    if command == "analyze":
        if (args.archive is None) == (args.records is None):
            raise ValueError("select exactly one of --archive or --records")
        records = (
            archived(result, args.archive) if args.archive else read_records(result, args.records)
        )
    else:
        if args.records is None or args.archive is not None:
            raise ValueError("provide a new --records directory")
        records = produce(config, result, args, train=command == "reproduce", runner=runner)
    analysis = instantiate(result.analysis)(records=records)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "analysis.json").write_text(
        json.dumps(analysis, indent=2, allow_nan=False) + "\n"
    )
    if result.get("render"):
        instantiate(result.render)(analysis=analysis, output_dir=args.output)
    print(json.dumps(analysis, indent=2, allow_nan=False))
