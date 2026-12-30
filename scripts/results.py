"""Run named study results from verified records or checkpoints."""

import fcntl
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from importlib.metadata import distribution
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen

from hydra.utils import instantiate
from omegaconf import OmegaConf

from insight.provenance import dataset_files, digest, source_digest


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
            matches.append((config, chosen, results[chosen]))
    if len(matches) != 1:
        raise ValueError(f"result {name!r} is missing or ambiguous; specify a study and --result")
    return matches[0]


def seeds_for(config, result, cell, runner):
    return list(result.seeds) if "seeds" in result else list(runner.cell_seeds(config, cell))


def safe_file(root, name):
    root = root.resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"invalid or missing artifact: {name}")
    return path


def recipe(config, result, cell, seed, runner):
    _, overrides = runner.training_args(
        config, cell, seed, False, list(result.get("train_overrides", []))
    )
    return runner.resolved("train", overrides)


def identity(config, result, runner):
    keys = ("cells", "seeds", "checkpoints", "training_inputs", "train_overrides", "measurement")
    data = {
        key: OmegaConf.to_container(result[key], resolve=True)
        if OmegaConf.is_config(result[key])
        else result[key]
        for key in keys
        if key in result
    }
    data["recipes"] = {
        cell: {
            str(seed): recipe(config, result, cell, seed, runner)
            for seed in seeds_for(config, result, cell, runner)
        }
        for cell in result.cells
    }
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def read_records(config, result, folder, runner, *, allow_archive=False):
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["identity"] != identity(config, result, runner):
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
        seeds = seeds_for(config, result, cell, runner)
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
                    expected_recipe = recipe(config, result, cell, seed, runner)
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
    return manifest, records


def checkpoint_files(run_dir, selector, final):
    if selector == "final":
        name = final
    elif selector in ("step_0", "step_5000"):
        cfg = OmegaConf.load(run_dir / "config.yaml")
        name = f"{cfg.series}_{selector}.pt"
    else:
        raise ValueError(f"unsupported checkpoint selector: {selector}")
    files = [run_dir / name, run_dir / "config.json"]
    if selector != "final":
        cfg = OmegaConf.load(run_dir / "config.yaml")
        for module in cfg.loss.get("modules", {}):
            files.extend((run_dir / module / name, run_dir / module / "config.json"))
    if any(not p.is_file() for p in files):
        raise ValueError(f"missing checkpoint or sidecar: {name}")
    return files


def verified_revision(run_dir):
    revision = (run_dir / "revision").read_text().strip()
    segments = [
        json.loads(line) for line in (run_dir / "provenance.jsonl").read_text().splitlines()
    ]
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


def produce(config, result, args, train, runner):
    defaults = runner.config("train", []).paths
    data_root = args.data_root or (Path(defaults.data) if defaults.data else None)
    runs_root = args.runs_root or (Path(defaults.runs) if defaults.runs else None)
    if not data_root or not runs_root:
        raise ValueError(
            "configure paths.data and paths.runs, or provide --data-root and --runs-root"
        )
    data_root, runs_root = data_root.resolve(), runs_root.resolve()
    measurement = instantiate(result.measurement)
    if result.get("preflight"):
        instantiate(result.preflight)(data_root=data_root)
    extra = [
        *result.get("train_overrides", []),
        f"paths.data={data_root}",
        f"paths.runs={runs_root}",
    ]
    checked = {}
    for cell in result.cells:
        for seed in seeds_for(config, result, cell, runner):
            _, _, _, train_args, _ = runner.plan(config, cell, seed, False, extra)
            train_cfg = runner.config("train", train_args)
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
        envelope, existing = read_records(config, result, folder, runner)
        if envelope.get("measurement_dependencies") != dependencies:
            raise ValueError(
                "existing measurements were produced with different source or dependencies"
            )
    else:
        folder.parent.mkdir(parents=True, exist_ok=True)
    stage = None if existing else Path(tempfile.mkdtemp(prefix=".result-", dir=folder.parent))
    manifest = {}
    try:
        for cell in result.cells:
            for seed in seeds_for(config, result, cell, runner):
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
                    files = {
                        name: checkpoint_files(run_dir, selector, weights)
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
                    revision = verified_revision(run_dir)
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
                            "artifacts": artifacts,
                        }
        if existing:
            return existing
        envelope = {
            "identity": identity(config, result, runner),
            "measurement_source_sha256": dependencies["source_sha256"],
            "measurement_dependencies": dependencies,
            "records": manifest,
        }
        (stage / "manifest.json").write_text(json.dumps(envelope, indent=2, allow_nan=False) + "\n")
        read_records(config, result, stage, runner)
        stage.rename(folder)
        stage = None
        return read_records(config, result, folder, runner)[1]
    finally:
        if stage is not None:
            shutil.rmtree(stage)


def add_arguments(parser):
    parser.add_argument("name")
    parser.add_argument("--result")
    parser.add_argument("--records", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--archive-sha256")
    parser.add_argument("--published", action="store_true")
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--runs-root", type=Path)
    parser.add_argument("--output", type=Path)


def unpack_bundle(result, name, args, target):
    published = result.get("published")
    if not published or not published.get("sha256"):
        raise ValueError(f"no published bundle is configured for {name}")
    bundle = args.bundle or Path.home() / ".cache" / "insight" / "results" / f"{name}.zip"
    if not bundle.is_file():
        if args.bundle is not None:
            raise ValueError(f"missing explicit bundle: {bundle}")
        url = published.get("url")
        if not url or urlparse(url).scheme != "https":
            raise ValueError(f"missing cached bundle and pinned HTTPS URL: {name}")
        bundle.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=bundle.parent, prefix=".download-", delete=False
        ) as target_file:
            temporary = Path(target_file.name)
            try:
                with urlopen(url, timeout=30) as response:
                    if urlparse(response.geturl()).scheme != "https":
                        raise ValueError("bundle redirect must use HTTPS")
                    size = 0
                    while chunk := response.read(1024 * 1024):
                        size += len(chunk)
                        if size > 1024**3:
                            raise ValueError("bundle exceeds download limit")
                        target_file.write(chunk)
                target_file.flush()
                if digest(temporary) != published.sha256:
                    raise ValueError("downloaded bundle checksum mismatch")
                os.replace(temporary, bundle)
            finally:
                temporary.unlink(missing_ok=True)
    if digest(bundle) != published.sha256:
        raise ValueError(f"mismatched cached bundle: {bundle}")
    with zipfile.ZipFile(bundle) as archive:
        entries = archive.infolist()
        if len(entries) > 10000 or sum(item.file_size for item in entries) > 1024**3:
            raise ValueError("bundle exceeds extraction limits")
        for item in entries:
            path = (target / item.filename).resolve()
            if (
                not path.is_relative_to(target.resolve())
                or (item.external_attr >> 16) & 0o170000 == 0o120000
            ):
                raise ValueError(f"unsafe bundle entry: {item.filename}")
            if item.is_dir():
                path.mkdir(parents=True, exist_ok=True)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as source, path.open("xb") as dest:
                shutil.copyfileobj(source, dest)


def main(command, args, runner):
    config, name, result = select(args.name, args.result, runner.ROOT)
    if sum((args.archive is not None, args.records is not None, args.published)) > 1:
        raise ValueError("select only one of --archive, --records, or --published")
    if args.bundle and not args.published:
        raise ValueError("--bundle requires --published")
    if args.archive_sha256 and args.archive is None:
        raise ValueError("--archive-sha256 requires --archive")
    if args.result and not (runner.ROOT / "configs" / "study" / f"{args.name}.yaml").is_file():
        raise ValueError("--result requires a study name")
    if args.archive is None:
        args.records = args.records or Path("results") / name / "records"
    mode = "published" if args.published else "archive" if args.archive else "fresh"
    args.output = args.output or Path("results") / name / mode
    if command != "analyze" and (args.published or args.archive):
        raise ValueError("published and archived inputs are only for analyze")
    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".insight-bundle-", dir=args.output.parent
    ) as temporary:
        if args.published:
            unpack_bundle(result, name, args, Path(temporary))
            records = read_records(config, result, Path(temporary), runner, allow_archive=True)[1]
        elif command == "analyze":
            if args.archive:
                pin = args.archive_sha256 or result.get("archive_sha256")
                if not pin or digest(args.archive / "manifest.json") != pin:
                    raise ValueError("missing or mismatched archive manifest checksum")
                records = read_records(config, result, args.archive, runner, allow_archive=True)[1]
            else:
                records = read_records(config, result, args.records, runner)[1]
        else:
            records = produce(config, result, args, train=command == "reproduce", runner=runner)
        analysis = instantiate(result.analysis)(records=records)
        with tempfile.TemporaryDirectory(
            prefix=".insight-output-", dir=args.output.parent
        ) as staging:
            output = Path(staging)
            (output / "analysis.json").write_text(
                json.dumps(analysis, indent=2, allow_nan=False) + "\n"
            )
            if result.get("render"):
                instantiate(result.render)(analysis=analysis, output_dir=output)
            if args.output.exists():
                if not args.output.is_dir() or digest(output) != digest(args.output):
                    raise ValueError(f"output already exists and differs: {args.output}")
            else:
                output.rename(args.output)
        print(json.dumps(analysis, indent=2, allow_nan=False))
