"""Small, content-based records for reproducible measurements."""

import hashlib
import os
import subprocess
from pathlib import Path


def digest(path):
    """Hash a file, or every named file in a directory, without loading it into memory."""
    path = Path(path)
    h = hashlib.sha256()
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"cannot identify empty input: {path}")
    for file in files:
        if path.is_dir():
            h.update(str(file.relative_to(path)).encode())
            h.update(b"\0")
        with file.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
    return h.hexdigest()


def hash_sources(root, files):
    h = hashlib.sha256()
    for file in sorted(files):
        h.update(str(file.relative_to(root)).encode())
        h.update(b"\0")
        h.update(file.read_bytes())
    return h.hexdigest()


def source_digest():
    """Identify the extraction code independently of repository checkout metadata."""
    root = Path(__file__).resolve().parents[1]
    files = [
        *sorted(
            p
            for p in (root / "insight").rglob("*.py")
            if "analysis" not in p.relative_to(root / "insight").parts
        ),
        root / "scripts" / "measure.py",
    ]
    return hash_sources(root, files)


def revision():
    root = Path(__file__).resolve().parents[1]

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(root), *args], text=True, stderr=subprocess.DEVNULL
        ).strip()

    try:
        return {"revision": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"revision": None, "dirty": None}


def cache_path(root, folder):
    from stable_worldmodel.utils import DEFAULT_CACHE_DIR

    return (
        Path(os.getenv("STABLEWM_HOME", str(DEFAULT_CACHE_DIR)) if root is None else root) / folder
    )


def dataset_files(data, cache_dir, files=()):
    """Resolve the training, split and extra dataset paths used by the data pipeline."""
    dataset = data["dataset"]
    cache_dir = dataset.get("cache_dir", cache_dir)
    names = [(dataset["name"], cache_dir)]
    if "val" in data["split"]:
        val = data["split"]["val"]
        names.append((val.get("name", dataset["name"]), val.get("cache_dir", cache_dir)))
    if view := data.get("inverse_view"):
        names.append((view["train"], cache_dir))
        names.append((view["val"], data["split"]["val"].get("cache_dir", cache_dir)))
    names.extend((name, cache_dir) for name in files)
    return [(name, cache_path(root, "datasets") / name) for name, root in names]


def dataset_hashes(data, cache_dir, files=(), hash_file=digest):
    """Hash the training, split and extra datasets used to construct a data pipeline."""
    paths = [path for _, path in dataset_files(data, cache_dir, files)]
    return {str(path): hash_file(path) for path in dict.fromkeys(paths)}


def append_record(path, record):
    import json

    with Path(path).open("a") as f:
        f.write(json.dumps(record) + "\n")


def input_hash(name, cache_dir):
    from stable_worldmodel.data.utils import get_cache_dir

    path = Path(get_cache_dir(cache_dir, "datasets")) / name
    return {str(path): digest(path)}
