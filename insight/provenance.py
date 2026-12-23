"""Small, content-based records for reproducible measurements."""

import hashlib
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


def source_digest():
    """Identify the extraction code independently of repository checkout metadata."""
    root = Path(__file__).resolve().parents[1]
    files = [*sorted((root / "insight").rglob("*.py")), root / "scripts" / "measure.py"]
    h = hashlib.sha256()
    for file in files:
        h.update(str(file.relative_to(root)).encode())
        h.update(b"\0")
        h.update(file.read_bytes())
    return h.hexdigest()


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
