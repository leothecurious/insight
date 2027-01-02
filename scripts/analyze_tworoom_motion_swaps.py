"""Analyze the arrays emitted by tworoom_motion_swaps.py."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from insight.analysis.tworoom_motion_swaps import analyze, write_tables


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path, help="measurement .npz file")
    parser.add_argument("output", type=Path, help="new output directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = json.loads(args.input.with_suffix(".json").read_text())
    raw_sha256 = hashlib.sha256(args.input.read_bytes()).hexdigest()
    if receipt["raw_sha256"] != raw_sha256:
        raise ValueError("measurement array hash mismatch")
    with np.load(args.input, allow_pickle=False) as raw:
        result = analyze(raw)
    result["measurement"] = receipt
    (args.output / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    write_tables("tworoom-motion", result, args.output)


if __name__ == "__main__":
    main()
