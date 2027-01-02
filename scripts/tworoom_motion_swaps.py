"""Measure and analyze frozen TwoRoom motion-head swaps."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from insight.analysis.tworoom_motion_swaps import analyze, write_tables
from insight.metrics.tworoom_motion_swaps import measure
from insight.provenance import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("measure", help="replay the swaps from saved checkpoints")
    for name in ("bob", "steady", "receipt", "output"):
        sub.add_argument("--" + name, type=Path, required=True)
    sub.add_argument("--windows", type=int, choices=(8, 128), required=True)
    sub.add_argument("--seed", type=int, choices=(3072, 1, 2), required=True)
    sub = commands.add_parser("analyze", help="tabulate a saved 128-window measurement")
    sub.add_argument("input", type=Path, help="measurement .npz file")
    sub.add_argument("output", type=Path, help="new output directory")
    args = vars(parser.parse_args())

    if args.pop("command") == "measure":
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.manual_seed(20270101)
        measure(**args)
        return
    path, output = args["input"], args["output"]
    output.mkdir(parents=True, exist_ok=False)
    receipt = json.loads(path.with_suffix(".json").read_text())
    if receipt["raw_sha256"] != digest(path):
        raise ValueError("measurement array hash mismatch")
    with np.load(path, allow_pickle=False) as raw:
        result = analyze(raw)
    result["measurement"] = receipt
    (output / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    write_tables("tworoom-motion", result, output)


if __name__ == "__main__":
    main()
