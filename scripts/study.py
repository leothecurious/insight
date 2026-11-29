"""Run a study: every cell of ``configs/study/<study>.yaml`` as train.py and measure.py runs.

    uv run scripts/study.py jobs sobal_dot [--cells 'msl_*,mse_*'] [--seeds 0,1] [overrides...]
    uv run scripts/study.py run sobal_dot <cell> <seed> [overrides...]

``jobs`` prints the unfinished runs as a ``gpu_lane.sh`` job file, one ``<run>_train <command>`` line each
that names this interpreter and script by absolute path; the lane tool does the scheduling. ``run`` trains
one run (resuming a partial one), records the final weights' sha256 and the code revision, then measures
the weights on each split; finished steps are skipped, so repeating a command resumes it and a finished
run is a no-op. Trailing Hydra overrides go to every train.py and measure.py call
(``paths.data=... paths.runs=...``; ``++trainer.max_steps=30`` for a smoke run). The scripts start with
this interpreter, so ``jobs`` must run in the environment that trains.
"""

import argparse
import fnmatch
import hashlib
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import stable_worldmodel as swm
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
# A venv shared between checkouts can carry another checkout's editable install of insight; this
# checkout must win in this process and in the scripts it starts.
sys.path.insert(0, str(ROOT))
PYTHONPATH = [str(ROOT), *filter(None, [os.environ.get("PYTHONPATH")])]
ENV = {**os.environ, "PYTHONPATH": os.pathsep.join(PYTHONPATH)}


def plan(study, name, seed, extra):
    """The train config of a run, its directory, and the commands of its train and measure steps."""
    from insight.checkpoints import filename

    cell = study.cells[name]
    run = f"{name}_s{seed}"
    train = [
        f"run={run}",
        f"seed={seed}",
        f"+experiment={cell.experiment}",
        *cell.get("overrides", []),
        *cell.get("recipe", []),
        *extra,
    ]
    with initialize_config_dir(str(ROOT / "configs"), version_base=None):
        cfg = compose("train", train)
    run_dir = Path(swm.data.utils.get_cache_dir(cfg.paths.runs, "checkpoints"), run).resolve()
    epochs = cfg.trainer.max_epochs
    weights = filename(name, epochs, epochs)
    group = cell.get("measure_group", study.measure.group)
    measure = {
        split: [
            f"run={run}",
            f"weights={weights}",
            f"+experiment={group}/{config}",
            *study.measure.overrides,
            *extra,
        ]
        for split, config in study.measure.splits.items()
    }
    return run_dir, weights, train, measure


def finished(run_dir, measure):
    return (run_dir / "train.ok").exists() and all(
        (run_dir / f"measure_{split}.jsonl").exists() for split in measure
    )


def call(script, args, limit):
    cmd = ["timeout", "-k", "1m", limit, sys.executable, str(ROOT / "scripts" / script), *args]
    subprocess.run(cmd, check=True, cwd=ROOT, env=ENV)


def run(study, name, seed, extra):
    run_dir, weights, train, measure = plan(study, name, seed, extra)
    tag = f"{name}_s{seed}"
    if not (run_dir / "train.ok").exists():
        resume = []
        if run_dir.exists():
            if any(run_dir.glob("spt/runs/*/*/*/checkpoints/last.ckpt")):
                resume = ["resume=true"]
            else:
                # train.py refuses an existing directory it cannot resume from.
                aside = run_dir.parents[1] / "interrupted" / f"{tag}-{int(time.time())}"
                aside.parent.mkdir(parents=True, exist_ok=True)
                run_dir.rename(aside)
        # Read before training: a failure after it would leave a finished run without train.ok.
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True)
        call("train.py", [*train, *resume], study.timeout.train)
        digest = hashlib.sha256((run_dir / weights).read_bytes()).hexdigest()
        (run_dir / "weights.sha256").write_text(f"{digest}  {run_dir / weights}\n")
        (run_dir / "revision").write_text(revision)
        (run_dir / "train.ok").touch()
        # The full-state checkpoints only serve resuming.
        for checkpoints in run_dir.glob("spt/runs/*/*/*/checkpoints"):
            for f in checkpoints.iterdir():
                f.unlink()
            checkpoints.rmdir()
    for split, args in measure.items():
        result = run_dir / f"measure_{split}.jsonl"
        if result.exists():
            continue
        # measure.py appends to measure_results.jsonl.
        (run_dir / "measure_results.jsonl").unlink(missing_ok=True)
        call("measure.py", args, study.timeout.measure)
        (run_dir / "measure_results.jsonl").rename(result)
        for latents in run_dir.glob("*_latents.pt"):
            latents.unlink()


def jobs(study_name, study, cells, seeds, extra):
    for name in study.cells:
        if not any(fnmatch.fnmatch(name, pattern) for pattern in cells):
            continue
        for seed in seeds or study.seeds:
            run_dir, _, _, measure = plan(study, name, seed, extra)
            if not finished(run_dir, measure):
                command = shlex.join(
                    [
                        sys.executable,
                        str(ROOT / "scripts" / "study.py"),
                        "run",
                        study_name,
                        name,
                        str(seed),
                        *extra,
                    ]
                )
                print(f"{name}_s{seed}_train {command}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("jobs", "run"):
        p = commands.add_parser(command)
        p.add_argument("study")
        if command == "run":
            p.add_argument("cell")
            p.add_argument("seed", type=int)
        else:
            p.add_argument("--cells", default="*", type=lambda s: s.split(","))
            p.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")])
    args, overrides = parser.parse_known_args()
    study = OmegaConf.load(ROOT / "configs" / "study" / f"{args.study}.yaml")
    if args.command == "run":
        run(study, args.cell, args.seed, overrides)
    else:
        jobs(args.study, study, args.cells, args.seeds, overrides)


if __name__ == "__main__":
    main()
