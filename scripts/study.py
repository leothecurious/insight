"""Run a study: every cell of ``configs/study/<study>.yaml`` as train.py and measure.py runs.

    uv run scripts/study.py run <study> cell=<cell> seed=<n> [overrides...]  # or run=<cell>_<seed>
    uv run scripts/study.py sweep <study> [--cells 'msl_*,mse_*'] [--seeds 0,1] [overrides...]

``run`` trains one run (resuming a partial one), records the final weights' sha256 and the code revision,
then measures the weights on each split the experiment's ``measure`` config names; finished steps are
skipped, so repeating a command resumes it and a finished run is a no-op. Trailing Hydra overrides go to
train.py (``++trainer.max_steps=30`` for a smoke run); ``paths.*`` overrides go to measure.py too, which
reads everything else from the run's saved config. Runs are named ``<cell>_<seed>``; with ``--trial`` the
run is a tuning trial named ``<cell>_<W&B run id>``. The scripts start with the interpreter that runs this
one.

Measure results land in the W&B summary as ``measure/<split>/<metric>`` (``measure/val/rollout_probe.r``).

``sweep`` creates a W&B grid sweep over the study's runs (cells x their seeds) and prints the agent
command; the agents only schedule ``run`` and log it. Under an agent (``WANDB_SWEEP_ID`` set) training logs to W&B.
"""

import argparse
import fnmatch
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

import stable_worldmodel as swm
import wandb
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from insight.checkpoints import filename

ROOT = Path(__file__).resolve().parents[1]


def plan(study, name, seed, trial, extra):
    """The run's name and directory, the weights' file name, and the train and measure arguments."""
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
        *extra,
    ]
    if "WANDB_SWEEP_ID" in os.environ:
        train.append("wandb.enabled=true")
    with initialize_config_dir(str(ROOT / "configs"), version_base=None):
        cfg = compose("train", train)
    measures = OmegaConf.select(cfg, "measure")
    if not measures:
        raise SystemExit(
            f"experiment {cell.experiment} names no measure configs: add `measure: {{<split>: <config>}}`"
            " to its base config"
        )
    run_dir = Path(swm.data.utils.get_cache_dir(cfg.paths.runs, "checkpoints"), run).resolve()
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
    return run, run_dir, weights, train, measure


def call(script, args):
    subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args], check=True, cwd=ROOT)


def run(study, name, seed, trial, extra):
    tag, run_dir, weights, train, measure = plan(study, name, seed, trial, extra)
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
        call("train.py", [*train, *resume])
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
        call("measure.py", args)
        (run_dir / "measure_results.jsonl").rename(result)
        for latents in run_dir.glob("*_latents.pt"):
            latents.unlink()


def sweep(study_name, study, cells, seeds, extra):
    # One parameter enumerates the runs, since a cell x seed grid cannot give cells their own seeds.
    runs = [
        f"{name}_{seed}"
        for name, cell in study.cells.items()
        if any(fnmatch.fnmatch(name, pattern) for pattern in cells)
        for seed in cell.get("seeds", study.seeds)
        if not seeds or seed in seeds
    ]
    target = OmegaConf.load(ROOT / "configs" / "train.yaml").wandb.config
    config = {
        "name": study_name,
        "method": "grid",
        "parameters": {"run": {"values": runs}},
        "command": [
            "${env}",
            f"WANDB_RUN_GROUP={study_name}",
            "uv",
            "run",
            "--project",
            str(ROOT),
            str(ROOT / "scripts" / "study.py"),
            "run",
            study_name,
            "${args_no_hyphens}",
            *extra,
        ],
    }
    sweep_id = wandb.sweep(config, entity=target.entity, project=target.project)
    print(
        f"CUDA_VISIBLE_DEVICES=<i> uv run --project {ROOT} wandb agent "
        f"{target.entity}/{target.project}/{sweep_id}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("run")
    p.add_argument("study")
    p.add_argument("--trial", action="store_true")
    p = commands.add_parser("sweep")
    p.add_argument("study")
    p.add_argument("--cells", default="*", type=lambda s: s.split(","))
    p.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")])
    args, overrides = parser.parse_known_args()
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
    run(study, ids["cell"], int(ids.get("seed", 0)), args.trial, extra)


if __name__ == "__main__":
    main()
