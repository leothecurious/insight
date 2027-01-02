"""Plan on the registered TwoRoom starts with each fit's own camera."""

from pathlib import Path

from scripts import eval as planner
from scripts.study import config


def measure(*, run_dir, checkpoint, data_root, output_dir):
    run_dir, checkpoint, output_dir = map(Path, (run_dir, checkpoint, output_dir))
    for offset, budget in ((25, 50), (50, 100)):
        cfg = config(
            "eval",
            [
                f"run={run_dir.name}",
                f"weights={checkpoint.name}",
                "protocol=lewm_tworoom",
                "num_eval=250",
                f"goal_offset_steps={offset}",
                f"eval_budget={budget}",
                f"paths.data={data_root}",
                f"paths.runs={run_dir.parent.parent}",
            ],
        )
        planner.evaluate(cfg, output_path=output_dir / "planning.jsonl")
    return {"artifacts": {"planning": "planning.jsonl"}}
