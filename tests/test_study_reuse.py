"""Study reuse must not silently serve scores from changed input files."""

import json
import os

import pytest
from omegaconf import OmegaConf

from insight.provenance import dataset_hashes
from scripts import study


def test_study_reuse_tracks_input_content(tmp_path, monkeypatch):
    data = tmp_path / "data"
    datasets = data / "datasets"
    datasets.mkdir(parents=True)
    for name in ("dot1m_train.h5", "dot1m_val.h5", "dot1m_probe.h5", "dot1m_test.h5"):
        (datasets / name).write_text(name)
    runs = tmp_path / "runs"
    study_cfg = OmegaConf.load(study.ROOT / "configs/study/sobal_dot.yaml")
    cell = "msl_dot_fixed15"
    extra = [f"paths.data={data}", f"paths.runs={runs}"]
    _, run_dir, weights, _, _, _ = study.plan(study_cfg, cell, 0, False, extra)
    calls = []
    launch_payload = None
    monkeypatch.setattr(study.subprocess, "check_output", lambda *a, **kw: "revision\n")

    def execute(script, args):
        nonlocal launch_payload
        calls.append(script)
        cfg = study.config("train" if script == "train.py" else "measure", args)
        if script == "train.py":
            run_dir.mkdir(parents=True)
            cfg.model.action_encoder.input_dim = 2
            OmegaConf.save(cfg, run_dir / "config.yaml", resolve=True)
            (run_dir / "config.json").write_text("{}")
            launch_payload = os.environ["INSIGHT_STUDY_LAUNCH"]
            (run_dir / "study_launch.json").write_text(launch_payload)
            (run_dir / "provenance.jsonl").write_text(
                json.dumps({"inputs": dataset_hashes(cfg.data, cfg.paths.data)}) + "\n"
            )
            (run_dir / weights).write_text("weights")
            step = f"{cfg.series}_step_0.pt"
            (run_dir / step).write_text("initial")
            for name in cfg.loss.get("modules", {}):
                component = run_dir / name
                component.mkdir()
                (component / "config.json").write_text("{}")
                (component / step).write_text("initial component")
            (run_dir / "final_checkpoint.txt").write_text(weights + "\n")
        else:
            record = {
                "weights": cfg.weights,
                "config": OmegaConf.to_container(cfg, resolve=True),
                "metrics": {"score": 1},
            }
            (run_dir / cfg.results).write_text(json.dumps(record))

    monkeypatch.setattr(study, "call", execute)

    def launch():
        study.run(study_cfg, cell, 0, False, extra)

    launch()
    initial = list(calls)
    assert initial.count("train.py") == 1 and "measure.py" in initial
    step_proof = json.loads((run_dir / "study_checkpoints.json").read_text())
    assert step_proof[f"{cell}_step_0.pt"] == study.digest(run_dir / f"{cell}_step_0.pt")
    launch()
    assert calls == initial

    (datasets / "dot1m_probe.h5").write_text("changed probe")
    launch()
    assert calls.count("train.py") == 1 and len(calls) > len(initial)

    (datasets / "dot1m_train.h5").write_text("changed training data")
    with pytest.raises(SystemExit, match="training inputs"):
        launch()
    evidence = run_dir / "study_train.json"
    evidence.unlink()
    (run_dir / "study_launch.json").write_text(launch_payload)
    with pytest.raises(SystemExit, match="training inputs"):
        launch()
    assert calls.count("train.py") == 1
    assert not evidence.exists()
