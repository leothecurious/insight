"""Study reuse must not silently serve scores from changed input files."""

import json
import os
import shutil

import pytest
from omegaconf import OmegaConf

from insight.provenance import dataset_hashes
from scripts import measure, study


def test_study_reuse_tracks_input_content(tmp_path, monkeypatch):
    data = tmp_path / "data"
    datasets = data / "datasets"
    datasets.mkdir(parents=True)
    for name in ("dot1m_train.h5", "dot1m_val.h5", "dot1m_probe.h5", "dot1m_test.h5"):
        (datasets / name).write_text(name)
    runs = tmp_path / "runs"
    study_cfg = OmegaConf.load(study.ROOT / "configs/study/sobal_dot.yaml")
    cell = "msl_dot_fixed15"
    calls = []
    monkeypatch.setattr(study.subprocess, "check_output", lambda *a, **kw: "revision\n")

    def execute(script, args):
        calls.append(script)
        cfg = study.config("train" if script == "train.py" else "measure", args)
        run_dir = study.checkpoint_dir(cfg.paths.runs, cfg.run)
        if script == "train.py":
            run_dir.mkdir(parents=True)
            cfg.model.action_encoder.input_dim = 2
            OmegaConf.save(cfg, run_dir / "config.yaml", resolve=True)
            (run_dir / "config.json").write_text("{}")
            (run_dir / "study_launch.json").write_text(os.environ["INSIGHT_STUDY_LAUNCH"])
            (run_dir / "provenance.jsonl").write_text(
                json.dumps({"inputs": dataset_hashes(cfg.data, cfg.paths.data)}) + "\n"
            )
            weights = study.plan(study_cfg, cell, 0, False, extra)[2]
            (run_dir / weights).write_text("weights")
            (run_dir / "final_checkpoint.txt").write_text(weights + "\n")
        else:
            record = {
                "weights": cfg.weights,
                "config": OmegaConf.to_container(cfg, resolve=True),
                "metrics": {"score": 1},
            }
            (run_dir / cfg.results).write_text(json.dumps(record))

    monkeypatch.setattr(study, "call", execute)
    extra = [f"paths.data={data}", f"paths.runs={runs}"]

    def launch():
        study.run(study_cfg, cell, 0, False, extra)

    launch()
    initial = list(calls)
    assert initial.count("train.py") == 1 and initial.count("measure.py") == 2
    launch()
    assert calls == initial

    relocated = tmp_path / "relocated"
    shutil.copytree(data, relocated)
    extra[0] = f"paths.data={relocated}"
    launch()
    assert calls == initial

    (relocated / "datasets/dot1m_probe.h5").write_text("changed probe")
    launch()
    assert calls.count("train.py") == 1
    assert calls.count("measure.py") > initial.count("measure.py")

    measured = len(calls)
    monkeypatch.setattr(measure, "source_digest", lambda: "changed scoring source")
    launch()
    assert calls.count("train.py") == 1 and len(calls) > measured

    run_dir = study.plan(study_cfg, cell, 0, False, extra)[1]
    evidence = run_dir / "study_train.json"
    proof = json.loads(evidence.read_text())
    (run_dir / "study_launch.json").write_text(
        json.dumps(
            {
                "recipe": proof["recipe"],
                "revision": "revision\n",
                "texture_sha256": None,
            }
        )
    )
    evidence.unlink()
    (relocated / "datasets/dot1m_train.h5").write_text("changed training data")
    with pytest.raises(SystemExit, match="training inputs"):
        launch()
    assert calls.count("train.py") == 1
    assert not evidence.exists()
