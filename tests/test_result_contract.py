"""Result replay must reject mismatched inputs and preserve forecast provenance."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from omegaconf import OmegaConf

from insight.analysis import decision
from insight.provenance import digest
from scripts import results


def test_training_preflight_checks_composed_cache_before_fit(tmp_path):
    requested, alternate = tmp_path / "requested", tmp_path / "alternate"
    for root in (requested, alternate):
        (root / "datasets").mkdir(parents=True)
        for name in ("dino_train.h5", "dino_val.h5"):
            (root / "datasets" / name).write_text("good")
    (alternate / "datasets" / "dino_val.h5").write_text("wrong")
    expected = digest(requested / "datasets" / "dino_train.h5")
    config, _, result, _ = results.select("dino_tag_pilot", None, results.runner.ROOT)
    result.cells = result.cells[:1]
    result.training_inputs = {"dino_train.h5": expected, "dino_val.h5": expected}
    result.train_overrides = [f"data.dataset.cache_dir={alternate}"]
    del result.preflight
    args = argparse.Namespace(
        data_root=requested, runs_root=tmp_path / "runs", records=tmp_path / "records"
    )
    _, _, (_, run, _, _, _, _) = results.plans_for(config, result, requested, args.runs_root)[0]
    run.mkdir(parents=True)
    (run / "train.ok").touch()
    with pytest.raises(ValueError, match="training input hash mismatch"):
        results.produce(config, result, args, train=True)
    assert not args.records.exists()
    (alternate / "datasets" / "dino_val.h5").write_text("good")
    args.records.mkdir()
    with (
        patch.object(
            results,
            "read_records",
            return_value=({"measurement_dependencies": {"lock_sha256": "old"}}, {}, "hash"),
        ),
        patch.object(results, "measurement_dependencies", return_value={"lock_sha256": "new"}),
        pytest.raises(ValueError, match="different source or dependencies"),
    ):
        results.produce(config, result, args, train=False)


def test_decision_original_forecast_cannot_be_supplied_by_sensitivity(tmp_path):
    records = {}
    kind = np.ones(255, dtype=int)
    kind[:56] = 0
    hits = np.zeros((255, 4, 2), dtype=bool)
    # The winner reverses between worlds that differ in one factor.
    hits[:, [0, 3], 1] = hits[:, [1, 2], 0] = True
    real = np.where(hits, 0.9, 0.1)
    model = np.where(hits, 0.8, 0.2)
    for cell, prefix in (("motion_dino_decision", "motion"), ("pldm_dino_decision", "pldm")):
        records[cell] = {}
        for seed in (2, 3, 4):
            folder = tmp_path / f"{prefix}{seed}"
            folder.mkdir()
            prediction, sensitivity, receipt = (
                folder / name for name in ("pred.npz", "sens.npz", "receipt.json")
            )
            fields = {
                "index": np.arange(255),
                "family": np.arange(255),
                "template": np.arange(255) % 39,
                "kind": kind,
                "hits": hits,
                "real": real,
                "model": model,
            }
            np.savez_compressed(prediction, **fields)
            np.savez_compressed(sensitivity, model=model)
            receipt.write_text(
                json.dumps(
                    {
                        "raw": digest(prediction),
                        "sample": "dev",
                        "cases": decision.CASE_HASH,
                        "windows": decision.WINDOW_HASH,
                        "model": f"{prefix}_example_{seed}",
                        "recall": [1.0, 1.0],
                        "r2": 0.9,
                        "passes": True,
                    }
                )
            )
            records[cell][seed] = {
                "final": {
                    "artifacts": {
                        "predictions": prediction,
                        "sensitivity": sensitivity,
                        "receipt": receipt,
                    }
                }
            }
    assert len(decision.analyze(records=records)["original"]["rows"]) == 6
    paths = records["motion_dino_decision"][2]["final"]["artifacts"]
    np.savez_compressed(paths["sensitivity"], model=1 - model)
    with pytest.raises(ValueError, match="forecasts differ"):
        decision.analyze(records=records)
    np.savez_compressed(paths["sensitivity"], model=model)
    with np.load(paths["predictions"], allow_pickle=False) as archive:
        fields = {name: archive[name] for name in archive.files if name != "model"}
    np.savez_compressed(paths["predictions"], **fields)
    meta = json.loads(Path(paths["receipt"]).read_text())
    meta["raw"] = digest(paths["predictions"])
    Path(paths["receipt"]).write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="eligible decision record lacks forecast"):
        decision.analyze(records=records)


def test_height_table_preserves_conditional_interval_and_sensitivity_label(tmp_path):
    import csv

    from insight.analysis.dino_idm_gain import write_tables

    write_tables(
        "sigreg_sensitivity",
        {
            "seeds": [2],
            "r2": [[0.1, 0.2, 0.3, 0.4]],
            "replay_gain": [0.1],
            "coupled_gain": [0.1],
            "contrasts": [0.0],
            "mean": 0.0,
            "span": [0.0, 0.0],
            "conditional_interval": [-0.25, 0.375],
            "e3_rule_applied_to_sensitivity": "Inconclusive",
            "result": "SIGReg 2.0 sensitivity",
        },
        tmp_path,
    )
    with (tmp_path / "height-gain-summary.csv").open(newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["conditional_episode_bootstrap_ci95_lower_r2"] == "-0.25"
    assert row["conditional_episode_bootstrap_ci95_upper_r2"] == "0.375"
    assert row["rule"] == "e3_rule_applied_to_sensitivity"
    assert row["rule_verdict"] == "Inconclusive"


def test_result_preview_does_not_create_checkpoint_directories(tmp_path, capsys):
    from scripts import study

    config, name, result, _ = results.select("dino_tag_pilot", None, study.ROOT)
    args = argparse.Namespace(
        data_root=tmp_path / "data",
        runs_root=tmp_path / "runs",
        archive=None,
        records=tmp_path / "records",
    )
    results.preview("reproduce", config, name, result, args)
    output = capsys.readouterr().out
    assert "datasets/dino_probe.h5: missing" in output
    assert "motion_dino_tagpilot_dynamic, seed 1: missing run" in output
    assert not args.runs_root.exists()
    assert not args.records.exists()
    args.records.mkdir()
    results.preview("analyze", config, name, result, args)
    assert "records: missing manifest.json" in capsys.readouterr().out
    (args.records / "manifest.json").touch()
    results.preview("analyze", config, name, result, args)
    assert "records: candidate, unverified" in capsys.readouterr().out


def test_reuse_rejects_changed_manifest_metadata(tmp_path):
    info = {
        "result": "example",
        "recipe": "configs/study/example.yaml",
        "records_manifest_sha256": "a" * 64,
        "measurement_source_sha256": "b" * 64,
        "analysis_parameters": {"target": "example", "arguments": {}},
        "fits": [{"cell": "arm", "seed": 2, "tracker": None}],
        "analysis_source": {"revision": "c" * 40, "dirty": False, "code_sha256": "d" * 64},
        "invocation": {"mode": "analyze", "command": "uv run scripts/study.py analyze example"},
        "work_performed": [{"records": "verified"}],
    }
    path = tmp_path / "provenance.json"
    path.write_text(json.dumps(info))
    assert results.existing_provenance(path, info) == info
    changed = json.loads(path.read_text())
    changed["fits"][0]["tracker"] = {"id": "wrong"}
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="invalid existing provenance"):
        results.existing_provenance(path, info)
    for field, value in (("revision", "invalid"), ("code_sha256", "invalid")):
        changed = json.loads(json.dumps(info))
        changed["analysis_source"][field] = value
        path.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="invalid existing provenance"):
            results.existing_provenance(path, info)
    path.write_text("[]")
    with pytest.raises(ValueError, match="invalid existing provenance"):
        results.existing_provenance(path, info)


def test_changed_analysis_source_is_identifiable(tmp_path):
    (tmp_path / "insight").mkdir()
    (tmp_path / "scripts").mkdir()
    (tmp_path / "configs").mkdir()
    (tmp_path / "pyproject.toml").write_text("")
    (tmp_path / "uv.lock").write_text("")
    module = tmp_path / "insight" / "analysis.py"
    module.write_text("first")
    before = results.analysis_source(tmp_path)["code_sha256"]
    module.write_text("second")
    assert results.analysis_source(tmp_path)["code_sha256"] != before


def test_preview_requires_completion_weights_for_step_checkpoints(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    for name in (
        "train.ok",
        "provenance.jsonl",
        "revision",
        "config.json",
        "study_train.json",
    ):
        (run / name).touch()
    (run / "config.yaml").write_text("series: example\nloss:\n  modules: {}\n")
    (run / "final_checkpoint.txt").write_text("completed.pt\n")
    result = OmegaConf.create({"checkpoints": {"initial": "step_0", "final": "step_5000"}})
    status = results.preview_fit(run, result, "fallback.pt")
    assert "completion checkpoint" in status
    assert "initial checkpoint or sidecars" in status
    assert "final checkpoint or sidecars" in status
    assert "study_checkpoints.json" in status
    (run / "example_step_0.pt").touch()
    (run / "example_step_5000.pt").touch()
    (run / "study_checkpoints.json").touch()
    (run / "completed.pt").touch()
    assert results.preview_fit(run, result, "fallback.pt") == "candidate, unverified"


def test_missing_fit_never_trains_with_dirty_source_or_existing_records(tmp_path):
    config, _, result, _ = results.select("dino_tag_pilot", None, results.runner.ROOT)
    args = argparse.Namespace(data_root=tmp_path, runs_root=tmp_path, records=tmp_path / "records")
    with (
        patch.object(
            results, "source_revision", return_value={"revision": "a" * 40, "dirty": True}
        ),
        pytest.raises(ValueError, match="clean, verifiable Git checkout"),
    ):
        results.produce(config, result, args, train=True)
    args.records.mkdir()
    with (
        patch.object(
            results, "source_revision", return_value={"revision": "a" * 40, "dirty": False}
        ),
        pytest.raises(ValueError, match="existing records require completed fits"),
    ):
        results.produce(config, result, args, train=True)
    assert not (tmp_path / "checkpoints").exists()


def test_result_checks_both_inverse_view_inputs(tmp_path):
    data = {
        "dataset": {"name": "train.h5"},
        "split": {"val": {"name": "val.h5"}},
        "inverse_view": {"train": "view_train.h5", "val": "view_val.h5"},
    }
    recipe = {"data": data}
    recipes = {"arm": {"2": recipe}}
    config = OmegaConf.create({"seeds": [2]})
    result = OmegaConf.create(
        {
            "cells": ["arm"],
            "seeds": [2],
            "checkpoints": {"final": "final"},
            "training_inputs": {
                name: str(i) * 64
                for i, name in enumerate(("train.h5", "val.h5", "view_train.h5", "view_val.h5"), 1)
            },
        }
    )
    artifact = tmp_path / "readout.json"
    artifact.write_text("{}")
    proof = {
        "recipe": recipe,
        "inputs": list(result.training_inputs.values()),
        "weights_sha256": "a" * 64,
    }
    entry = {
        "artifacts": {"readouts": {"path": artifact.name, "sha256": digest(artifact)}},
        "weights_sha256": "a" * 64,
        "revision": "b" * 40,
        "training_proof": proof,
        "checkpoint_files": ["final"],
    }
    manifest = {
        "identity": results.identity(config, result, recipes),
        "measurement_source_sha256": "c" * 64,
        "records": {"arm": {"2": {"final": entry}}},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    results.read_records(config, result, tmp_path, recipes=recipes)
    proof["inputs"][-1] = "d" * 64
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="training inputs mismatch"):
        results.read_records(config, result, tmp_path, recipes=recipes)


def test_final_decoder_checkpoint_changes_reuse_proof(tmp_path):
    from contextlib import nullcontext

    run = tmp_path / "run"
    decoder = run / "decoder"
    decoder.mkdir(parents=True)
    for path in (
        run / "final.pt",
        run / "config.json",
        decoder / "final.pt",
        decoder / "config.json",
        run / "train.ok",
    ):
        path.write_text("original")
    (run / "study_train.json").write_text("{}")
    revision = "a" * 40
    (run / "revision").write_text(revision)
    (run / "provenance.jsonl").write_text(
        json.dumps({"source": {"revision": revision, "dirty": False}}) + "\n"
    )
    hashes = {
        str(p.relative_to(run)): digest(p)
        for p in results.checkpoint_files(run, "final", "final.pt", ["decoder"])
    }
    entry = {
        "weights_sha256": digest(run / "final.pt"),
        "training_proof": {},
        "revision": revision,
        "checkpoint_files": hashes,
    }
    existing = {"cell": {1: {"final": entry}}}
    result = OmegaConf.create(
        {
            "cells": ["cell"],
            "seeds": [1],
            "checkpoints": {"final": "final"},
            "checkpoint_modules": ["decoder"],
            "training_inputs": {},
            "measurement": {
                "_target_": "insight.metrics.feedback_switching.measure",
                "_partial_": True,
            },
        }
    )
    args = argparse.Namespace(data_root=tmp_path, runs_root=tmp_path, records=tmp_path / "records")
    args.records.mkdir()
    plan = [
        (
            "cell",
            1,
            (
                "tag",
                run,
                "final.pt",
                [],
                [],
                OmegaConf.create({"data": {}, "paths": {"data": None}}),
            ),
        )
    ]
    with (
        patch.object(results, "plans_for", return_value=plan),
        patch.object(results, "dataset_files", return_value=[]),
        patch.object(results, "measurement_dependencies", return_value={}),
        patch.object(
            results,
            "read_records",
            return_value=({"measurement_dependencies": {}}, existing, "hash"),
        ),
        patch.object(
            results.runner,
            "config",
            return_value=OmegaConf.create({"paths": {"data": None, "runs": None}}),
        ),
        patch.object(results.runner, "resolved_config", return_value={}),
        patch.object(results.runner, "locked", return_value=nullcontext()),
        patch.object(results.runner, "finish", return_value="final.pt"),
    ):
        results.produce({}, result, args, train=False)
        (decoder / "final.pt").write_text("changed")
        with pytest.raises(ValueError, match="existing record differs"):
            results.produce({}, result, args, train=False)
