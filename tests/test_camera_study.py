"""The camera gate retains a distinct outcome when the baseline has no headroom."""

import json

import pytest

from insight.analysis.camera_study import CELLS, STEPS, analyze


def test_camera_gate_and_matching(tmp_path):
    records = {}
    for arm, cell in CELLS.items():
        value = {"still": 0.69, "sway": 0.3, "stabilized": 0.6}[arm]
        display = {
            "r2": {
                "projector": {"cactus_x": value, "dino_y": value},
                "backbone_cls": {"cactus_x": value, "dino_y": value},
            },
            "fit_pixels_sha256": "a",
            "val_pixels_sha256": "b",
        }
        score = {
            "arm": arm,
            "probe": {"rows": "p"},
            "validation": {"rows": "v"},
            "displays": {"native": display, "common_still": display, "common_sway": display},
        }
        path = tmp_path / f"{arm}.json"
        path.write_text(json.dumps(score))
        records[cell] = {1: {step: {"artifacts": {"score": path}} for step in STEPS}}
    result = analyze(records=records)
    assert result["contrasts"][0]["status"] == "insufficient_headroom"
    assert result["contrasts"][0]["recovery"] == pytest.approx(0.3)
    score["validation"]["rows"] = "different"
    path.write_text(json.dumps(score))
    with pytest.raises(ValueError, match="unaligned validation"):
        analyze(records=records)


def test_step_selector_requires_matching_sidecars(tmp_path):
    from scripts.results import checkpoint_files

    (tmp_path / "config.yaml").write_text(
        "series: motion\nloss:\n  modules:\n    diff_encoder: {}\n"
    )
    (tmp_path / "config.json").touch()
    (tmp_path / "motion_step_19530.pt").touch()
    sidecar = tmp_path / "diff_encoder"
    sidecar.mkdir()
    (sidecar / "config.json").touch()
    with pytest.raises(ValueError, match="missing checkpoint or sidecar"):
        checkpoint_files(tmp_path, "step_19530", "final.pt")
    (sidecar / "motion_step_19530.pt").touch()
    assert checkpoint_files(tmp_path, "step_19530", "final.pt")[0].name == "motion_step_19530.pt"
