"""A mismatched display must not silently produce a paired interaction."""

import json

import pytest

from insight.analysis.indicator_scoring import CELLS, LAYERS, TARGETS, analyze


@pytest.mark.parametrize("seed", [3072, 1])
def test_paired_interactions_and_frame_alignment(tmp_path, seed):
    values = {"plain_replay": 0.1, "idm_replay": 0.7, "plain_coupled": 0.2, "idm_coupled": 0.5}
    records = {}
    for arm, cell in CELLS.items():
        native = arm.split("_")[-1]
        data = {
            display: {
                layer: {
                    "pixels_sha256": native if display == "native" else "blank",
                    "physical": {target: {"linear": values[arm], "mlp": 0.0} for target in TARGETS},
                    "commands": [
                        {
                            "steps_back": 5 - j // 2,
                            "axis": "xy"[j % 2],
                            "linear": 0.0,
                            "shuffled": 0.0,
                        }
                        for j in range(10)
                    ],
                }
                for layer in LAYERS
            }
            for display in ("native", "blank")
        }
        path = tmp_path / f"{arm}.json"
        path.write_text(json.dumps({"native": native, "rows_sha256": "same", "displays": data}))
        records[cell] = {seed: {"final": {"artifacts": {"score": path}}}}
    result = analyze(records=records)
    assert len(result["physical"]) == 48
    assert len(result["commands"]) == 160
    assert len(result["interactions"]) == 6
    assert result["interactions"][0]["interaction"] == pytest.approx(0.3)
    cell = CELLS["idm_coupled"]
    other_seed = 1 if seed == 3072 else 3072
    records[cell][other_seed] = records[cell].pop(seed)
    with pytest.raises(ValueError, match="matching seed"):
        analyze(records=records)
    records[cell][seed] = records[cell].pop(other_seed)
    path = records[cell][seed]["final"]["artifacts"]["score"]
    broken = json.loads(path.read_text())
    broken["displays"]["blank"]["backbone_cls"]["pixels_sha256"] = "wrong"
    path.write_text(json.dumps(broken))
    with pytest.raises(ValueError, match=r"blank.*frames"):
        analyze(records=records)


def test_command_recovery_uses_preceding_block():
    import numpy as np

    from insight.metrics.indicator_scoring import score

    rng = np.random.default_rng(7)
    action = rng.normal(size=(60, 4, 10))
    features = np.zeros_like(action)
    features[:, 1:] = action[:, :-1]
    targets = features[:, :, :3].copy()
    valid = np.ones((60, 4), dtype=bool)
    train = np.arange(60) < 45
    result = score(features, targets, action, valid, train)
    assert all(row["linear"] == pytest.approx(1.0) for row in result["commands"])
    assert all(row["shuffled"] < 0.5 for row in result["commands"])


def test_synchronized_blank_layer_mismatch_is_rejected(tmp_path):
    records = {}
    for arm, cell in CELLS.items():
        native = arm.split("_")[-1]
        displays = {
            display: {
                layer: {"pixels_sha256": (layer if display == "blank" else native)}
                for layer in LAYERS
            }
            for display in ("native", "blank")
        }
        path = tmp_path / f"{arm}.json"
        path.write_text(json.dumps({"native": native, "rows_sha256": "same", "displays": displays}))
        records[cell] = {3072: {"final": {"artifacts": {"score": path}}}}
    with pytest.raises(ValueError, match="blank layer frames"):
        analyze(records=records)
