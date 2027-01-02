"""Guard matched-start and registered headroom decisions in camera planning."""

import json

import pytest

from insight.analysis.tworoom_camera import ACTION, MOTION, analyze


def records_at(tmp_path):
    records = {}
    for cells, seeds in ((MOTION, (3072, 1, 2)), (ACTION, (3072,))):
        for arm, cell in cells.items():
            records[cell] = {}
            for seed in seeds:
                entries = []
                count = 87 if cells is ACTION and arm == "still" else 100 if arm == "bob" else 250
                for offset, budget in ((25, 50), (50, 100)):
                    successes = [1] * count + [0] * (250 - count)
                    tasks = [
                        {"episode": i, "start": 0, "goal": offset, "success": bool(v)}
                        for i, v in enumerate(successes)
                    ]
                    entries.append(
                        {
                            "tasks": tasks,
                            "episode_successes": successes,
                            "success_rate": count / 2.5,
                            "config": {"goal_offset_steps": offset, "eval_budget": budget},
                        }
                    )
                path = tmp_path / f"{cell}_{seed}.jsonl"
                path.write_text("".join(json.dumps(entry) + "\n" for entry in entries))
                records[cell][seed] = {"final": {"artifacts": {"planning": path}}}
    return records


def test_headroom_and_matched_starts(tmp_path):
    records = records_at(tmp_path)
    result = analyze(records=records)
    assert result["harm_replicated"] and result["recovery_supported"]
    assert result["action"]["specificity"] is None
    path = records[MOTION["bob"]][1]["final"]["artifacts"]["planning"]
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    lines[0]["tasks"][0]["episode"] = 999
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    with pytest.raises(ValueError, match="unaligned"):
        analyze(records=records)


def test_motion_headroom_is_inconclusive(tmp_path):
    records = records_at(tmp_path)
    path = records[MOTION["still"]][1]["final"]["artifacts"]["planning"]
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    lines[0]["episode_successes"] = [1] * 200 + [0] * 50
    for task, value in zip(lines[0]["tasks"], lines[0]["episode_successes"], strict=True):
        task["success"] = bool(value)
    lines[0]["success_rate"] = 80.0
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    result = analyze(records=records)
    assert result["motion"][1]["harm"] is None
    assert result["harm_replicated"] is None
