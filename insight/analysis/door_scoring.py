"""Compare the frozen clean-door panel on common calibrated outcomes."""

import hashlib
import json
from pathlib import Path

import numpy as np


def array_digest(arrays):
    digest = hashlib.sha256()
    for key, value in sorted(arrays.items()):
        digest.update(key.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


CELLS = (
    "lewm_tworoom_random_door",
    "lewm_tworoom_random_door_idm025",
    "motion_tworoom_random_door",
    "lewm_tworoom_random_door_pixels",
)


def analyze(*, records):
    if set(records) != set(CELLS):
        raise ValueError("clean-door panel cells differ")
    scores, reference = {}, None
    for cell in CELLS:
        if set(records[cell]) != {3072} or set(records[cell][3072]) != {"final"}:
            raise ValueError("clean-door seed or checkpoint differs")
        artifacts = records[cell][3072]["final"]["artifacts"]
        score = json.loads(Path(artifacts["score"]).read_text())
        from insight.metrics.door_scoring import summarize

        if (
            score["windows_sha256"]
            != "6d45ac3ce3573729b0a2f00222be7ffdd5330c09dbc2084af97f3271e2e788ad"
        ):
            raise ValueError("clean-door representation windows differ")

        with np.load(artifacts["arrays"], allow_pickle=False) as arrays:
            bank = {key: arrays[key].copy() for key in arrays.files if key.startswith("bank.")}
            tree = {}
            for key in arrays.files:
                parts = key.split(".")
                node = tree
                for part in parts[:-1]:
                    node = node.setdefault(part, {})
                node[parts[-1]] = arrays[key]
            calculated = json.loads(json.dumps(summarize(tree), default=float))
        if calculated != score["fork"]:
            raise ValueError("clean-door summary differs from raw arrays")
        if array_digest(bank) != "2eaa6281c1dfdbf9cd09a8cd93f1816cf0ff89a5d218f3cc3ca6ca6354ad7843":
            raise ValueError("clean-door bank differs from frozen bank")
        with np.load(artifacts["sample"], allow_pickle=False) as sample:
            identity = {key: sample[key].copy() for key in sample.files}
        if (
            array_digest(identity)
            != "76fef7b21f499374e4e8a1bc634b5866b42c4201bf5ceb67b9190f67a1200103"
        ):
            raise ValueError("clean-door sample differs from frozen sample")
        if reference is None:
            reference = (bank, identity, score["windows_sha256"])
        elif (
            set(bank) != set(reference[0])
            or set(identity) != set(reference[1])
            or any(not np.array_equal(v, reference[0][k]) for k, v in bank.items())
            or any(not np.array_equal(v, reference[1][k]) for k, v in identity.items())
            or score["windows_sha256"] != reference[2]
        ):
            raise ValueError("clean-door bank, sample or representation windows differ")
        scores[cell] = score
    comparisons = []
    base = CELLS[0]
    for cell in CELLS[1:]:
        left, right = scores[cell]["fork"], scores[base]["fork"]
        comparisons.append(
            {
                "cell": cell,
                "comparator": base,
                "decision_eligible": left["decision"]["eligible"] and right["decision"]["eligible"],
                **{
                    f"{outcome}_{h}_eligible": left[outcome][str(h)]["eligible"]
                    and right[outcome][str(h)]["eligible"]
                    for outcome in ("passage", "displacement")
                    for h in (5, 10)
                },
            }
        )
    return {
        "scores": scores,
        "comparisons": comparisons,
        "limitations": ["Development only: one seed and three physical families."],
    }


def write_tables(name, analysis, output):
    from insight.analysis.tables import write

    rows = []
    for cell, score in analysis["scores"].items():
        fork = score["fork"]
        row = {
            "cell": cell,
            "decision_eligible": fork["decision"]["eligible"],
            "decision_families": fork["decision"]["forecast"]["families"],
            "door_blind_families": fork["decision"]["door_blind"]["families"],
        }
        for h in ("5", "10"):
            row[f"passage_{h}_eligible"] = fork["passage"][h]["eligible"]
            for key in ("eligible", "zero_mae", "real_mae", "fresh_mae", "autonomous_mae"):
                row[f"displacement_{h}_{key}"] = fork["displacement"][h][key]
        rows.append(row)
    write(output / "door-scoring.csv", list(rows[0]), rows)
    write(
        output / "door-comparisons.csv", list(analysis["comparisons"][0]), analysis["comparisons"]
    )
