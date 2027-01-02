"""Protect the image-only H/P interaction from cell or gate misalignment."""

import json

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from insight.analysis.latent_contribution import CELLS, analyze
from insight.metrics.decision import CASE_HASH, WINDOW_HASH
from insight.metrics.reversals import head_identity
from insight.provenance import digest


def test_image_only_interaction_and_gate(tmp_path):
    scaler = StandardScaler()
    scaler.mean_, scaler.scale_ = np.array([0.0]), np.array([1.0])
    classifier = LogisticRegression()
    classifier.coef_, classifier.intercept_, classifier.classes_ = (
        np.array([[1.0]]),
        np.array([0.0]),
        np.array([0, 1]),
    )
    identity = head_identity(make_pipeline(scaler, classifier))
    classifier_path = tmp_path / "classifier.npz"
    np.savez(
        classifier_path,
        mean=scaler.mean_,
        scale=scaler.scale_,
        coef=classifier.coef_,
        intercept=classifier.intercept_,
        classes=classifier.classes_,
        identity=identity,
    )
    hits = np.zeros((56, 4, 2), dtype=bool)
    hits[..., 0] = True
    gate_hits = np.zeros((255, 4, 2), dtype=bool)
    gate_hits[..., 0] = True
    records = {}
    counts = {
        ("0", "H"): [34, 33, 43],
        ("0", "P"): [31, 27, 9],
        ("0.09", "H"): [17, 10, 10],
        ("0.09", "P"): [19, 31, 16],
    }
    for key, cell in CELLS.items():
        records[cell] = {}
        for seed, count in enumerate(counts[key], 1):
            predictions = tmp_path / f"{cell}-{seed}.npz"
            image = np.zeros((56, 4, 2))
            image[:count, :, 0] = 1
            image[count:, :, 1] = 1
            np.savez(
                predictions,
                index=np.arange(56),
                family=np.arange(56),
                template=np.arange(56) % 39,
                hits=hits,
                gate_hits=gate_hits,
                gate_real=gate_hits.astype(float),
                image=image,
            )
            receipt = tmp_path / f"{cell}-{seed}.json"
            receipt.write_text(
                json.dumps(
                    {
                        "cases": CASE_HASH,
                        "windows": WINDOW_HASH,
                        "raw": digest(predictions),
                        "weights": "weight",
                        "decoder": "decoder",
                        "classifier": identity,
                        "r2": 0.8,
                        "recall": [1.0, 1.0],
                        "passes": True,
                    }
                )
            )
            records[cell][seed] = {
                "final": {
                    "weights_sha256": "weight",
                    "artifacts": {
                        "receipt": receipt,
                        "classifier": classifier_path,
                        "predictions": predictions,
                    },
                }
            }
    result = analyze(records=records)
    assert [result["contrasts"][str(s)]["interaction"] for s in (1, 2, 3)] == [5, 27, 40]
    assert result["blocks"]["original"]["interaction"]["mean"] == 24
    failed = records[CELLS["0", "P"]][3]["final"]["artifacts"]["receipt"]
    info = json.loads(failed.read_text())
    info.update(r2=0.4, passes=False)
    failed.write_text(json.dumps(info))
    assert analyze(records=records)["blocks"]["original"]["seeds"] == [1, 2]
    data = records[CELLS["0.09", "P"]][2]["final"]["artifacts"]
    with np.load(data["predictions"]) as archive:
        values = dict(archive)
    values["family"][0] = 100
    np.savez(data["predictions"], **values)
    info = json.loads(data["receipt"].read_text())
    info["raw"] = digest(data["predictions"])
    data["receipt"].write_text(json.dumps(info))
    with pytest.raises(ValueError, match="do not align"):
        analyze(records=records)
