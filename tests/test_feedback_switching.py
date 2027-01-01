"""Paired feedback scoring must preserve case alignment and gate failures."""

import json

import numpy as np
import pytest

from insight.analysis.feedback_switching import analyze
from insight.metrics.decision import CASE_HASH, WINDOW_HASH
from insight.provenance import digest


def test_feedback_switching_pairs_cases_and_withholds_failed_gate(tmp_path):
    hits = np.zeros((56, 4, 2), dtype=bool)
    hits[..., 0] = True
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from insight.metrics.reversals import head_identity

    scaler = StandardScaler()
    scaler.mean_, scaler.scale_ = np.array([0.0]), np.array([1.0])
    classifier = LogisticRegression()
    classifier.coef_, classifier.intercept_, classifier.classes_ = (
        np.array([[1.0]]),
        np.array([0.0]),
        np.array([0, 1]),
    )
    head_id = head_identity(make_pipeline(scaler, classifier))
    classifier_path = tmp_path / "classifier.npz"
    np.savez_compressed(
        classifier_path,
        mean=scaler.mean_,
        scale=scaler.scale_,
        coef=classifier.coef_,
        intercept=classifier.intercept_,
        classes=classifier.classes_,
        identity=head_id,
    )
    records = {"dino_pixel_latent": {}}
    for seed in (1, 2, 3):
        path = tmp_path / f"{seed}.npz"
        np.savez_compressed(
            path,
            index=np.arange(56),
            family=np.arange(56),
            template=np.arange(56) % 39,
            hits=hits,
            real=hits.astype(float),
            gate_hits=np.tile(hits[:1], (255, 1, 1)),
            gate_real=np.tile(hits[:1], (255, 1, 1)).astype(float),
            latent=np.zeros_like(hits, dtype=float),
            image=hits.astype(float),
        )
        receipt = tmp_path / f"{seed}.json"
        receipt.write_text(
            json.dumps(
                {
                    "cases": CASE_HASH,
                    "windows": WINDOW_HASH,
                    "raw": digest(path),
                    "weights": str(seed),
                    "decoder": "decoder",
                    "classifier": head_id,
                    "r2": 0.8 if seed < 3 else 0.4,
                    "recall": [1.0, 1.0],
                    "passes": seed < 3,
                }
            )
        )
        records["dino_pixel_latent"][seed] = {
            "final": {
                "weights_sha256": str(seed),
                "artifacts": {
                    "predictions": path,
                    "receipt": receipt,
                    "classifier": classifier_path,
                },
            }
        }
    result = analyze(records=records)["seeds"]
    assert result["1"]["paired"]["strict"]["difference"] == 1
    assert result["1"]["paired"]["fair"]["difference"] == -0.5
    assert "paired" not in result["3"]
    path = records["dino_pixel_latent"][2]["final"]["artifacts"]["predictions"]
    with np.load(path, allow_pickle=False) as raw:
        data = dict(raw)
    data["family"] = np.roll(data["family"], 1)
    np.savez_compressed(path, **data)
    receipt = records["dino_pixel_latent"][2]["final"]["artifacts"]["receipt"]
    info = json.loads(receipt.read_text())
    info["raw"] = digest(path)
    receipt.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="cases do not align"):
        analyze(records=records)
