"""Paired result scoring must reject a reordered case, even when files are valid."""

import numpy as np
import pytest

from insight.analysis.paired import r2


def test_result_rejects_misaligned_prediction_cases(tmp_path):
    episode = np.repeat(np.arange(1000), 4)
    frame = np.tile(np.arange(4), 1000)
    label = np.arange(4000, dtype=float)
    records = {}
    for i, arm in enumerate(("a", "b")):
        path = tmp_path / f"{arm}.npz"
        np.savez_compressed(
            path,
            episode=episode,
            step=frame,
            label=label,
            window=episode,
            frame=frame,
            predicted=label + i,
        )
        records[arm] = {1: {"final": {"artifacts": {"predictions": path}}}}
    scores, _ = r2(records, ["a", "b"], [1], draws=10, bootstrap_seed=0)
    np.testing.assert_allclose(scores[0], [1, 1 - 1 / label.var()])
    path = records["b"][1]["final"]["artifacts"]["predictions"]
    with np.load(path, allow_pickle=False) as archive:
        values = {name: archive[name] for name in archive.files}
    values["step"] = np.roll(values["step"], 1)
    np.savez_compressed(path, **values)
    with pytest.raises(ValueError, match="unmatched cases"):
        r2(records, ["a", "b"], [1], draws=10, bootstrap_seed=0)


def test_result_rejects_uncorroborated_training_revision(tmp_path):
    import json

    from scripts.results import verified_revision

    revision = "a" * 40
    (tmp_path / "revision").write_text(revision)
    provenance = tmp_path / "provenance.jsonl"
    provenance.write_text(json.dumps({"source": {"revision": revision, "dirty": False}}) + "\n")
    assert verified_revision(tmp_path) == revision
    provenance.write_text(json.dumps({"source": {"revision": "b" * 40, "dirty": False}}) + "\n")
    with pytest.raises(ValueError, match="unverifiable training revision"):
        verified_revision(tmp_path)
