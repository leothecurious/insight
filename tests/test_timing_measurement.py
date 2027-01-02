"""Protect signed interaction scoring against zero effects."""

import numpy as np
import pytest

from insight.metrics.action_timing import measure, summarize
from insight.provenance import digest


def test_strict_sign_and_balanced_error():
    truth = np.zeros((2, 4, 3, 2))
    truth[:, :, 0, 0] = [2, 1, 1, 2]
    forecast = truth.copy()
    forecast[1] = 0
    result = summarize({"height": truth}, forecast)
    assert result["both"] == 1
    np.testing.assert_allclose(result["rmse"], np.sqrt(0.5))


def test_checkpoint_sidecars_are_bound(tmp_path):
    run = tmp_path / "checkpoints" / "run"
    decoder = run / "decoder"
    decoder.mkdir(parents=True)
    files = {
        "weights": run / "model.pt",
        "decoder": decoder / "model.pt",
        "config": run / "config.yaml",
        "model_sidecar": run / "config.json",
        "decoder_sidecar": decoder / "config.json",
    }
    for name, path in files.items():
        path.write_text(name)
    expected = {name: digest(path) for name, path in files.items()}
    files["decoder_sidecar"].write_text("changed")
    with pytest.raises(ValueError, match="checkpoint identity mismatch"):
        measure(
            run_dir=run,
            checkpoint=files["weights"],
            data_root=tmp_path,
            cases=tmp_path,
            indices=tmp_path,
            coupled=tmp_path,
            replay=tmp_path,
            expected=expected,
            output_dir=tmp_path / "record",
            source="test",
            script="test",
        )
