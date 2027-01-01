"""Panel comparisons must not silently pair different held frames."""

import json

import pytest

from insight.analysis.representation_panel import analyze


def test_rejects_mismatched_rendered_frames(tmp_path):
    records = {}
    for cell, pixels in (("first", "same"), ("second", "different")):
        path = tmp_path / f"{cell}.json"
        path.write_text(
            json.dumps({"cases_sha256": "cases", "pixels_sha256": pixels, "layers": {}})
        )
        records[cell] = {1: {"final": {"artifacts": {"panel": path}}}}
    with pytest.raises(ValueError, match="rendered frames"):
        analyze(records=records)
