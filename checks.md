# Decoded-feedback measurement checks

Scope: `feature/decoded_feedback`, based on merged `4754aded`.

- Local static check: `ruff check --no-cache insight/metrics/reversals.py scripts/measure.py tests/test_decoded_feedback.py` passed; `git diff --check` passed.
- Artemis CPU smoke: ran `scripts/measure.py` with `run=h_ceiling_0`, `h_ceiling_epoch_3.pt`, `device=cpu`, explicit train/validation measure files, `metrics=[]`, two development decision and press families, `CUDA_VISIBLE_DEVICES=""`, two OpenMP/BLAS threads, and a 4 GiB systemd scope. It completed with 10 records and bank digest `f80e62081b390dface3020f7b39709df902c6653bd6d8f232361da91a06c4597`.
- Artifact inspection: decision exports contain native and feedback `(4, 2, 19, 192)`, decoded feedback images `(4, 2, 16, 3, 112, 112)`, and actual endpoints `(4, 2, 3, 112, 112)`. Press exports contain native and feedback `(4, 6, 17, 192)`, decoded images `(4, 6, 14, 3, 112, 112)`, fresh context `(4, 3, 3, 3, 112, 112)`, and fresh one-step `(4, 3, 2, 3, 112, 112)`.
- Focused remote regression: `pytest -q tests/test_decoded_feedback.py` passed (`1 passed in 1.73s`) under the same CPU scope.

## Deliberate limits

- The path is an evidence exporter: readout fitting, rater logic, and statistical comparison remain downstream.
- It supports capped lamp-off Dino sections and rejects other training lamp settings; the smoke covered a small development subset only.
- No confirmation data, GPU work, or active training/scoring checkout/output was used.
