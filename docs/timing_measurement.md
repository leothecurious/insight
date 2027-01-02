# Fresh development timing measurement

The callable measures real frames and three matched original-context paths. It checks the independent calibration and returns signed heights only when the registered gate passes. It does not establish training-cell provenance or publish a result.

For the verified historical replay, place the checkpoint at `<runs>/checkpoints/<run>/<weights>` with `config.yaml` and `config.json` beside it, and the decoder weights and `config.json` under `<run>/decoder/`. Place the readout data at `<data>/datasets/fit_off.h5` and `held_off.h5`. Supply the registered case packet, independent calibration files, saved feature export, its receipt and independently verified hashes. Run on CPU with one thread:

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run - <<'PY'
import torch
from insight.metrics.action_timing import measure

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
info, calibration, heights = measure(
    run_dir="<runs>/checkpoints/<run>", checkpoint="<runs>/checkpoints/<run>/<weights>",
    data_root="<data>", cases="<fresh-cases.npz>", indices="<calibration-indices.npz>",
    coupled="<calibration-coupled.h5>", replay="<calibration-replay.h5>",
    expected={"weights": "<sha256>", "decoder": "<sha256>", "config": "<sha256>",
              "model_sidecar": "<sha256>", "decoder_sidecar": "<sha256>"},
    features="<features.npz>", feature_receipt="<feature-result.json>",
    feature_receipt_sha256="<sha256>",
)
PY
```

The receipt binds the feature export to the checkpoint, readout datasets and registered sample. Without the feature inputs the callable extracts features on CPU; this can change signs near zero and was not validated for exact reproduction.

To use the saved-record analysis, the caller must independently verify the fit identifier, training-cell provenance, source revision, script identity and tracker record. Save `calibration` as `calibration.npz` and `heights` as `new.npz`; construct `result.json` from `info` with `fit`, `split="development"`, `cases=info["inputs"]["cases"]`, `families=120`, `packets=["new"]`, `device="cpu"`, independently verified `source` and `script`, and `scores={"new": info["scores"]}`. Write `complete.sha256` with the SHA-256 and filename of each of those three files. Place the files in `<records>/<fit>/` and pass the packet and records to the existing action-timing analysis, which verifies them and writes the CSVs. One fit is partial coverage and does not reproduce the full comparison.
