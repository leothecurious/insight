# Fresh development timing measurement

`insight.metrics.action_timing` checks the independent calibration of one checkpoint, forecasts signed heights on the three matched original-context paths when the registered gate passes, and writes the record that `insight.analysis.action_timing` reads (see `docs/studies.md`). It does not establish training-cell provenance or publish a result.

For the verified historical replay, place the checkpoint at `<runs>/checkpoints/<run>/<weights>` with `config.yaml` and `config.json` beside it, the decoder weights and `config.json` under `<run>/decoder/`, and the readout data at `<data>/datasets/fit_off.h5` and `held_off.h5`. Run on CPU with one thread:

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run -m insight.metrics.action_timing request.json
```

`request.json` holds the arguments of `measure`:

- `run_dir`, `checkpoint`, `data_root`: the paths above.
- `cases`, `indices`, `coupled`, `replay`: the registered case packet and independent calibration files.
- `expected`: SHA-256 of `weights`, `decoder`, `config`, `model_sidecar` and `decoder_sidecar`.
- `features`, `feature_receipt`, `feature_receipt_sha256`: a saved feature export, its receipt and the receipt's verified hash. The receipt binds the export to the checkpoint, readout data and registered sample. Without all three, features are extracted on CPU; this can change signs near zero and was not validated for exact reproduction.
- `output_dir`: a new `<records>/<fit>` folder, named after the fit.
- `source`, `script`: the source revision and script identity, verified by the caller along with the training cell and tracker record.

One fit is partial coverage and does not reproduce the full comparison.
