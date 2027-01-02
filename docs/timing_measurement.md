# Fresh development timing measurement

`insight.metrics.action_timing.measure` loads a checkpoint and decoder by their supplied SHA-256 digests, verifies the frozen fresh-development packet, fits the registered height readout and checks the independent real-frame calibration. When the gate passes it returns real-frame heights and the three matched original-context rollout paths, along with signed family counts and balanced RMSE. It returns the calibration arrays even if the gate fails. The `case_*` fields in the height arrays identify the aligned families.

The callable requires the lamp-off readout fitting and held files at `datasets/fit_off.h5` and `datasets/held_off.h5` under `data_root`, the three independent calibration files, the fresh development packet, and the checkpoint's actual training and validation data paths. It checks their registered hashes and the readout window and frame selections. The caller supplies the expected checkpoint, decoder and configuration hashes. The interface is available without opening a confirmation split:

```bash
uv run - <<'PY'
from insight.metrics.action_timing import measure

info, calibration, heights = measure(
    run_dir="<checkpoint-directory>", checkpoint="<weights>", data_root="<data-root>",
    cases="<fresh-cases.npz>", indices="<calibration-indices.npz>",
    coupled="<calibration-coupled.h5>", replay="<calibration-replay.h5>",
    expected={"weights": "<sha256>", "decoder": "<sha256>", "config": "<sha256>"},
)
PY
```

The returned arrays and identity are inputs to a result's recording and analysis procedure. This callable alone does not establish historical training-cell provenance or publish a result. Full analysis must retain the gate, checkpoint and input identities and the signed heights for every eligible fit.

For a readout fitted from a saved feature export, supply `features`, `feature_receipt` and `feature_receipt_sha256` together. The receipt binds the export to the checkpoint, readout datasets and registered sampling; the callable verifies the export hash before fitting the same height readout. Without those inputs it extracts the readout features on CPU.
