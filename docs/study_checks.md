# Study completion and recipe preview

A study run records its resolved training recipe, saved config and weights when training completes. Repeating a run skips training only when that evidence still matches. Local paths and W&B settings do not change the recipe. Data is identified by content so it may be relocated. Training data and any wood texture must match the recorded evidence. A changed recipe, modified weights or modified saved config stops the run for inspection; choose a new run name or move the existing run aside before training again.

An interrupted run without final weights moves to `interrupted/` on the next launch. If final weights exist without `train.ok`, inspect them first. For a run started by this version, adding `train.ok` by hand records recovery evidence from the recipe saved at launch. An older run without that evidence cannot be verified automatically: retain it for inspection and move it aside before launching again. Full-state checkpoints are removed after successful training; study runs do not support `resume=true`.

Measurements are skipped only when their settings, weights, input data, applicable banks, scoring source, dependencies and complete result match the study's evidence. The first result uses `measure_<split>.jsonl`; subsequent measurements use numbered files. Existing results, including legacy files and partial or invalid results, are preserved. Changed measurement inputs or scoring can therefore run again without retraining. Choice-only decoded feedback is remeasured because hashing its whole bank would read held sections. Move a pre-existing matching latents file aside before remeasurement; the runner only removes a latents file created by that measurement. After a hard kill, inspect and move the leftover latents file aside before retrying.

Cells can optionally name `comparator` and `intent` in their study config. Preview the resolved training differences without starting a run:

```sh
uv run scripts/study.py run sobal_dot cell=pmsl_dot_fixed15 --dry-run
```

This compares against `gmsl_dot_fixed15_beta45.6` and shows the latent prediction weight change. Multiple differences are displayed together; metadata documents the intent and does not change the run.

## Named result replay

`uv run scripts/study.py analyze dino_idm_gain --archive /path/to/e3-records` verifies the
registered prediction hashes and writes the primary scores, comparison table and figure under
`results/dino_idm_gain/archive`. This covers the registered lamp-off height contrast, not the
separate calibration or head-use diagnostics. `--published` reads only a checksum-pinned cached
bundle when one is configured; if absent from cache it downloads the pinned HTTPS bundle and
verifies it. No release is configured yet.

To measure verified completed fits, run `uv run scripts/study.py measure dino_idm_gain`.
To train missing fits first, run `uv run scripts/study.py reproduce dino_idm_gain`. Set
`paths.data` and `paths.runs` in `configs/local/local.yaml` or pass `--data-root` and
`--runs-root`. The pinned training and native-display development inputs must be present under
`datasets/`; the lamp is explicitly rendered off for measurement. This selects twelve fits,
three training epochs each, and requires a GPU and sufficient space for the checkpoints and
prediction records. The original twelve fits took about eight hours on two RTX 5080 GPUs; allow
roughly 16 GPU-hours for training and additional time for measurement. Fresh estimates may differ from the frozen packet. Use `--records` and
`--output` to choose separate locations. Result records contain checksummed predictions and their
training and checkpoint identities. Historical intermediate checkpoints require a matching saved
checkpoint proof. Existing matching records are reused after their runs and artifacts are verified.

Use a study name with `--result <name>` when it contains several results. Run
`uv run scripts/study.py --help` for the full command list. Select a local archived manifest and
its prediction files with `--archive`; its checksum must match the pinned result or an explicit
`--archive-sha256`. They are separate from newly measured records.

E5 uses frozen cross-validation folds for the registered command baseline, preserving group
assignments when equal-sized groups are ordered differently across platforms. The post hoc subset
refits its folds.
