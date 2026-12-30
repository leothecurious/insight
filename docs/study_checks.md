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
registered prediction hashes and writes `analysis.json`, descriptive CSV tables and `provenance.json` under
`results/dino_idm_gain/archive`. This covers the registered lamp-off height contrast; separate
calibration and head-use diagnostics use other records. Offline analysis requires no W&B login.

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

The result commands accept the result name directly, for example:

```bash
uv run scripts/study.py measure decision --data-root /path/to/data --runs-root /path/to/runs
uv run scripts/study.py reproduce e5_effect --data-root /path/to/data --runs-root /path/to/runs
```

Paths below are relative to the data root. Each listed fit is required only if a verified matching
run is not already present. Training requires a GPU; measurement also needs the specified
checkpoints and development inputs. The training budget is the number of fits and optimizer steps
below; allow additional time and storage for measurement and checkpoints.

- `dino_idm_gain`: 12 fits, three seeds in each of four lamp conditions, 77,880 updates per fit;
  final checkpoints. Training uses `datasets/{train,val}_{replay,coupled}.h5`; measurement uses
  `datasets/{fit,held}_{replay,coupled}.h5`, rendered with the lamp off. The observed training
  cost is about 16 GPU-hours in total.
- `sigreg_sensitivity`: 12 separate fits with SIGReg 2.0, the same steps, files and checkpoints as
  E3. It applies the E3 rule as a labeled sensitivity.
- `grounded_gain`: 12 final checkpoints: six original IDM fits shared with E3 and six grounded
  IDM fits. Each new fit uses the three-epoch recipe; the inputs are the E3 files above.
- `decision`: six final fits, MotionJEPA and PLDM at seeds 2–4, three epochs each. It needs
  `datasets/{train,val,fit,held}_off.h5` and `dev.npz` at the data root. Seed 4 is exploratory.
- `e5_effect`: the four Decision fits at seeds 2–3; it needs `datasets/{train,val,fit,held}_off.h5`
  and `e5/cases.npz` plus `e5/folds.txt` at the data root. It does not use `dev.npz`.
- `feature_panel`: nine final fits, seven at seed 1 and two PLDM fits at seed 0, using the
  configured training recipes. It needs `datasets/{train,val,fit,held}_off.h5`. Its additional
  seed-1008 initialization uses the verified LeWM configuration and requires no extra fit.
- `dino_tag_pilot`: four MotionJEPA fits at seed 1, each capped at 5,000 steps; both step 0 and step 5,000
  checkpoints and their sidecars are required. It needs `datasets/dino_train.h5`,
  `datasets/dino_probe.h5` and `datasets/dino_val.h5`; see the [tag pilot](tag_pilot.md).

Pinned local historical manifests are supported for the first six results. The pilot requires
verified local records. Preview any named result with `--dry-run`; candidates are not verified.
Tables retain the analysis precision, identify units in their column names, and separate the
registered comparisons from post hoc sensitivities. E5 heights are fractions of the jump apex. `provenance.json` identifies the input
manifest, analysis and available training, measurement and W&B sources; missing historical
metadata is null. Output is staged atomically. Existing matching output is reused without
rewriting its provenance. For live research training, add this to the local Hydra config,
using the study name as the group; offline replay needs no tracker.

```yaml
wandb:
  enabled: true
  config:
    group: dino_lamp
```
