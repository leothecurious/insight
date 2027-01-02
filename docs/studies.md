# Studies and sweeps

A file under `configs/study/` lists each comparison's models, overrides, frozen recipe and seeds. Each experiment's base config names the measure configs for its splits. `scripts/study.py` runs training followed by measurement for each split and skips finished steps. An interrupted run restarts from scratch, with its old directory moved to `<runs>/interrupted/`. W&B schedules runs and holds their training logs and measurement summaries, grouped by study.

Give each checkout its own environment (`uv sync --frozen`). Create a grid sweep over cells and seeds, then start an agent per GPU with the printed command:

```bash
uv run scripts/study.py sweep sobal_dot --cells 'msl_*' --seeds 0,1 paths.runs=...
CUDA_VISIBLE_DEVICES=0 uv run --project . wandb agent <entity>/<project>/<sweep id>
```

`--seeds` gives the seeds to run for every selected cell, replacing the cells' own lists.

A study is one sweep. Rerun failed cells with `study.py run`, or start a new sweep with `--cells`. Agents share a queue; small toy runs can fit several agents on one GPU, each with its own data loader workers. Push-T runs already fill a GPU.

Run a cell by hand without W&B: `uv run scripts/study.py run sobal_dot cell=msl_dot_chg15 seed=0`. Hyperparameter tuning uses a native W&B sweep running `study.py run ... --trial` for one cell, scored on a validation metric such as `measure/val/rollout_probe.r`. Change the cell in the sweep file to tune another: `wandb sweep -e <entity> -p <project> configs/sweep/sobal_lr.yaml`. Trial names are `<cell>_<W&B run id>`.

For MotionJEPA on scrolling terrain, add `+nuisance=terrain_scrolling +loss.forward.mask_terrain_diff=true` to mask terrain differences; omit the loss override to retain them.

A coloured ground light uses the same strip and the same mask. `+nuisance=ground_light_blinking` swaps each episode's colour with its complement every frame, `+nuisance=ground_light_steady` holds it, and `+loss.forward.mask_terrain_diff=true` hides it from the difference encoder alone.

`dino_ground` holds the texture cells for LeWM, LeWM-Action, LeWM-Pixels and LeWM-Motion at seed 1 and the light cells for LeWM-Motion at seed 2. Its `terrain_readout` and `ground_light_readout` results read runner height, cactus position and the other drawn state at both embedding layers after 19,530 updates, with every model shown the ordinary ground and both versions of its nuisance. They use the same files as `dino_flicker` below.

A faint tint covers the whole image instead. `+nuisance=tint_flicker` flips the sign of each episode's colour offset every frame, `+nuisance=tint_steady` holds it, and `+loss.forward.mask_tint_diff=true` removes it from the difference encoder's input alone.

`dino_flicker` holds these three LeWM-Motion cells at seeds 2 and 3. Its `flicker_readout` result reads runner height, cactus position and the other drawn state at both embedding layers after 19,530 and 39,060 updates, on each model's own display and on the same scenes without the tint. Use ordinary 112 px `dino_train.h5`, `dino_val.h5` and `dino_probe.h5` in `<paths.data>/datasets/`.

`dino_camera` trains LeWM-Motion (MotionJEPA's objective) on capped Dino with a textured sky (`+nuisance=[backdrop,camera_sway_still]`): the camera is held, swayed (`camera_sway`), or swayed in the frames and held in the difference encoder's input (`+data.frames.steady_difference={camera: {rate: 0}}`). It reads the [capped files](experiments.md#capped-dino-files) `dino_train.h5`, `dino_val.h5` and `dino_probe.h5`.

## TwoRoom · Randomized door feasibility

`tworoom_random_door` uses the native 224 px physics and draws 112 px observations. Each episode holds one uniformly sampled door center; the default interior range is 35–189 in native coordinates and can be changed with `data.frames.collect_variation.door.position`. The normal fixed-door geometry, speed and size stay fixed. Collect an independent file with `scripts/collect.py data=tworoom_random_door`, setting `name`, `sequences`, `steps`, `seed`, `first_episode`, `chunk` and `policy` explicitly. Its open-loop heading policy differs from the released door-aware weak expert and avoids a door-dependent policy cue. Measure wall contact and door-dependent transitions before selecting a dataset budget.

For door-aware data, `mkdir -p datasets` followed by `uv run scripts/collect_tworoom_expert.py datasets/tworoom_random_door.h5 --episodes 10000 --steps 100 --seed 3072` records the pinned stable-worldmodel expert in native Gym. Set `paths.data=.` when running the named study to select this file. It samples opposite-room starts and goals in both directions and an independent integer door center uniformly from 35 through 189 native pixels per episode, as supported by the native environment. The state-only rows include goals and episode seeds; the adjacent provenance file records the collection settings. This policy observes door geometry, so its actions may reveal that geometry.

The pilot uses seed 3072, three observations, frameskip 5, 10 epochs, batch size 64, and the existing fixed-door 8-dimensional motion target with a 10% held-episode validation split. It probes agent coordinates and the active door center. The released fixed-door dataset is an external reference with different collection. Preview the pilot with `uv run scripts/study.py run tworoom_random_door cell=motion_tworoom_random_door --dry-run`. The source MotionJEPA game registry uses a 192-dimensional difference target; the pilot retains this repository's fixed-door setting.

## Dino · Development graded action magnitude

`action_magnitude` compares four selected seed-1 latent-feedback recipes on 110 development histories and the nested 87 unchanged-heart histories. The fixed projector height readout must resolve the real-frame ceiling contrast before forecasts are reported. The two selected image-feedback recipes need decoder checkpoint binding before they can be added. The table includes all adjacent ceiling pairs and steps, with simulator, real and eligible forecast branch shifts. Eligibility uses the step-four middle-pair real-frame gate.

```bash
uv run scripts/study.py reproduce action_magnitude --dry-run
uv run scripts/study.py measure action_magnitude --data-root /path/to/data --runs-root /path/to/runs --records /path/to/records
uv run scripts/study.py analyze action_magnitude --records /path/to/records
```

Place the development graded cases at `prediction/cases.npz` and the lamp-off fitting and held files under `datasets/` in the data root. The command verifies their registered hashes. The selected historical fits lack the runner’s study training proofs; the PLDM fit also lacks segment provenance. They cannot currently be reused or replayed through this result. `measure` requires verified fits; `reproduce` trains missing fits and is a fresh-training command. Earlier development outputs need a verified archive manifest before `analyze` can consume them.

[TwoRoom frozen motion-head swaps](tworoom_motion_swaps.md) measure paired path and nuisance swaps.

## Dino · Does tag motion change which physical features remain readable?

`dino_tag_motion` compares LeWM, LeWM with inverse dynamics and MotionJEPA on the same ordinary Dino recordings. Each recipe sees either no tag, a stationary tag or a moving tag. A fourth MotionJEPA cell keeps the moving tag visible and removes its contribution to the signed image difference. Preview that contrast first:

```bash
uv run scripts/study.py run dino_tag_motion cell=motion_dino_tag_moving_masked --dry-run
uv run scripts/study.py sweep dino_tag_motion --cells 'motion_dino_tag_*'
```

Omit the cell filter to include all ten cells. The example seeds are 2, 3 and 4. The tag seed is fixed across cells. Use ordinary 112 px `dino_train.h5`, `dino_probe.h5` and `dino_val.h5` in `<paths.data>/datasets/`. The shared measurement fits linear probes for runner height and cactus position on each model's native display. Comparing reliance on colour and scene content requires separate controlled swaps.

## Dino · Does a visible command change the benefit of inverse dynamics?

The `dino_lamp` study trains PLDM with and without inverse dynamics (seed 0) and LeWM (seed 1) under the lamp-off, coupled and replayed lamps; LeWM without inverse dynamics has no lamp-off arm. Each cell's lamp selects its training, validation and measurement files ([recording commands](experiments.md#capped-dino-files)). Two further LeWM cells with inverse dynamics train at seed 2 on the coupled files and encode a second view for the inverse head: `lewm_dino_idm025_coupled_viewcoupled` reads it from the coupled files, compared against the seed-2 `lewm_dino_idm025_coupled` run of `dino_idm_gain`, and `lewm_dino_idm025_coupled_viewreplay` reads it from `train_replay.h5` and `val_replay.h5`, compared against `viewcoupled`. Measurement also needs the bank, `dino_bank.npz`, in the datasets directory.

```bash
uv run scripts/study.py run dino_lamp cell=lewm_dino_idm025_coupled seed=1 --dry-run
uv run scripts/study.py sweep dino_lamp
```

## Dino · Does latent prediction complement observation prediction?

The [Dino latent-contribution study](../configs/study/dino_latent_contribution.yaml) compares
`dino_pixel_latent` (latent and future-pixel prediction) with `dino_pixel_only` (future-pixel
prediction), both with SIGReg. The matched historical fits used seeds 1–3 at revision
`317b601882e2bbe0eefb1a09d34528240d814642`, named `hp_h_<seed>` and `hp_p_<seed>`. Both use
pixel weight 10 and SIGReg weight 0.09. Preview the resolved difference without training:

```bash
uv run scripts/study.py run dino_latent_contribution cell=dino_pixel_only seed=1 --dry-run
uv run scripts/study.py run dino_latent_contribution cell=dino_pixel_latent seed=1 --dry-run
```

Place the lamp-off recorded `dino_train.h5` and `dino_val.h5` in `<paths.data>/datasets/`. The training and validation files used by the finished fits have SHA-256 `7b60cecbde803d14721b1f423796706307e0d35471eb037b6fdbc686cb98e5e8` and `96254aec39070267efdaeb66e8233d3105d41d185da0943cc512f11b2c33d22c`, respectively. The saved fits used 3,322,880 training windows, 77,088 validation windows and 77,880 updates per fit. Use a separate run directory and tracker identity for any new execution.

The study's standard measurement uses development only. The H/P height and safe-choice endpoints use a separate reviewed measurement procedure and release gates.

Without `seed=<n>`, running a cell by hand uses the first listed seed, here 1. The development measurement also needs `dino_probe.h5` and `dino_bank.npz` in the configured datasets directory, alongside the validation file. The probe is fitted on the probe file and the development bank selects the reversal families.

`latent_contribution_development` compares H minus P on the strict Decision endpoint at
SIGReg 0 and 0.09 for seeds 1–3. `latent_contribution_extension` adds seeds 4–6 and reports
both blocks and their interaction, `(H−P at 0) − (H−P at 0.09)`, with t intervals over
complete eligible seeds. The registered criterion tests whether the interval excludes zero and
whether the new-seed mean agrees in sign. Failed gates remain visible and are
excluded from the intervals. These are the same development cases across seeds, not independent
test sets. Historical cross-setting pairing for seeds 2–3 has not been established; matching seed
numbers alone does not establish it. Historical archives are not converted by these commands.

```bash
uv run scripts/study.py reproduce latent_contribution_development --dry-run
uv run scripts/study.py reproduce latent_contribution_extension --dry-run
uv run scripts/study.py run dino_latent_contribution cell=dino_pixel_latent_sigreg0 seed=2 --dry-run
uv run scripts/study.py run dino_latent_contribution cell=dino_pixel_only_sigreg0 seed=2 --dry-run
uv run scripts/study.py run dino_latent_contribution cell=dino_pixel_latent_sigreg0 seed=3 --dry-run
uv run scripts/study.py run dino_latent_contribution cell=dino_pixel_only_sigreg0 seed=3 --dry-run
```

Both named results require verified training and measurement records for every listed cell and
seed. Their CPU measurement is a fresh scoring procedure; gate and strict-count equivalence to
the registered CUDA scorer has not been established. The historical SIGReg 0 seeds 2–3 used
RTX scoring; the 0.09 archive used source-device parity and CPU analysis. Their cross-setting
pairing remains unverified, and the pooled result is labelled accordingly. A verified-match
sensitivity is unavailable until pairing evidence is supplied. They reuse the feedback measurement's real-frame gate and decoded endpoint; the latent
route is measured by `feedback_switching` separately. Previewing a result does not verify historical fits.

## Dino · Representation panel

For `representation_panel`, place the capped development probe file as `datasets/dino_probe_capped.h5` and the training and validation files as `datasets/train_off.h5` and `datasets/val_off.h5`. Preview inputs and fit candidates with:

```bash
uv run scripts/study.py reproduce representation_panel --data-root "$DATA_ROOT" --runs-root "$RUNS_ROOT" --dry-run
```

The panel draws 3,464 probe episodes and tops up with 1,536 validation-file episodes; 1,000 further validation episodes are held out. Each layer uses 500 validation-selected residual-probe passes and computes diversity on the same 4,000 held frames. Fresh records require verified training proofs. Historical panel records are not supplied as an archive.

## Reproduce a result

Named results select a comparison from study cells. For a verified local archive, run
`uv run scripts/study.py analyze dino_idm_gain --archive /path/to/records`. Replace the result
name and records path to replay another comparison. Each result points to its study configuration
and analysis.

- [`dino_idm_gain`](../configs/study/dino_lamp.yaml) — inverse-dynamics gains in lamp-off height R² under replay versus command lamps ([analysis](../insight/analysis/dino_idm_gain.py)).
- [`sigreg_sensitivity`](../configs/study/dino_lamp_extensions.yaml) — the same gain contrast at SIGReg weight 2.0, in R² ([analysis](../insight/analysis/dino_idm_gain.py)).
- [`inverse_view`](../configs/study/dino_lamp.yaml) — lamp-off R² of five physical variables when only the inverse head sees the replayed lamp ([analysis](../insight/analysis/lamp_readout.py)).
- [`inverse_view_matched`](../configs/study/dino_lamp.yaml) — matched second-pass inverse views alone; the earlier single-pass references remain in `inverse_view`.
  Preview with `uv run scripts/study.py reproduce inverse_view_matched --dry-run`. To measure completed fits, run `uv run scripts/study.py measure inverse_view_matched --data-root DATA --runs-root RUNS --records RECORDS`; reuse requires compatible training proofs, checkpoints and inputs. Analysis replay requires a matching checksummed archive. `reproduce` trains missing fits.
- [`inverse_loss_swap`](../configs/study/dino_lamp.yaml) — validation inverse-dynamics error with the trained lamp on screen and with the other one ([analysis](../insight/analysis/lamp_inverse_loss.py)).
- [`sigreg_readout`](../configs/study/dino_lamp_extensions.yaml) — the same readouts at SIGReg weight 2.0 ([analysis](../insight/analysis/lamp_readout.py)).
- [`grounded_gain`](../configs/study/dino_lamp_extensions.yaml) — grounded minus original IDM height R² under each lamp ([analysis](../insight/analysis/dino_grounded_gain.py)).
- [`decision`](../configs/study/dino_decision.yaml) — MotionJEPA versus PLDM on matched choices, reported as correct, unsafe and tied counts, with per-factor response and switching and an exploratory, retrospective, oracle-assisted shared-offset classification in `decision-diagnostics.csv` ([analysis](../insight/analysis/decision.py)).
- [`e5_effect`](../configs/study/dino_decision.yaml) — MotionJEPA versus PLDM press-effect forecasts and simulator outcomes, including height RMSE ([analysis](../insight/analysis/dino_effect.py)).
- [`representation_panel`](../configs/study/dino_features.yaml) — principal six-model physical readouts and diversity on the same held frames ([analysis](../insight/analysis/representation_panel.py)). This fresh result does not include matched initialization or shuffled-label controls.
- [`feature_panel`](../configs/study/dino_features.yaml) — five feature readouts across objectives. Four scores are R² and cloud position is mean cosine similarity ([analysis](../insight/analysis/dino_features.py)). The archived `hp_h` and `hp_p` cell IDs identify pixel-plus-latent and pixel-only fits.
- [`dino_tag_pilot`](../configs/study/dino_tag_pilot.yaml) — moving-tag, static-tag, absent-tag and difference-masked MotionJEPA comparisons at initialization and 5,000 steps ([analysis](../insight/analysis/tag_motion.py)).

`measure` starts from verified weights;
`reproduce` checks the fixed inputs before training missing fits and measuring them. Decision and
E5 use separate development case banks; E5 also requires `e5/folds.txt` alongside its case file.
Input locations, outputs, cost and exact commands are in [study checks](study_checks.md#named-result-replay).

The [Sobal dot study](../configs/study/sobal_dot.yaml) uses `msl` for latent prediction, `gmsl`
for latent plus observation prediction, and `pmsl` for observation prediction. `fixed15` denotes
per-episode noise at α 1.5 and `chg15` per-frame noise. The [study checks](study_checks.md) show a
dry-run comparing cells. The [measurement guide](experiments.md) explains the normalized position
error.

For the paired inverse-head displacement comparison, supply the archived `heads.zip` directly.

```bash
uv run scripts/replay_displacement.py /path/to/heads.zip
```

The [replay script](../scripts/replay_displacement.py) verifies the bundle checksum and recomputes
height R², paired gains and the joint episode-bootstrap interval against the archived comparison.

To add a comparison, define its result in the study YAML with its cells, seeds, checkpoint selectors, pinned inputs, measurement and analysis targets. Place the table mapping in the analysis module as `write_tables(name, analysis, output)` and use the shared CSV writer; keep the analysis values and record identity unchanged.

`feedback_switching` compares image and latent intermediate feedback on each H checkpoint,
with the same decoded and re-encoded final image and ordinary heart classifier. Its original
real-frame gate controls whether forecasts are reported; paired intervals resample the 39
crossed-family development templates separately within each seed. The result needs `dev.npz`
and `datasets/fit_off.h5` and `datasets/held_off.h5` in addition to its training inputs.

```bash
uv run scripts/study.py reproduce feedback_switching --dry-run
```

The decoder checkpoint and its configuration are included in result reuse checks. Historical
records have not been converted to this result format; this command describes fresh runs.

## TwoRoom command indicator

`tworoom_door_indicator` crosses LeWM and paired inverse dynamics with coupled or replayed
command indicators on the randomized-door pilot data. The five oldest-to-newest command pairs
appear as two rows of grayscale patches below a 96-pixel scene; each coordinate maps −1 to 1
onto intensities 1 to 255. Missing commands before the episode starts are black. The full scene
is resized to reserve the panel, so it remains visible without overlaying the environment.

Replay pairs episodes by a seeded, split-local random derangement within equal episode lengths.
For unmatched lengths, the donor can change by step to preserve the distribution of displayed blocks
over training clips. Every row retains its view across windows. Replay can therefore change temporal
continuity for those exceptional episodes. The original state rows and commands are unchanged.

Set `command_indicator=off` in measurement or evaluation to keep the 96-pixel scene and render a
blank panel. Planning requires this explicit setting; active indicators need a dataset command source.

## Dino · Fresh development timing records

The saved fresh timing analysis accepts the frozen 120-family case packet and completed
per-fit development records. The case packet has SHA-256
`7be5c7bc2dcfc6065e1d2588130a3cf1bb715222f7b3b2accad8d18d2bda493b`.
Place each fit's `result.json`, `new.npz`, `calibration.npz` and `complete.sha256` in its own
directory under the records directory. The analysis verifies the listed checksums and case
alignment, retains failed readout gates, and reports signed timing errors and paired template
intervals. The packet and records are separate inputs; this command does not measure models.

```bash
uv run -m insight.analysis.action_timing /path/to/cases.npz /path/to/records /path/to/new-output
```

The output includes the individual paths, the registered PLDM-without-IDM versus
LeWM-Motion and image-versus-latent comparisons, and input identities. Intervals resample
30 templates conditional on the fitted models. The coverage table distinguishes missing
receipts from failed gates, and `replay_complete` requires all 17 eligible fits to have
scored rollout paths and all registered comparisons to be available.
Full study measurement and training-cell binding are not available through this analysis.

## Dino · One correction before the press

On the same packet, `insight.metrics.feedback_correction` compares latent feedback, one decoded and
re-encoded prediction just before the decisive press, and image feedback at every step. All arms
decode and re-encode the last prediction. It takes the [timing request](timing_measurement.md), runs
on CPU and writes the same record folder, adding the height error and the distance to the true frame's
encoding of the state entering each step.

```bash
uv run -m insight.metrics.feedback_correction request.json
uv run -m insight.analysis.feedback_correction /path/to/cases.npz /path/to/records /path/to/new-output
```

The analysis reports each fit separately with paired intervals over the 30 templates. Forecast effects
near zero can change sign between devices, so report signed error beside the counts. Older predictions
in the history stay uncorrected in the single arm.

## TwoRoom · Randomized doorway objectives

`tworoom_random_door` compares the Motion pilot with selected LeWM, LeWM-Action and LeWM-Pixels recipes on the same recorded trajectories and seed 3072. LeWM uses SIGReg weight 0.09; LeWM-Action adds paired standardized inverse dynamics at weight 0.25. LeWM-Pixels uses SIGReg weight 0, latent weight 1 and pixel weight 10. Preview a recipe with:

```bash
uv run scripts/study.py run tworoom_random_door cell=lewm_tworoom_random_door_idm025 --dry-run
```
