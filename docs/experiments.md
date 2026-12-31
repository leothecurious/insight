# Data and experiments

Datasets and checkpoints live under `$STABLEWM_HOME` (swm defaults to `~/.stable_worldmodel/`). Set machine-specific paths in `configs/local/local.yaml`, copied from `configs/local/local.yaml.template`. The LeWM releases (PushT, TwoRoom) are on [Hugging Face](https://huggingface.co/collections/quentinll/lewm); extract with `tar --zstd -xvf archive.tar.zst`.

Record MovingDot with `uv run scripts/collect.py name=dot1m_train sequences=1000000 seed=10`, and independent files `dot1m_val` (seed 11, `first_episode=1000000`, 10,000 sequences), `dot1m_probe` (seed 12, `first_episode=1010000`, 300,000), and `dot1m_test` (seed 13, `first_episode=1310000`, 10,000). For 3-dots use `data=threedots` and names `threedots1m_train`, `threedots1m_val`, `threedots1m_probe`, and `threedots1m_test` with the same counts, seeds and episode ranges. Record Dino with `data=dino policy=bernoulli`; its frame spec's `decoy`, `ceiling`, `lamp` and `cloud_scale` kwargs default to off. Recorded non-default frame kwargs must match.

## Train, evaluate and measure

```bash
uv run scripts/train.py data=tworoom run=lewm_tworoom_0 seed=0
uv run scripts/eval.py run=lewm_tworoom_0 weights=lewm_tworoom_epoch_100.pt protocol=lewm_tworoom
uv run scripts/measure.py run=lewm_tworoom_0 weights=lewm_tworoom_epoch_100.pt
```

Repeat training with the same settings and `resume=true` to resume its full training checkpoint. The data shuffle can repeat after resuming, even at an epoch boundary. Restart matched fits from the beginning. The TwoRoom evaluation preset uses one context frame and preserves the checkpoint's training history; set `num_eval=200` for our reproduction. Evaluation writes `eval_results.jsonl`; `dataset=<file>` selects a held-out split. Pair arms by each task's episode, start and goal.

Measurement writes `measure_results.jsonl`. When `data.measure.files` is configured, it fits probes on the first file and scores the second; an explicit measurement override takes precedence over the saved training configuration. Choose the files for the intended split explicitly when overriding defaults. Without measure files it uses the saved training and validation split; for matched training runs pass the same `+data.split.seed=0` and use the same dataset and measurement windows. `weights=random` measures an untrained model or evaluates a random-action policy. `embedding=backbone_cls pred_copy=null` reads pre-projector CLS features; for example, use `'metrics=[{name:rank_spectrum,validation_only:true,max_frames:4000}]'` to measure rank on up to 4,000 held-out frames. `latents_path` reuses encodings from the same checkpoint and sampled windows.

## TwoRoom wood

`+experiment=tworoom_wood/lewm` trains LeWM on TwoRoom with the released wood background; `tworoom_wood/lewm_sigreg025` and `tworoom_wood/motionjepa` are compared with it. Set `paths.wood_texture` in `configs/local/local.yaml` first. Train, then plan from 250 starts at goal offset 25 with budget 50, and at offset 50 with budget 100:

```bash
uv run scripts/train.py +experiment=tworoom_wood/lewm run=lewm_tworoom_wood_3072 seed=3072
uv run scripts/eval.py run=lewm_tworoom_wood_3072 weights=lewm_tworoom_wood_epoch_10.pt protocol=lewm_tworoom num_eval=250
uv run scripts/eval.py run=lewm_tworoom_wood_3072 weights=lewm_tworoom_wood_epoch_10.pt protocol=lewm_tworoom num_eval=250 goal_offset_steps=50 eval_budget=100
```

## Dino presets

`+experiment=dino/pldm` composes the Dino training recipe and optimized PLDM loss; `+experiment=pldm/dino_optimized` selects only the loss and requires the caller to choose data and training settings. The training recipe follows Motion-JEPA's default Dino settings: 112 px, history 3, batch 128, AdamW and warmup-cosine schedule. Three epochs of 3,333,120 recorded sequences produce 78,120 optimizer steps; unlike the release's fresh sequences, each recorded sequence is seen three times. Checkpoints are kept at steps 19,530 and 39,060 and at the end. The dataset's recorded non-default environment kwargs must match the frame spec. Historical files without recorded kwargs are compatible with constructor defaults. If the ordinary, uncapped training file is absent, record four-frame clips with `uv run scripts/collect.py data=dino policy=bernoulli name=dino_train sequences=3333120 chunk=1280 steps=3 seed=10`; record independent validation and probe files with matching frame kwargs.

### Capped Dino files

The `dino_latent_contribution` and `dino_lamp` studies use 24-step sequences with a per-episode ceiling height. Keep them in a separate `paths.data` from the ordinary files, which share the `dino_train`, `dino_val` and `dino_probe` names:

```bash
uv run scripts/collect.py data=dino policy=bernoulli steps=24 chunk=500 \
  'data.frames.kwargs.ceiling=[0.8,0.995]' '+data.frames.kwargs.ceiling_levels=[0.8,0.86,0.95,0.995]' \
  name=<name> sequences=<sequences> seed=<seed> first_episode=<first>
```

| `name` | `sequences` | `seed` | `first_episode` |
| --- | --- | --- | --- |
| `dino_train`, `train_<lamp>` | 216500 | 101 | 10000000 |
| `dino_val`, `val_<lamp>` | 5000 | 102 | 11000000 |
| `dino_probe` | 5000 | 103 | 12000000 |
| `fit_<lamp>` | 7500 | 203 | 20000000 |
| `held_<lamp>` | 2000 | 204 | 21000000 |

`<lamp>` is `coupled` or `replay`, recorded with `data.frames.kwargs.lamp=<lamp>` added. `fit_off` and `held_off` are recorded without it, and the lamp-off training and validation files are `dino_train` and `dino_val`.

### Development measurement

For development measurement use `+experiment=dino/measure_development`: it fits on `dino_probe.h5`, scores on independent `dino_val.h5`, and selects the bank's `development` split. Supply independently recorded files with the expected names (or override `data.measure.files`) and a compatible bank built with `scripts/bank.py`. Its frame settings must match the trained model and bank. Generic Dino and `+experiment=motion_jepa/measure` measurement also default to these files, and reversal scoring defaults to development. For Motion-JEPA test measurement, explicitly select `'data.measure.files=[dino_probe.h5,dino_test.h5]'`. Historical saved Dino configs that implicitly select `dino_test.h5` are rejected; choose files or a preset explicitly before measuring. If the saved training validation path itself is `dino_test.h5`, use a training config with development validation for development measurement; it is loaded even when measurement files are overridden. Use `+experiment=dino/measure_evaluation` to select `dino_test.h5` and the evaluation bank. Override `data.measure.files=[<fit.h5>,<held.h5>]` and `reversals.split=development|evaluation` independently for custom selections; filenames do not determine the bank split.

For the paired lamp diagnostic, measure both frozen models with the same native fit and held windows, `windows.start=any_start`, and the development bank:

```bash
uv run scripts/measure.py run=<run> weights=<checkpoint.pt> +experiment=dino/measure_development \
  '+data.measure.files=[<fit.h5>,<held.h5>]' windows.start=any_start \
  '+lamp={bank:dino_bank,batch_size:32}' reversals=null
uv run scripts/compare_lamp.py <coupled.json> <replay.json> <summary.json>
```

The preset selects 5,000 fit and 1,000 held windows. The diagnostic needs fresh checkpoint-native latents, so leave `latents_path` unset. Its output beside each checkpoint contains resolved configurations and case records. Inspect incomplete or unresolved cases before interpreting the template-weighted comparison.

For capped Dino image-feedback evidence, use `+experiment=dino/export_development` with `scripts/measure.py`. This requires a trained LeWM checkpoint with three-frame history, frameskip 1 and capped Dino frames, plus its decoder at `<run>/decoder/<checkpoint.pt>`. The export uses the saved training lamp display. For grounded comparisons, supply a verified development-only bank through `decoded_feedback.bank`, retaining the original case indices. It fits the original training transforms and scalers, then writes per-family artifacts and a manifest alongside the checkpoint by default. This export-only preset does not sample probe windows or write latents. Set `decoded_feedback.output` to choose a new output directory. To combine the export with latent-based metrics, enable those metrics and select the intended measurement files; `latents_path` can reuse a verified cache. Explicitly setting `data.measure.files` also extracts windows, including when only decoded feedback is enabled.
