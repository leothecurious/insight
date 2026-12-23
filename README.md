<h1 align="center">insight</h1>

<p align="center"><i>A workbench for world-model objectives between latent prediction and pixel prediction.</i></p>

---

`insight` is for exploring loss formulations that bridge latent (JEPA) and pixel-level world modelling, and for measuring what each one does to the learned representation: what it encodes, how stably it trains, how much data it needs and how it holds up under nuisance. It provides a LeWM baseline and config groups for extending objectives, architectures and datasets over one data pipeline, training loop, metric suite and planner.

It is a thin research layer over three libraries:

| Library | Provides |
|---|---|
| [stable-envs](https://github.com/galilai-group/stable-envs) | batched simulators with explicit state; `render(state)` on the GPU |
| [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) | dataset format and loading, LeWM + SIGReg, checkpoints, planning |
| [stable-pretraining](https://github.com/galilai-group/stable-pretraining) | training loop, GPU transforms, monitoring callbacks |

The pipeline reads recorded state and action rows and draws frames from a shared *frame spec*. Training, measurement and planning use the same renderer and frame spec.

## Installation

Requires [uv](https://docs.astral.sh/uv/) and a CUDA GPU.

```bash
git clone https://github.com/leothecurious/insight
cd insight
uv sync
uv run pre-commit install  # ruff lint and format on every commit
```

Library versions are pinned to exact commits in `pyproject.toml`; `uv.lock` fixes the rest.

## Data

Datasets and checkpoints live under `$STABLEWM_HOME` (swm's default, `~/.stable_worldmodel/`). The LeWM releases (PushT, TwoRoom) are on [HuggingFace](https://huggingface.co/collections/quentinll/lewm); decompress with `tar --zstd -xvf archive.tar.zst`. The moving dot is recorded locally, in seconds: `uv run scripts/collect.py name=dot1m_train sequences=1000000 seed=10`, then `dot1m_val` (seed 11, `first_episode=1000000`, 10,000 sequences), `dot1m_probe` (12, `1010000`, 300,000) and `dot1m_test` (13, `1310000`, 10,000). 3-dots is recorded the same way with `data=threedots` and names `threedots1m_*`. Dino is recorded with `data=dino policy=bernoulli` and names `dino_*`; its knobs (`decoy`, `ceiling`, `lamp`, `cloud_scale`) are env kwargs of `data.frames.kwargs`, off by default.

For machine-specific dataset and checkpoint locations, copy `configs/local/local.yaml.template` to `configs/local/local.yaml` and set the paths there.

## Run an experiment

Give each training run a name. To resume from its full training checkpoint, repeat the training command with the same settings and add `resume=true`.

```bash
uv run scripts/train.py data=tworoom run=lewm_tworoom_0 seed=0
uv run scripts/eval.py run=lewm_tworoom_0 weights=lewm_tworoom_epoch_100.pt protocol=lewm_tworoom
uv run scripts/measure.py run=lewm_tworoom_0 weights=lewm_tworoom_epoch_100.pt
```

The TwoRoom evaluation preset uses one context frame and leaves the checkpoint's training history intact. Set `num_eval=200` to match the episode count used in our TwoRoom reproduction.

Evaluation writes `eval_results.jsonl`. Use `dataset=<file>` to evaluate a held-out split, and pair two arms by the episode, start and goal each task records. Measurement fits state probes on training episodes, scores them on validation episodes, and writes `measure_results.jsonl`. Use `latents_path` to reuse encodings from the same checkpoint and sampled windows. Use `weights=random` to measure an untrained model or evaluate a random-action policy.

For matched training runs, pass the same `+data.split.seed=0` to reserve the same episodes and use the same dataset and measurement window settings. Measurement uses the checkpoint's saved split. Select `embedding=backbone_cls` to read pre-projector CLS features. For example, measure effective rank on up to 4,000 held-out frames with `'metrics=[{name:rank_spectrum,validation_only:true,max_frames:4000}]'`.

## Run a study

A study file under `configs/study/` lists every model of a comparison with its overrides, frozen recipe and seeds; each experiment's base config names the measure configs of its splits. `scripts/study.py` turns a cell and seed into a train run followed by one measure run per split, skipping finished steps, so a new arm is a new entry. A run that was interrupted restarts from scratch, its old directory moved to `<runs>/interrupted/`. W&B schedules the runs, holds their training logs and the measure summaries, and groups them by study.

Give each checkout its own environment (`uv sync --frozen`), then reproduce a study with a grid sweep over its runs (cells x seeds) and start an agent per GPU with the command it prints:

```bash
uv run scripts/study.py sweep sobal_dot --cells 'msl_*' --seeds 0,1 paths.runs=...
CUDA_VISIBLE_DEVICES=0 uv run --project . wandb agent <entity>/<project>/<sweep id>
```

A study is one sweep: rerun cells that failed with `study.py run`, or start a new sweep with `--cells`. Agents share one queue, so small runs (the toy studies) fit several to a GPU: start the agent command two or three times with the same `CUDA_VISIBLE_DEVICES`. Each agent brings its own data loader workers. Push-T runs already fill a GPU.

A single run by hand, without W&B: `uv run scripts/study.py run sobal_dot cell=msl_dot_clean seed=0`. Hyperparameter tuning is a native W&B sweep whose command runs `study.py run ... --trial` for one cell, scored on a validation metric such as `measure/val/rollout_probe.r` (change `cell` in the file to tune another cell): `wandb sweep -e <entity> -p <project> configs/sweep/sobal_lr.yaml`. Trials are named `<cell>_<W&B run id>`.

## Layout

```
insight/     data and frames, losses, planning adapter, representation metrics
scripts/     Hydra entry points: train, eval, measure, and study.py for study files
configs/     one config root for every script, studies in study/ and W&B tuning sweeps in sweep/
tests/       regression tests for silent failures
```

For the optional paired lamp diagnostic, measure both frozen models on the development bank with the same native fit and held windows (`windows.start=any_start`, 5,000/1,000 windows). Use the ordinary `scripts/measure.py` command with `+experiment=dino_reversals/measure '+lamp={bank:dino_bank,batch_size:32}'`, the matching native `+data.measure.files=[<fit>,<held>]`, and `reversals=null`. The diagnostic draws fresh native held latents; do not set `latents_path`. The output beside each checkpoint contains the resolved configurations and case records. Compare them with `uv run scripts/compare_lamp.py <coupled.json> <replay.json> <summary.json>`. The summary reports template-weighted geometry and coverage; incomplete or unresolved cases require inspection before interpreting a comparison.

## License

MIT, except `insight/envs/dino.py` and `insight/losses/pldm.py`, which adapt the MotionJEPA Dino game and PLDM loss ([mkarmann/motion-jepa](https://github.com/mkarmann/motion-jepa), CC BY-NC 4.0) and are non-commercial.
