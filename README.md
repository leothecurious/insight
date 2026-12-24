<h1 align="center">insight</h1>

<p align="center"><i>A workbench for world-model objectives between latent prediction and pixel prediction.</i></p>

`insight` explores how world-model losses affect representations, training stability, sample efficiency and robustness to nuisance. One pipeline trains, measures and plans with shared frame rendering from recorded state and action rows.

It builds on [stable-envs](https://github.com/galilai-group/stable-envs) (batched simulators and rendering), [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) (datasets, LeWM and planning), and [stable-pretraining](https://github.com/galilai-group/stable-pretraining) (training and monitoring). Versions are pinned in `pyproject.toml` and `uv.lock`.

## Quickstart

Install [uv](https://docs.astral.sh/uv/), clone the repository and select its development branch:

```bash
git clone --branch dev https://github.com/leothecurious/insight
cd insight
uv sync
```

Generate small independent MovingDot datasets, train a tiny model and measure it on CPU. This is a pipeline smoke, not a research recipe. Files go under `./sample`.

```bash
uv run scripts/collect.py name=dot1m_train sequences=8 chunk=8 steps=4 seed=10 first_episode=80 paths.data="$PWD/sample"
uv run scripts/collect.py name=dot1m_val sequences=8 chunk=8 steps=4 seed=11 first_episode=88 paths.data="$PWD/sample"
uv run scripts/collect.py name=dot1m_probe sequences=8 chunk=8 steps=4 seed=12 first_episode=96 paths.data="$PWD/sample"
uv run scripts/train.py run=tiny_0 seed=0 +experiment=sobal_dot/base \
  paths.data="$PWD/sample" paths.runs="$PWD/sample" \
  trainer.accelerator=cpu trainer.precision=32-true loader.batch_size=4 \
  num_workers=0 loader.persistent_workers=false loader.prefetch_factor=null \
  loader.pin_memory=false monitor.enabled=false model.predictor.depth=1 \
  model.predictor.heads=2 model.predictor.mlp_dim=64 \
  +trainer.limit_train_batches=2 +trainer.limit_val_batches=1 \
  +trainer.enable_progress_bar=false
uv run scripts/measure.py run=tiny_0 weights=tiny_epoch_1.pt \
  +experiment=sobal_dot/measure_val paths.data="$PWD/sample" paths.runs="$PWD/sample" \
  device=cpu wandb=false probe_jobs=1 windows.n_train=8 windows.n_val=8 \
  windows.batch_size=4 windows.frames=5 windows.min_frames=5 \
  'metrics=[{name:rollout_probe},{name:shuffled_rollout_probe},{name:action_probe}]'
```

Expect datasets in `sample/datasets/`, a checkpoint and saved config in `sample/checkpoints/tiny_0/`, and `measure_results.jsonl` in that run directory. Larger training recipes normally require a CUDA GPU.

## Guides

- [Data, training, measurement and restart](docs/experiments.md)
- [Studies and sweeps](docs/studies.md)
- [Extending the pipeline](docs/extending.md)
- [Run naming](docs/naming.md)

For the optional paired lamp diagnostic, measure both frozen models on the development bank with the same native fit and held windows (`windows.start=any_start`, 5,000/1,000 windows). Use the ordinary `scripts/measure.py` command with `+experiment=dino_reversals/measure '+lamp={bank:dino_bank,batch_size:32}'`, the matching native `+data.measure.files=[<fit>,<held>]`, and `reversals=null`. The diagnostic draws fresh native held latents; do not set `latents_path`. The output beside each checkpoint contains the resolved configurations and case records. Compare them with `uv run scripts/compare_lamp.py <coupled.json> <replay.json> <summary.json>`. The summary reports template-weighted geometry and coverage; incomplete or unresolved cases require inspection before interpreting a comparison.

## License

MIT, except `insight/envs/dino.py` and `insight/losses/pldm.py`, which adapt the MotionJEPA Dino game and PLDM loss ([mkarmann/motion-jepa](https://github.com/mkarmann/motion-jepa), CC BY-NC 4.0) and are non-commercial.
