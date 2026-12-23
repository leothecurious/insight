# Studies and sweeps

A file under `configs/study/` lists each comparison's models, overrides, frozen recipe and seeds. Each experiment's base config names the measure configs for its splits. `scripts/study.py` runs training followed by measurement for each split and skips finished steps. An interrupted run restarts from scratch, with its old directory moved to `<runs>/interrupted/`. W&B schedules runs and holds their training logs and measurement summaries, grouped by study.

Give each checkout its own environment (`uv sync --frozen`). Create a grid sweep over cells and seeds, then start an agent per GPU with the printed command:

```bash
uv run scripts/study.py sweep sobal_dot --cells 'msl_*' --seeds 0,1 paths.runs=...
CUDA_VISIBLE_DEVICES=0 uv run --project . wandb agent <entity>/<project>/<sweep id>
```

A study is one sweep. Rerun failed cells with `study.py run`, or start a new sweep with `--cells`. Agents share a queue; small toy runs can fit several agents on one GPU, each with its own data loader workers. Push-T runs already fill a GPU.

Run a cell by hand without W&B: `uv run scripts/study.py run sobal_dot cell=msl_dot_clean seed=0`. Hyperparameter tuning uses a native W&B sweep running `study.py run ... --trial` for one cell, scored on a validation metric such as `measure/val/rollout_probe.r`. Change the cell in the sweep file to tune another: `wandb sweep -e <entity> -p <project> configs/sweep/sobal_lr.yaml`. Trial names are `<cell>_<W&B run id>`.
