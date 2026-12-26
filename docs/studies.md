# Studies and sweeps

A file under `configs/study/` lists each comparison's models, overrides, frozen recipe and seeds. Each experiment's base config names the measure configs for its splits. `scripts/study.py` runs training followed by measurement for each split and skips finished steps. An interrupted run restarts from scratch, with its old directory moved to `<runs>/interrupted/`. W&B schedules runs and holds their training logs and measurement summaries, grouped by study.

Give each checkout its own environment (`uv sync --frozen`). Create a grid sweep over cells and seeds, then start an agent per GPU with the printed command:

```bash
uv run scripts/study.py sweep sobal_dot --cells 'msl_*' --seeds 0,1 paths.runs=...
CUDA_VISIBLE_DEVICES=0 uv run --project . wandb agent <entity>/<project>/<sweep id>
```

A study is one sweep. Rerun failed cells with `study.py run`, or start a new sweep with `--cells`. Agents share a queue; small toy runs can fit several agents on one GPU, each with its own data loader workers. Push-T runs already fill a GPU.

Run a cell by hand without W&B: `uv run scripts/study.py run sobal_dot cell=msl_dot_clean seed=0`. Hyperparameter tuning uses a native W&B sweep running `study.py run ... --trial` for one cell, scored on a validation metric such as `measure/val/rollout_probe.r`. Change the cell in the sweep file to tune another: `wandb sweep -e <entity> -p <project> configs/sweep/sobal_lr.yaml`. Trial names are `<cell>_<W&B run id>`.

## Dino paired observation prediction

The `dino_hp` study records the three matched seed pairs (1, 2, 3) trained at revision `317b601882e2bbe0eefb1a09d34528240d814642`. H predicts latents and future pixels; P removes the latent prediction term. Both use pixel weight 10 and SIGReg weight 0.09. Preview the resolved difference without training:

```bash
uv run scripts/study.py run dino_hp cell=dino_hp_p seed=1 --dry-run
uv run scripts/study.py run dino_hp cell=dino_hp_h seed=1 --dry-run
```

The recipe expects the lamp-off recorded `dino_train.h5` and `dino_val.h5` under the configured data directory. The training and validation files used by the finished fits have SHA-256 `7b60cecbde803d14721b1f423796706307e0d35471eb037b6fdbc686cb98e5e8` and `96254aec39070267efdaeb66e8233d3105d41d185da0943cc512f11b2c33d22c`, respectively. Set `paths.data` to their parent dataset root, or override `data.dataset.name` and `data.split.val.name` with the file paths. The saved fits used 3,322,880 training windows, 77,088 validation windows and 77,880 updates per fit. Use a separate run directory and tracker identity for any new execution.

The study's standard measurement uses development only. It does not reproduce the gated H/P height and safe-choice scoring protocol; those endpoints require their separate reviewed measurement procedure and release gates.

Always pass `seed=1`, `seed=2` or `seed=3` when running a cell by hand: the runner otherwise defaults to seed 0. The development measurement also needs `dino_probe.h5` and `dino_bank.npz` in the configured datasets directory, alongside the validation file. The probe is fitted on the probe file and the development bank selects the reversal families.
