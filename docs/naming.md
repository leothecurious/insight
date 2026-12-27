# Naming

## Runs

A run is named `<model>_<data>[_<arm>]_<seed>`, in lowercase, with parts joined by `_`. The name is both the run directory under `checkpoints/` and the W&B run name; the W&B run ID is the name outside a sweep and the agent's run id inside one.

- `model`: the model or method, e.g. `lewm`, `motion`.
- `data`: the `data` config, e.g. `pusht`, `tworoom`.
- `arm`: what this run ablates against its experiment's baseline, in shorthand: a hyperparameter's short name followed by its value (`lr3e-4`, `bs64`, `wd0.05`), or a component change (`nobn`). A baseline run has no arm.
- `<seed>`: the seed.

A tuning trial of a W&B sweep is named `<cell>_<W&B run id>`, a study cell's ablation run `<cell>_<seed>`.

Record hyperparameters in the run's `config.yaml`. Include a hyperparameter in the arm only when the experiment varies it. For a training-length sweep, use `ep<epochs>` for `trainer.max_epochs`.

Portable model and loss-module checkpoints use the run's `series` as a globally descriptive filename stem, without the seed. Epoch checkpoints use `<series>_epoch_<N>.pt`; optimizer-step checkpoints use `<series>_step_<N>.pt`. For example, `lewm_tworoom_epoch_10.pt` belongs in `lewm_tworoom_0/` and remains identifiable when copied elsewhere. A length-sweep run such as `lewm_pusht_ep10_0` saves its final checkpoint as `lewm_pusht_ep10.pt`; earlier saved epochs retain their epoch suffix, such as `lewm_pusht_ep10_epoch_5.pt`. Model and loss-module files share the filename because they are already stored in separate directories. Use an explicit run arm for any model, data or ablation difference that should distinguish artifacts. Other deterministic settings remain recorded in `config.yaml` rather than being duplicated into filenames. The `weights=` argument still accepts existing checkpoint paths, including legacy `weights_epoch_<N>.pt` files.

| Run | Meaning |
| --- | --- |
| `lewm_pusht_1` | LeWM on Push-T, seed 1 |
| `lewm_tworoom_nobn_1` | LeWM on TwoRoom without the projector's BatchNorm |
| `lewm_pusht_lr3e-4_0` | Learning-rate sweep arm at 3e-4 |
| `lewm_pusht_ep10_0` | Training-length sweep arm at 10 epochs; final file `lewm_pusht_ep10.pt` |
| `gmsl_dot_fixed15_beta45.6_1` | Study cell `gmsl_dot_fixed15_beta45.6` (latent and observation prediction on the moving dot, noise fixed per sequence at α 1.5, β 45.6), seed 1 |

W&B never reuses a deleted run id, so a run that is retrained after its W&B run was deleted takes a new name.

## W&B

| Level | Holds | Example |
| --- | --- | --- |
| project `insight` | every run, so any two can be compared | |
| group | one Flywheel Experiment, named by its slug, or a study or tuning sweep, named by its file (`+wandb.config.group=<name>`) | `insight-pusht-lewm-training`, `sobal_dot` |
| `config.series` | one arm of that Experiment: the run name without `_<seed>`, set by `train.yaml` | `lewm_pusht` |
| run | one seed | `lewm_pusht_1` |

To plot one curve per arm, filter to the experiment's group and group the line plot by `config.series`. Select **Mean** for aggregation. For a seed spread band, use **Full fidelity** point aggregation and select **Std Dev** for the range. See the [W&B line plot settings](https://github.com/wandb/docs/blob/main/models/app/features/panels/line-plot/sampling.mdx#configure-shading).

A Flywheel Result links its Experiment's group page. Tags label runs across experiments (`reproduction`), and a W&B Report collects several experiments on one page. `job_type` keeps W&B's meaning, the run's role (`train`).

Study runs write their measure results to the run summary as `measure/<split>/<metric path>`, e.g. `measure/val/rollout_probe.r` (`rollout_probe.average.r` in 3-dots experiments), so a sweep can score a validation metric.

Runs kept on W&B back a result; debug and smoke runs are deleted.
