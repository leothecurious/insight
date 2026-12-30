<h1 align="center">insight</h1>

<p align="center"><i>A workbench for asking what world models learn, and why.</i></p>

A world model learns to predict what happens next. What does it keep about the world along the way? Does it follow the object that matters, or the background that is easiest to predict? Does it know which action was taken, or what that action did?

`insight` is a small codebase for answering questions like these by experiment. Change what a model sees or what it is trained to do, keep everything else the same, then test what it learned.

<p align="center"><img src="docs/assets/pipeline.svg" width="100%" alt="Observations combine five environments with structured or random nuisance variables. The objective combines a prediction target, an auxiliary task and a regularizer. Evaluation covers representation, forecast and decision, read against controls. One factor changes at a time."></p>

- **Observations are a variable.** Datasets hold states and actions, not images. Frames are drawn on the GPU during training, so two models can see the same motion with different distractions.
- **Objectives are a variable.** They share the same data, training loop and tests, so two runs can differ in exactly one thing.
- **Evaluation goes past the loss.** A low loss doesn't say what a model learned. `insight` tests what it encodes, what it forecasts and what it would choose, with controls that catch easy ways to score well.

## Set up

On Linux, install [uv](https://docs.astral.sh/uv/) and run

```bash
git clone --branch dev https://github.com/leothecurious/insight
cd insight
uv sync --frozen
```

## Reproduce a finding

To check a reported number on CPU, check out the revision listed with the result and use its attached records. For example, extract `dino_idm_gain.zip` under `results/` so that `results/dino_idm_gain/manifest.json` exists, then run

```bash
uv run scripts/study.py analyze dino_idm_gain --archive results/dino_idm_gain
```

This verifies the records and writes analysis.json, descriptive CSV tables and provenance.json to `results/dino_idm_gain/archive/`. The records are separate from the code. Records must be provided separately. W&B is optional for offline replay; live research runs use the project tracker.

With the [required datasets and paths](docs/study_checks.md#named-result-replay) configured, choose one GPU command for the same comparison.

- `uv run scripts/study.py measure dino_idm_gain` scores existing verified checkpoints.
- `uv run scripts/study.py reproduce dino_idm_gain` trains any missing fits first (up to 12 fits, about 16 GPU-hours total for training).

See [available results](docs/studies.md#reproduce-a-result) for other comparisons.

## Try it

On an NVIDIA GPU, record a dot moving through a square, train a small model to predict its motion, then measure it. This takes about four minutes and 3 GB of GPU memory on an RTX 5080.

```bash
uv run scripts/collect.py name=quickstart_train sequences=50000 seed=10
uv run scripts/collect.py name=quickstart_val sequences=10000 seed=11 first_episode=50000
uv run scripts/train.py run=lewm_dot_quickstart_0 seed=0 +experiment=quickstart/train
uv run scripts/measure.py run=lewm_dot_quickstart_0 weights=lewm_dot_quickstart_epoch_1.pt \
  +experiment=quickstart/measure
```

The model sees one frame and the actions, and predicts the next 16 steps. The last command reads the dot's position from those predictions and prints the error as a fraction of the image width, next to two simple guesses. Our run gave:

| | Error | In the output |
| --- | --- | --- |
| This model | 0.038 | `rollout_probe.mean_rmse` |
| The same model, untrained | 0.324 | the same, with `weights=random` |
| Guess that the dot never moves | 0.200 | `rollout_probe.copy_first_control.mean_rmse` |
| Guess the centre | 0.347 | `rollout_probe.center_control.mean_rmse` |

Training cuts the error from 0.324 to 0.038, about a fifth of what you get by guessing that the dot never moves. This run uses 50,000 short sequences. The full recipe, `sobal_dot/lewm_clean`, uses a million, and [the data guide](docs/experiments.md) shows how to record them.

## Change one thing

Every part of an experiment is a choice from a folder in `configs/`, made on the command line. Train on the same recording, but predict the next image as well as its features (its latent):

```bash
uv run scripts/train.py run=lewmpix_dot_quickstart_0 seed=0 +experiment=quickstart/train \
  loss=lewm_future_pixels loss.forward.beta=10
```

Or keep the objective and cover every frame of an episode with the same noise pattern:

```bash
uv run scripts/train.py run=lewm_dot_quickstart_noise_0 seed=0 +experiment=quickstart/train \
  +nuisance=noise_episode
```

Measure either one as before, with its name in `run=` and `weights=`. The choices so far:

**Observations**

| Environment | `data=` | Where the data comes from |
| --- | --- | --- |
| MovingDot, 3-dots | `dot`, `threedots` | recorded with `scripts/collect.py` |
| Dino, a jumping game | `dino` | recorded with `scripts/collect.py` |
| Push-T, TwoRoom | `pusht`, `tworoom` | [LeWM's released datasets](https://huggingface.co/collections/quentinll/lewm) |

Nuisance variables are set the same way. `+nuisance=` adds noise, a coloured tag or a background texture, fixed for an episode or, for noise and tags, redrawn every frame. Dino has its own in `data.frames.kwargs`, such as a lamp that lights when the jump button is pressed, even if the press does nothing.

For the 112-pixel ordinary Dino MotionJEPA tag comparison, use `+experiment=dino/base loss=motionjepa` with `loss.modules.diff_projector.output_dim=192 loss.modules.diff_predictor.diff_dim=192`. Add `+nuisance=tag_static` for an episode-fixed tag or `+nuisance=tag_dynamic` for the tag that alternates slots each step. For the difference-only ablation add `loss.forward.mask_tag_diff=true` to the dynamic arm. Omit the nuisance override for the absent arm.

**Objectives**

| Trained on | `loss=` |
| --- | --- |
| Latent prediction ([LeWM](https://github.com/lucas-maes/le-wm)) | `lewm`, `lewm_sequence` |
| Observation prediction, alone or with latents | `lewm_future_pixels`, `lewm_grounded` |
| Latent prediction and inverse dynamics | `inverse_dynamics` |
| Latent prediction and visual differences ([MotionJEPA](https://github.com/vivoTechResearch/motionjepa)) | `motionjepa` |
| Latent prediction with variance–covariance terms ([PLDM](https://arxiv.org/abs/2502.14819)) | `pldm` |

`lewm_sequence` and `lewm_grounded` train over several steps instead of one.

**Evaluation**

| Question | How it is tested | Where |
| --- | --- | --- |
| Representation: is physical state decodable? | linear and MLP probes on held-out data | all environments |
| Forecast: is the predicted state right? | the same readout on open-loop predictions | MovingDot, 3-dots, Dino |
| Forecast: are action effects predicted? | the same history with and without an action, against the simulator | Dino |
| Decision: does it pick the right action? | planning towards a goal | Push-T, TwoRoom |
| Decision: does its choice follow the situation? | matched cases where the safer action reverses | Dino |

Complete recipes are in `configs/experiment/`. To compare several over several seeds, write a [study](docs/studies.md).

## Write your own objective

An objective is one function and one config. This one replaces LeWM's squared error with a smooth L1 error:

```python
# insight/losses/smooth.py
import torch.nn.functional as F

from insight.losses.common import log_step, observed_predictions, sigreg_embeddings


def smooth(self, batch, stage, *, history_size, num_preds, sigreg_weight, sigreg_flat):
    output, emb, pred = observed_predictions(self.model, batch, history_size, num_preds)
    output["pred_loss"] = F.smooth_l1_loss(pred, emb[:, num_preds:])
    output["sigreg_loss"] = self.sigreg(sigreg_embeddings(emb, sigreg_flat))
    output["loss"] = output["pred_loss"] + sigreg_weight * output["sigreg_loss"]
    return log_step(self, stage, output, emb)
```

Copy `configs/loss/lewm.yaml` to `configs/loss/smooth.yaml`, set `_target_: insight.losses.smooth.smooth`, and train with `loss=smooth`. [Extending the pipeline](docs/extending.md) covers environments, models and measurements.

## Find your way around

| | |
| --- | --- |
| `scripts/` | `collect.py`, `train.py`, `measure.py`, `eval.py` for planning, and `study.py` for comparisons |
| `configs/` | everything you can choose |
| `insight/` | environments, rendering, models, objectives and measurements |
| `docs/` | [data, training and measurement](docs/experiments.md) · [studies](docs/studies.md) · [extending](docs/extending.md) · [run names](docs/naming.md) |

Data and checkpoints go under `~/.stable_worldmodel`. To use another disk, copy `configs/local/local.yaml.template` to `configs/local/local.yaml` and set the paths. Weights & Biases is off by default. Turn it on with `wandb.enabled=true wandb.config.entity=<yours>`.

This is research code, and its interfaces can change.

## Built on

[stable-envs](https://github.com/galilai-group/stable-envs) simulates and draws the environments. [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) provides datasets, the LeWM model and planning. [stable-pretraining](https://github.com/galilai-group/stable-pretraining) runs the training. The moving-dot experiments follow [Sobal et al. (2022)](https://arxiv.org/abs/2211.10831), and Dino comes from [mkarmann/motion-jepa](https://github.com/mkarmann/motion-jepa).

## License

The code is [MIT](LICENSE), except three files that adapt [MotionJEPA](https://github.com/mkarmann/motion-jepa) and are licensed CC BY-NC 4.0, for non-commercial use only: `insight/envs/dino.py`, `insight/losses/pldm.py` and `insight/metrics/reference_probe.py`. [Third-party notices](THIRD_PARTY_NOTICES.md) lists every adapted file with its source and licence.
