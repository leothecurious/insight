<h1 align="center">insight</h1>

<p align="center"><i>A workbench for asking what world models learn, and why.</i></p>

A world model predicts what happens next, given what it sees and the action taken. `insight` trains such models with different objectives, such as predicting images, predicting learned features (latents) or both, and compares them on the same data with the same measurements.

<p align="center"><img src="docs/assets/pipeline.svg" width="100%" alt="One recorded trajectory is drawn as clean or noisy frames, used to train a model with a chosen objective, and measured with the same tests."></p>

A dataset stores the environment's states and actions, not images. Frames are drawn on the GPU while training, so the same motion can be shown clean, with noise or with a distractor.

## Try it

You need [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU.

```bash
git clone --branch dev https://github.com/leothecurious/insight
cd insight
uv sync
```

Record a dot moving through a square, train a small model to predict its motion, then measure it:

```bash
uv run scripts/collect.py name=quickstart_train sequences=20000 seed=10
uv run scripts/collect.py name=quickstart_val sequences=10000 seed=11 first_episode=20000
uv run scripts/train.py run=lewm_dot_quickstart_0 seed=0 +experiment=quickstart/train
uv run scripts/measure.py run=lewm_dot_quickstart_0 weights=lewm_dot_quickstart_epoch_1.pt +experiment=quickstart/measure
```

The model sees the first frame and the actions, and predicts the next 16 steps. `mean_rmse` is the error in the dot's position read from those predictions, as a fraction of the image width. Compare it with:

- `copy_first_control`: the error of assuming the dot never moves.
- `center_control`: the error of always answering the centre.
- An untrained model: run the last command again with `weights=random`.

This run is a quick check that everything works. At this length the model may still do worse than assuming the dot never moves; the full recipes are in `configs/experiment/`.

Files go under `~/.stable_worldmodel`. To use another disk, copy `configs/local/local.yaml.template` to `configs/local/local.yaml` and set the paths there.

## Run your own experiment

Change one thing and keep the rest. This trains the same model on the same recording, with one fixed noise pattern blended into every frame of an episode:

```bash
uv run scripts/train.py run=lewm_dot_quickstart_noise_0 seed=0 +experiment=quickstart/train +nuisance=noise_episode
```

Measure it as before, using the new run's name in `run=` and `weights=`. Every part of an experiment is chosen the same way, from a folder in `configs/`:

- `data/`: the environment and dataset
- `nuisance/`: what is drawn over the frames
- `model/`: the architecture
- `loss/`: the training objective
- `experiment/`: complete recipes that combine them

To compare several recipes over several seeds, write a [study](docs/studies.md).

## What's included

- **Environments:** MovingDot and 3-dots, the Dino jumping game, Push-T and TwoRoom.
- **Objectives:** latent prediction ([LeWM](https://github.com/lucas-maes/le-wm)), pixel prediction, both together, inverse dynamics, [MotionJEPA](https://github.com/vivoTechResearch/motionjepa) and [PLDM](https://arxiv.org/abs/2502.14819).
- **Overlays:** noise, coloured tags and a wood background, fixed per episode; noise and tags can also change every frame.
- **Measurements:** state read from encoded frames or from rollouts, sensitivity to distractors, responses to paired actions in Dino, and planning.

## Find your way around

- `scripts/`: the commands: `collect.py`, `train.py`, `measure.py`, `eval.py` for planning, and `study.py`
- `configs/`: what to run
- `insight/`: environments, rendering, models, losses and metrics
- `tests/`: checks for errors that would otherwise go unnoticed

Guides: [data, training and measurement](docs/experiments.md) · [studies and sweeps](docs/studies.md) · [adding your own parts](docs/extending.md) · [run names](docs/naming.md)

`insight` builds on [stable-envs](https://github.com/galilai-group/stable-envs) for simulation and rendering, [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) for datasets, LeWM and planning, and [stable-pretraining](https://github.com/galilai-group/stable-pretraining) for training.

## License

The code is [MIT](LICENSE), except three files that adapt [MotionJEPA](https://github.com/mkarmann/motion-jepa) and are licensed CC BY-NC 4.0, for non-commercial use only: `insight/envs/dino.py`, `insight/losses/pldm.py` and `insight/metrics/reference_probe.py`. [Third-party notices](THIRD_PARTY_NOTICES.md) lists every adapted file with its source and licence.
