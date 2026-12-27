# Third-party notices

Code written for this repository is MIT-licensed (`LICENSE`). The files below adapt code from other
projects, with modifications, and keep the licence of their source. Full texts are in `licenses/`.

## Non-commercial: MotionJEPA (mkarmann)

From [mkarmann/motion-jepa](https://github.com/mkarmann/motion-jepa), copyright 2026 the MotionJEPA
authors, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
(`licenses/mkarmann-motion-jepa-CC-BY-NC-4.0.txt`). These files can't be used commercially.

- `insight/envs/dino.py` adapts `src/data/dino.py` (commit `1ef29a7`): batched as a stable-envs
  environment, with added options such as the ceiling, lamp and second cactus.
- `insight/losses/pldm.py` adapts `src/models/pldm/jepa.py` (commit `6ac707d`) to
  stable-worldmodel's loss.
- `insight/metrics/reference_probe.py` adapts `src/models/probes/state_residual_mlp_probe.py` and
  the training settings of `train_probes.py` (commit `6ac707d`) to latents encoded in advance.

## MIT

- [vivoTechResearch/motionjepa](https://github.com/vivoTechResearch/motionjepa) (commit `d732c4f`,
  `licenses/vivoTechResearch-motionjepa-MIT.txt`): `insight/losses/motionjepa.py`, and `WoodBackground`
  in `insight/data/nuisance.py`. The wood photograph is not included.
- [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) (`licenses/le-wm-MIT.txt`), through two
  projects that carry its licence:
  - [jackboyla/action-contrastive-jepa](https://github.com/jackboyla/action-contrastive-jepa)
    (commit `2c3716c`): `insight/losses/inverse_dynamics.py`.
  - The `leworldmodel/` folder of
    [The-Obsessed-Encoder](https://github.com/Enigma-Incorporated/The-Obsessed-Encoder)
    (commit `3781942`): `CornerSquare` in `insight/data/nuisance.py`, `insight/metrics/stimuli.py`
    and `insight/metrics/pairs.py`.
- [vladisai/JEPA_SSL_NeurIPS_2022](https://github.com/vladisai/JEPA_SSL_NeurIPS_2022) (commit
  `03eb1730`, `licenses/JEPA_SSL_NeurIPS_2022-MIT.txt`): `insight/envs/moving_dot.py`,
  `insight/envs/three_dots.py`, `insight/models/rssm.py`, `insight/models/sobal.py` and
  `insight/losses/reconstruction_rssm.py`.
- [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) (commit `21446f1`,
  `licenses/stable-worldmodel-MIT.txt`): `scripts/eval.py`.
- [stable-envs](https://github.com/galilai-group/stable-envs) (commit `e271513`,
  `licenses/stable-envs-MIT.txt`): `insight/planning/task.py`, `scripts/eval.py`, and the integer
  hash in `insight/data/nuisance.py`.
