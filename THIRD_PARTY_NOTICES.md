# Third-party notices

Code written for this repository is MIT-licensed (`LICENSE`). The files below adapt code from other
projects, with modifications, and keep the licence of their source.

## Non-commercial: MotionJEPA

Copyright (c) 2026 MotionJEPA authors, [mkarmann/motion-jepa](https://github.com/mkarmann/motion-jepa),
licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/legalcode), which includes a
disclaimer of warranties. These files can't be used commercially.

| File | Adapted from |
| --- | --- |
| `insight/envs/dino.py` | `src/data/dino.py` at `1ef29a7` |
| `insight/losses/pldm.py` | `src/models/pldm/jepa.py` at `6ac707d` |
| `insight/metrics/reference_probe.py` | `src/models/probes/state_residual_mlp_probe.py` and `train_probes.py` at `6ac707d` |

## MIT

| Source | Copyright | Files |
| --- | --- | --- |
| [vivoTechResearch/motionjepa](https://github.com/vivoTechResearch/motionjepa) at `d732c4f` | (c) 2026 Motion-JEPA authors; (c) 2026 Lucas Maes (original LeWorldModel implementation) | `insight/losses/motionjepa.py`, `WoodBackground` in `insight/data/nuisance.py` |
| [action-contrastive-jepa](https://github.com/jackboyla/action-contrastive-jepa) at `2c3716c`, based on [le-wm](https://github.com/lucas-maes/le-wm) | (c) 2026 Lucas Maes | `insight/losses/inverse_dynamics.py` |
| [The-Obsessed-Encoder](https://github.com/Enigma-Incorporated/The-Obsessed-Encoder) `leworldmodel/` at `3781942`, based on [le-wm](https://github.com/lucas-maes/le-wm) | (c) 2026 Lucas Maes | `CornerSquare` in `insight/data/nuisance.py`, `insight/metrics/stimuli.py`, `insight/metrics/pairs.py` |
| [JEPA_SSL_NeurIPS_2022](https://github.com/vladisai/JEPA_SSL_NeurIPS_2022) at `03eb1730` | (c) 2022 Vlad Sobal | `insight/envs/moving_dot.py`, `insight/envs/three_dots.py`, `insight/models/rssm.py`, `insight/models/sobal.py`, `insight/losses/reconstruction_rssm.py` |
| [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) at `21446f1` | (c) 2026 GalilAI-group | `scripts/eval.py` |
| [stable-envs](https://github.com/galilai-group/stable-envs) at `e271513` | (c) 2026 GalilAI-group | `insight/planning/task.py`, `scripts/eval.py`, the integer hash in `insight/data/nuisance.py` |

Each is used under these terms:

> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.
