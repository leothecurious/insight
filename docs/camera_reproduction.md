# TwoRoom camera planning

`tworoom_camera_planning` repeats the wood-background camera comparison using the native planner. Three Motion arms (still, bob, bob with the difference input held still) use seeds 3072, 1 and 2. The Action still and bob arms use seed 3072. All use epoch 10, 250 matched starts, seed 42 and their own camera; offset 25 uses budget 50 and offset 50 uses budget 100. The latter is descriptive. CEM uses the repository's pinned defaults. The original 3072 recipe and its deviations are described in [experiments](experiments.md#tworoom).

Supply the original TwoRoom `datasets/tworoom.h5` (SHA-256 `94ad698c6c550c6ad4426da5bb8da66798c223b24cab83a3b3a8bd908b7ae726`). Obtain the user-provided `assets/wood_texture.png` from the [MotionJEPA release](https://github.com/vivoTechResearch/motionjepa) and verify SHA-256 `c09d7e1c36eb13877c4cc626410b2efc3401dfba3303e245812b7110e217c473`; set its path as `paths.wood_texture` in `configs/local/local.yaml`. The texture is not distributed here.

```bash
PYTHONPATH=. uv run scripts/study.py reproduce tworoom_camera_planning --dry-run
PYTHONPATH=. uv run scripts/study.py measure tworoom_camera_planning --data-root DATA --runs-root RUNS --records RECORDS
PYTHONPATH=. uv run scripts/study.py analyze tworoom_camera_planning --records RECORDS
PYTHONPATH=. uv run scripts/study.py reproduce tworoom_camera_planning --data-root DATA --runs-root RUNS --records RECORDS
```

The steady-view arm disables the pair-cosine training log, which cannot draw that view. The underlying training frames and planning camera still bob. These fresh fits retain the original recipe’s 1% warmup, training-episode statistics, episode split and inclusive start draw; those differ from the released baseline.

`measure` requires verified fits; `reproduce` trains missing fits. Both verify the dataset, training proof and texture provenance. `analyze` requires verified result records; historical outputs are not converted into fresh records. The analysis requires identical starts across all arms and reports harm, recovery and Action specificity separately. Still success below 85% makes the corresponding harm or specificity comparison inconclusive. Harm requires a drop of at least 20 points; recovery requires a steady-view score within 10 points of still for each seed showing harm. Specificity requires an Action drop below 10 points. Results from fresh fits are a reproduction attempt, not the archived outcomes.
