# Study completion and recipe preview

A study run records its resolved training recipe, saved config and weights when training completes. Repeating a run skips training only when that evidence still matches. Local paths and W&B settings do not change the recipe. Data is identified by content so it may be relocated. Training data and any wood texture must match the recorded evidence. A changed recipe, modified weights or modified saved config stops the run for inspection; choose a new run name or move the existing run aside before training again.

An interrupted run without final weights moves to `interrupted/` on the next launch. If final weights exist without `train.ok`, inspect them first. For a run started by this version, adding `train.ok` by hand records recovery evidence from the recipe saved at launch. An older run without that evidence cannot be verified automatically: retain it for inspection and move it aside before launching again. Full-state checkpoints are removed after successful training; study runs do not support `resume=true`.

Measurements are skipped only when their settings, weights, input data, applicable banks, scoring source, dependencies and complete result match the study's evidence. The first result uses `measure_<split>.jsonl`; subsequent measurements use numbered files. Existing results, including legacy files and partial or invalid results, are preserved. Changed measurement inputs or scoring can therefore run again without retraining. Choice-only decoded feedback is remeasured because hashing its whole bank would read held sections. Move a pre-existing matching latents file aside before remeasurement; the runner only removes a latents file created by that measurement. After a hard kill, inspect and move the leftover latents file aside before retrying.

Cells can optionally name `comparator` and `intent` in their study config. Preview the resolved training differences without starting a run:

```sh
uv run scripts/study.py run sobal_dot cell=pmsl_dot_fixed15 --dry-run
```

This compares against `gmsl_dot_fixed15_beta45.6` and shows the latent prediction weight change. Multiple differences are displayed together; metadata documents the intent and does not change the run.
