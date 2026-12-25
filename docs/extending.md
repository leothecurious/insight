# Extending the pipeline

- Add an environment under `insight/envs/` and a data config with state leaves in `configs/data/`; record state and actions, and render frames through the shared frame spec.
- Add model or loss variants under `insight/` and select them through `configs/model/` or `configs/loss/`. Paper ports name their source in the module docstring.
- Compose settings through `configs/experiment/`, preserving existing presets. Name each arm's comparison and change one thing from it; see [naming](naming.md).
- Use the same `scripts/train.py`, `scripts/eval.py` and `scripts/measure.py` entry points for every variant. Add metrics under `insight/metrics/` and select them in measurement configuration.
- Keep regression tests for silent failures that later changes could reintroduce; use one-off checks for reference parity and smoke runs.

`configs/` also holds studies and W&B tuning sweeps; `tests/` holds regression tests. See [data and experiments](experiments.md) and [studies](studies.md) for commands.
