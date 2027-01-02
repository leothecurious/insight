# Randomized TwoRoom indicator readouts

`tworoom_indicator_scoring` and `tworoom_indicator_repeat` compare four cells separately at seeds 3072 and 1 on the registered 800/200 episode windows. Place the recorded dataset at `datasets/tworoom_random_door.h5` under `DATA_ROOT`; its SHA-256 is checked before measurement. The blank display retains the indicator scene geometry. Both layers use the same frames, with one probe per physical target and a ten-output probe for the five preceding 2D commands, including blocked commands. The shuffled control permutes fitting labels. Linear inverse gains and replay-minus-coupled interactions use blank frames, separately for each target and layer. Nonlinear readouts are sensitivity checks; two seeds remain descriptive and correlated replay commands limit interpretation.

```bash
uv run scripts/study.py reproduce tworoom_indicator_scoring --dry-run
uv run scripts/study.py measure tworoom_indicator_repeat --dry-run
uv run scripts/study.py measure tworoom_indicator_scoring --data-root "$DATA_ROOT" --runs-root "$RUNS_ROOT" --records "$RECORDS"
uv run scripts/study.py analyze tworoom_indicator_scoring --records "$RECORDS"
```

Use `tworoom_indicator_repeat` in the measurement and analysis commands for seed 1. Each result is analyzed within its seed; do not pool them.

Measurement requires verified training proofs and checkpoints for all four fits. `reproduce` trains missing fits. Historical fits and outputs without compatible proofs cannot be reused by these commands. The comparison does not test forecasting or establish a causal mechanism.

For seed 3072 on the registered data, the coupled and replay command-block multisets match exactly when weighted by all training clip exposures, separately on the training and validation episode splits. In the sampled readout windows they differ: 10,934 of 12,767 training-frame blocks and 2,200 of 3,149 held-frame blocks are unmatched between displays. These windows are a sample of the training exposure and do not preserve its exact block distribution.
