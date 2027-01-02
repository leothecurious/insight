# Randomized-door clean panel

`door_scoring` reproduces the four seed-3072 clean-display fits with the frozen development
bank. Decision, passage and displacement have separate real-frame calibration gates; displacement
is reported separately at five and ten commands. Each of the three families has both orders and
both door layouts. Representation readouts use the original 800/200 windows and both embedding
layers. This is a descriptive one-seed development comparison.

Put the frozen collection `tworoom_random_door.h5` (SHA-256
`6b106e2da328e3dab128c666b4114f4e45d56f2f027c6137c5f694f7b5ee94bd`)
in `DATA/datasets/`. Use a run root containing the four verified training records, checkpoints
and configuration files. Preview, measure and analyze with:

```bash
uv run scripts/study.py reproduce door_scoring --data-root DATA --runs-root RUNS --dry-run
uv run scripts/study.py measure door_scoring --data-root DATA --runs-root RUNS --records RECORDS
uv run scripts/study.py analyze door_scoring --records RECORDS
```

`measure` requires compatible training proofs. `reproduce` trains missing fits. Historical
records do not have a verified archive manifest and cannot be substituted for those proofs.
The command-indicator comparison is separate. Outputs include raw arrays, sampled rows,
per-family scores, real-frame gates, representation probes and paired eligibility. A failed gate
limits interpretation to the corresponding endpoint or horizon; it does not remove its raw data.
