# TwoRoom · Frozen motion-head swaps

For the historical epoch-10 bob and steady-difference checkpoints, use the saved training
configuration and dataset paths, with the original `tworoom.h5` (SHA-256
`94ad698c6c550c6ad4426da5bb8da66798c223b24cab83a3b3a8bd908b7ae726`). The runs predate
study-runner training proofs; this command takes their directories explicitly and does not train.
Supply seed 3072, 1 or 2 and use a fresh output path:

```bash
uv run scripts/tworoom_motion_swaps.py --bob /path/to/bob --steady /path/to/steady --receipt /path/to/historical-receipt.json --seed 3072 --windows 128 --output /path/to/swaps
uv run scripts/analyze_tworoom_motion_swaps.py /path/to/swaps.npz /path/to/analysis
```

The measurement uses one sampled validation window per episode, adjacent bidirectional pairs,
and frozen native targets. The six views include rematched-target error; intervals resample whole
pairs. The saved JSON records configuration and checkpoint hashes; retain it with the arrays and
analysis. The eight-window option is for a parity smoke and is not accepted by the paired analysis.

The run directories must retain their recorded `motionjepa_tworoom_wood_<arm>10[x]_<seed>`
names, `config.yaml`, epoch-10 weights and each model's `config.json` sidecar. Supply the saved
measurement receipt for that seed. Seeds 1 and 2 also require their original `weights.sha256`,
`final_checkpoint.txt` and planning completion markers. The saved configuration must resolve the
released wood photograph; its configured checksum is verified when the texture loads.
