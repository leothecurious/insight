# TwoRoom · Frozen motion-head swaps

Replays six swaps between paired validation windows through the saved epoch-10 bob and
steady-difference checkpoints of seed 3072, 1 or 2. It does not train.

```bash
uv run scripts/tworoom_motion_swaps.py measure --bob /path/to/bob --steady /path/to/steady --receipt /path/to/historical-receipt.json --seed 3072 --windows 128 --output /path/to/swaps
uv run scripts/tworoom_motion_swaps.py analyze /path/to/swaps.npz /path/to/analysis
```

- The run directories hold `config.yaml`, the weights and their `config.json` files. The saved paths
  must resolve the original `tworoom.h5` and wood photograph.
- The receipt is the saved measurement JSON of that seed. Keep the new JSON with its arrays.
- `--windows 8` is a parity smoke, which `analyze` does not accept.
