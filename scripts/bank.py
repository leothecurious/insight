"""Build the Dino bank: ``uv run scripts/bank.py name=dino_bank seed=6021``.

The bank is written to ``<paths.data>/datasets/<name>.npz``; ``measure.py`` scores a model on it
(``reversals.bank``). See ``insight.data.reversals``.
"""

import json
from pathlib import Path

import hydra
import numpy as np
import stable_worldmodel as swm

from insight.data import reversals


@hydra.main(version_base=None, config_path="../configs", config_name="bank")
def run(cfg):
    bank = reversals.build(
        cfg.seed, cfg.horizon, cfg.per_template, cfg.per_press, cfg.timings, cfg.stress
    )
    path = Path(swm.data.utils.get_cache_dir(cfg.paths.data, "datasets"), f"{cfg.name}.npz")
    np.savez(path, **bank)
    print(json.dumps(reversals.meta(bank), indent=1))
    print(f"sha256 {reversals.digest(bank)}")
    print(f"wrote {path}")


if __name__ == "__main__":
    run()
