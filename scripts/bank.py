"""Build the Dino reversal bank: ``uv run scripts/bank.py name=dino_bank seed=5150``.

The bank is written to ``<paths.data>/datasets/<name>.npz``; ``measure.py`` scores a model on it
(``reversals.bank``). See ``insight.data.reversals``.
"""

from pathlib import Path

import hydra
import stable_worldmodel as swm

from insight.data import reversals


@hydra.main(version_base=None, config_path="../configs", config_name="bank")
def run(cfg):
    bank = reversals.build(
        cfg.seed,
        cfg.horizon,
        cfg.target,
        cfg.cap,
        cfg.chunk,
        tuple(cfg.count_horizons),
        tuple(cfg.low),
        tuple(cfg.high),
    )
    path = Path(swm.data.utils.get_cache_dir(cfg.paths.data, "datasets"), f"{cfg.name}.npz")
    reversals.save(bank, path)
    meta = reversals.meta(bank)
    print(f"sha256 {reversals.digest(bank)}")
    print(f"screened {meta['counts']['screened']}, valid {meta['counts']['valid']}")
    print(f"items {meta['items']}, shortfall {meta['shortfall']}")
    for kind, per_horizon in meta["counts"]["eligible"].items():
        print(f"eligible {kind}: {per_horizon}")
    print(f"wrote {path}")


if __name__ == "__main__":
    run()
