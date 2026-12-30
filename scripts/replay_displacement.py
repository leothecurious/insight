"""Replay the archived paired inverse-head displacement readout from heads.zip."""

import argparse
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from insight.analysis.paired import r2
from insight.provenance import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="path to the archived heads.zip")
    args = parser.parse_args()
    if digest(args.bundle) != "0040d30420a543dd581744c691e6304f0db9978a9162cbf140a97dd8168440a4":
        raise ValueError("expected the original heads.zip attachment")
    seeds = [5, 6]
    arms = ["pair_replay", "pair_coupled", "delta_replay", "delta_coupled"]
    with ZipFile(args.bundle) as archive:
        saved = json.loads(archive.read("comparison.json"))
        records = {
            arm: {
                seed: {
                    "final": {
                        "artifacts": {
                            "predictions": BytesIO(
                                archive.read(f"full/s{seed}/{arm}/receipts/primary-held.npz")
                            )
                        }
                    }
                }
                for seed in seeds
            }
            for arm in arms
        }

    def contrasts(scores):
        replay = scores[..., 2] - scores[..., 0]
        command = scores[..., 3] - scores[..., 1]
        rows = np.concatenate(
            (scores, np.stack((replay, command, command - replay), axis=-1)), axis=-1
        )
        return np.concatenate((rows, rows.mean(axis=-2, keepdims=True)), axis=-2)

    scores, draws = r2(records, arms, seeds, draws=10000, bootstrap_seed=0)
    lower, upper = np.quantile(contrasts(draws), [0.025, 0.975], axis=0)
    result = {"point": contrasts(scores), "lower": lower, "upper": upper}
    for key, values in result.items():
        np.testing.assert_allclose(values, saved[key], atol=1e-9, rtol=0)
    print(
        json.dumps(
            {
                "rows": saved["rows"],
                "cols": saved["cols"],
                **{k: v.tolist() for k, v in result.items()},
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
