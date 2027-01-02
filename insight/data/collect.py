"""Record rollouts of a toy environment (the moving dot, 3-dots, Dino) as swm state rows.

stable-envs steps the batch of environments and the episodes are stored in stable-worldmodel's HDF5
format (one dataset per column, plus ``ep_len`` and ``ep_offset``), which ``swm.data.load_dataset``
reads back. The frame spec of the dataset maps State fields to columns, so the columns written here are
the ones ``Frames`` reads. No pixels are stored.

The file is written with h5py, as stable-envs ``examples/lewm/make_dataset.py`` does, and not with
``HDF5Writer``: the writer chunks every column by single rows, and loading such a 90,000-sequence state
file takes 10.4 GB of RAM at peak, against 0.9 GB for contiguous columns.
"""

import json

import h5py
import numpy as np
import stable_envs as snv
import torch
from omegaconf import OmegaConf

KWARGS_ATTR = "env_kwargs"


def collect(path, frames, policy, sequences, steps, seed, first_episode, chunk, device="cpu"):
    """Write ``sequences`` episodes of up to ``steps + 1`` rows to ``path``.

    Row ``t`` of an episode holds the State before action ``t``; the last row's action leaves no next
    row and is NaN. Episodes are numbered from ``first_episode`` in the ``frames.ids`` columns. Noise overlays
    are keyed by episode and step, so files that share a run seed need disjoint episode ids.
    """
    assert sequences % chunk == 0, "sequences must be a multiple of chunk"
    assert first_episode + sequences < 2**31, "episode ids are stored as int32"
    spec = frames.spec
    env = snv.make(spec["env"], num_envs=chunk, device=device, **(spec.get("kwargs") or {}))
    # The env draws its start states from default_rng(seed); the policy needs a stream of its own.
    rng = np.random.default_rng([seed, 1])
    variation_rng = np.random.default_rng([seed, 2])
    variation_spec = spec.get("collect_variation") or {}
    length = steps + 1
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "x") as f:
        if spec.get("kwargs"):
            # The settings that shaped the rows; ``insight.data.build`` refuses to draw them with others.
            f.attrs[KWARGS_ATTR] = json.dumps(
                OmegaConf.to_container(OmegaConf.create(spec["kwargs"])), sort_keys=True
            )
        f["ep_len"] = np.zeros(sequences, np.int32)
        f["ep_offset"] = np.zeros(sequences, np.int64)
        offset = 0
        for first in range(0, sequences, chunk):
            variation = {}
            for leaf, setting in variation_spec.items():
                values = variation_rng.uniform(setting["low"], setting["high"], size=(chunk, 1))
                variation[leaf] = np.repeat(values, setting["width"], axis=1).astype(np.float32)
            if variation:
                env.set_variation(variation)
            state = env.reset(seed=seed) if first == 0 else env.reset()
            actions = policy(chunk, steps, float(env.action_high), rng).to(env.device)
            states = state.unsqueeze(1)
            valid = torch.ones((chunk, 1), dtype=torch.bool, device=env.device)
            if steps:
                out = env.step(actions, frames=None, state=False)
                states = torch.cat([states, out["states"]], 1)
                state_valid = (
                    out["state_valid"] if variation_spec else torch.ones_like(out["state_valid"])
                )
                valid = torch.cat([valid, state_valid], 1)
            valid = valid.cpu().numpy()
            lengths = valid.sum(axis=1).astype(np.int32)
            f["ep_len"][first : first + chunk] = lengths
            f["ep_offset"][first : first + chunk] = offset + np.r_[0, np.cumsum(lengths[:-1])]
            columns = {
                name: x.reshape(chunk, length, -1).cpu().numpy()
                for name, x in frames.columns(states.reshape(-1)).items()
            }
            for leaf, values in variation.items():
                name = spec["variation_columns"][leaf]
                columns[name] = np.repeat(values[:, None, :], length, axis=1)
            columns["action"] = np.concatenate(
                [actions.cpu().numpy(), np.full((chunk, 1, actions.shape[-1]), np.nan, np.float32)],
                1,
            )
            columns["action"][np.arange(chunk), lengths - 1] = np.nan
            episode = first_episode + first + np.arange(chunk, dtype=np.int32)
            columns[frames.ids["episode"]] = np.repeat(episode[:, None], length, 1)
            columns[frames.ids["step"]] = np.tile(np.arange(length, dtype=np.int32), (chunk, 1))
            for name, x in columns.items():
                if name not in f:
                    options = {"maxshape": (None, *x.shape[2:])} if variation_spec else {}
                    f.create_dataset(
                        name, shape=(sequences * length, *x.shape[2:]), dtype=x.dtype, **options
                    )
                f[name][offset : offset + lengths.sum()] = x[valid]
            offset += int(lengths.sum())
        if variation_spec:
            for name in columns:
                f[name].resize(offset, axis=0)
    env.close()
