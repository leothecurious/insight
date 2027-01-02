"""Build the train and validation datasets of a ``data`` config.

Datasets hold state rows. The model's frames are drawn on the training device by the dataset's
``gpu_transform``, which stable-pretraining finds through ``Subset`` and applies to every batch.
"""

import inspect
import json

import h5py
import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from omegaconf import OmegaConf
from stable_envs.registry import REGISTRY
from stable_pretraining.data import dataset_stats, gpu_transforms, transforms
from stable_worldmodel.data.formats.hdf5 import HDF5Dataset

from insight.data.collect import KWARGS_ATTR
from insight.data.command_indicator import CommandIndicator
from insight.data.dino import PairedLamp, leave_out_capped_starts
from insight.data.frames import Frames


def split_episodes(dataset, val_fraction, seed):
    """Split clips by episode. Returns two ``Subset``s and the mask of training episodes."""
    episodes = np.array([ep for ep, _ in dataset.clip_indices])
    eligible = np.unique(episodes)
    order = torch.randperm(len(eligible), generator=torch.Generator().manual_seed(seed)).numpy()
    n_train = int((1 - val_fraction) * len(eligible))
    if not 0 < n_train < len(eligible):
        raise ValueError("episode split needs at least one episode on each side")
    train_episodes = eligible[order[:n_train]]
    train_clips = np.isin(episodes, train_episodes)
    mask = np.zeros(len(dataset.lengths), dtype=bool)
    mask[train_episodes] = True
    return (
        spt.data.Subset(dataset, np.flatnonzero(train_clips).tolist()),
        spt.data.Subset(dataset, np.flatnonzero(~train_clips).tolist()),
        mask,
    )


def fit_scalers(cfg, dataset, mask):
    """Z-score scalers of the ``normalize`` columns, fitted on the rows of the training episodes."""
    in_train = np.repeat(mask, dataset.lengths)
    return {
        column: swm.data.ZScoreScaler().fit(dataset.get_col_data(column)[in_train])
        for column in cfg["normalize"]
    }


def fit_pixel_stats(cfg, dataset, mask):
    """One mean and std over the frames of ``zscore_rows`` seeded rows of the training episodes,
    repeated for the three channels. Sobal et al.'s code z-scores its frames by such statistics of the noised
    data (vladisai/JEPA_SSL_NeurIPS_2022 at 03eb1730, ``data/single.py``)."""
    rows = np.flatnonzero(np.repeat(mask, dataset.lengths))
    count = min(cfg["zscore_rows"], len(rows))
    rows = np.sort(np.random.default_rng(0).choice(rows, count, replace=False))
    columns = {leaf["column"] for leaf in cfg["frames"]["leaves"].values()} | {*cfg["ids"].values()}
    batch = {c: torch.as_tensor(dataset.get_col_data(c)[rows])[:, None] for c in columns}
    # Its own Frames, since one keeps the env of the device it first draws on.
    std, mean = torch.std_mean(Frames(cfg["frames"], cfg["ids"])(batch)["pixels"])
    return {"mean": [mean.item()] * 3, "std": [std.item()] * 3}


def _non_default(env, kwargs):
    """``kwargs`` without the entries at the env constructor's default, which a file collected before
    kwargs were recorded (none stored) was drawn with. Both sides are compared in their JSON form, where
    a tuple is a list; a default JSON cannot hold matches nothing."""
    kwargs = json.loads(json.dumps(kwargs or {}))
    if not kwargs:
        return kwargs
    params = inspect.signature(REGISTRY[env].__init__).parameters
    defaults = {k: p.default for k, p in params.items() if p.default is not p.empty}
    defaults = json.loads(json.dumps(defaults, default=repr))
    return {k: v for k, v in kwargs.items() if k not in defaults or defaults[k] != v}


def _load(cfg, **overrides):
    """Load a dataset of ``cfg`` and check that its frame spec sets the env kwargs the file was collected with."""
    dataset = swm.data.load_dataset(**{**cfg["dataset"], **overrides})
    recorded = {}
    if isinstance(dataset, HDF5Dataset):
        with h5py.File(dataset.h5_path) as f:
            recorded = json.loads(f.attrs.get(KWARGS_ATTR, "{}"))
    env = cfg["frames"]["env"]
    given = cfg["frames"].get("kwargs")
    if _non_default(env, recorded) != _non_default(env, given):
        raise ValueError(
            f"{overrides.get('name', cfg['dataset']['name'])} was collected with env kwargs {recorded}, "
            f"but the frame spec has {given or {}}"
        )
    leave_out_capped_starts(dataset, cfg["frames"])
    return dataset


def _split(cfg, seed):
    """Return ``(dataset, train, val, mask)``: the loaded dataset, the two sides and the mask of
    training episodes."""
    dataset = _load(cfg)
    if "val" in cfg["split"]:
        val = _load(cfg, **cfg["split"]["val"])
        kept = np.isin(np.arange(len(dataset.lengths)), [ep for ep, _ in dataset.clip_indices])
        return dataset, dataset, val, kept
    split = cfg["split"]
    return dataset, *split_episodes(dataset, split["val_fraction"], split.get("seed", seed))


def _add_lamp_view(cfg, view, datasets, normalizers):
    """Extend the training and validation transforms with the lamp of their paired files."""
    frames = cfg["frames"]
    kwargs = frames.get("kwargs") or {}
    if not kwargs.get("lamp"):
        raise ValueError("inverse_view needs frames that draw a lamp")
    paired = {**cfg, "frames": {**frames, "kwargs": {**kwargs, "lamp": view["lamp"]}}}
    sides = ({"name": view["train"]}, {**cfg["split"]["val"], "name": view["val"]})
    for ds, side in zip(datasets, sides, strict=True):
        lamp = PairedLamp(ds, _load(paired, **side), frames, cfg["ids"])
        ds.transform = transforms.Compose(*normalizers, lamp)


def scalers(cfg, seed):
    """The scalers that ``build`` applies, for consumers outside the training loop such as planning."""
    cfg = OmegaConf.to_container(cfg, resolve=True)
    dataset, _, _, mask = _split(cfg, seed)
    return fit_scalers(cfg, dataset, mask)


def build(cfg, seed, files=None, file_frames=None):
    """Return ``(train, val)`` for a ``data`` config; ``train.get_dim("action")`` is the action width.

    ``files`` names two other files of the same dataset that replace the two sides (the probe and test
    files of measure). They are drawn and normalised like the training data, with scalers fitted on the
    training file. ``file_frames`` can specify the frame configuration of those files.

    ``inverse_view`` of the config names a training and a validation file that repeat the split's rows
    under another ``lamp``. Without ``files``, batches also hold those frames as ``inverse_pixels``.
    """
    cfg = OmegaConf.to_container(cfg, resolve=True)
    dataset, train, val, mask = _split(cfg, seed)
    if files:
        file_cfg = {**cfg, "frames": file_frames} if file_frames is not None else cfg
        train, val = (_load(file_cfg, name=name) for name in files)
        datasets = [train, val]
    else:
        datasets = [dataset] if isinstance(val, spt.data.Subset) else [dataset, val]

    # Statistics come from the training episodes only.
    normalizers = [
        transforms.WrapTorchTransform(scaler, source=column, target=column)
        for column, scaler in fit_scalers(cfg, dataset, mask).items()
    ]
    transform = transforms.Compose(*normalizers)
    stats = fit_pixel_stats(cfg, dataset, mask) if "zscore_rows" in cfg else dataset_stats.ImageNet
    view = None if files else cfg.get("inverse_view")
    drawn = ["pixels"]
    if cfg["frames"].get("pixel_target"):
        drawn.append("target_pixels")
    if cfg["frames"].get("steady_difference"):
        drawn.append("difference_pixels")
    if view:
        drawn.append("inverse_pixels")
    indicator = None
    if cfg["frames"].get("command_indicator") == "off":
        indicator = CommandIndicator()
    elif cfg["frames"].get("command_indicator"):
        if files or not isinstance(val, spt.data.Subset):
            raise ValueError("command indicator requires an episode split of the training dataset")
        indicator = CommandIndicator(dataset, mask, cfg["frames"]["command_indicator"])
    steps = [
        Frames(cfg["frames"], cfg["ids"], indicator),
        *(gpu_transforms.GPUNormalize(**stats, source=key, target=key) for key in drawn),
    ]
    gpu_transform = spt.data.GPUCompose(steps, compile=False)
    for ds in datasets:
        ds.transform = transform
        ds.gpu_transform = gpu_transform
    if view:
        _add_lamp_view(cfg, view, datasets, normalizers)
    return train, val
