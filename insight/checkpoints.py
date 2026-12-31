"""Portable checkpoint naming."""

from pathlib import Path

import stable_worldmodel as swm
from omegaconf import OmegaConf


def run_dir(runs, run):
    """Resolve a run's checkpoint directory."""
    return Path(swm.data.utils.get_cache_dir(runs, sub_folder="checkpoints"), run).resolve()


def load_config(runs, run, data_root):
    """Load a run's saved config against the current data root."""
    config = OmegaConf.load(run_dir(runs, run) / "config.yaml")
    config.data.dataset.cache_dir = data_root
    # Only training and validation draw the inverse view, so a saved run is read without its files.
    config.data.pop("inverse_view", None)
    return config


def filename(series, epoch, final_epoch):
    """Name a checkpoint from its run series and epoch."""
    if epoch == final_epoch and series.endswith(f"_ep{epoch}"):
        return f"{series}.pt"
    return f"{series}_epoch_{epoch}.pt"
