"""Draw frames from stored state rows with stable-envs.

Following stable-envs' ``examples/lewm/state_render.py``, fill State fields from dataset rows and
call ``env.render(state)``, or ``env.render_float(state)`` for a float spec, as a stable-pretraining
GPU transform. Each leaf of the frame spec maps a range of a dataset column to one State field. During
training, stable-pretraining calls this transform after batch transfer; the overlays of
``spec["nuisance"]`` are drawn on the rendered frames, except those with a ``variation`` method, which
the renderer draws.
"""

from collections.abc import Mapping, Sequence

import hydra
import stable_envs as snv
import torch
from einops import rearrange
from stable_envs import get_field
from torch import nn
from torchvision.transforms import functional as TF

from insight import envs  # noqa: F401  registers the toy environments
from insight.data.command_indicator import CommandIndicator


def frame_columns(spec, ids, overlays):
    """Dataset columns needed to draw frames, including overlay identifiers when used."""
    columns = {leaf["column"] for leaf in spec["leaves"].values()}
    columns.update((spec.get("variation_columns") or {}).values())
    if overlays or spec.get("command_indicator"):
        columns.update(ids.values())
    return sorted(columns)


class Frames(nn.Module):
    """Write ``(B, T, D)`` state columns into States and set ``batch["pixels"]`` to ``(B, T, 3, H, W)`` floats in [0, 1].

    Fields not named in ``spec["leaves"]`` keep their ``env.reset(seed=0)`` values, and the fields in
    ``spec["zero"]`` are cleared. ``spec`` is a plain container. The overlays of ``spec["nuisance"]``,
    applied in order, read the dataset's ``ids`` columns (``{"episode": name, "step": name}``) of the batch.
    An overlay with a ``variation`` method does not change finished frames: what it returns for the episode
    ids is the ``variation`` argument of the render call.
    ``spec["steady_difference"]`` names overlays to leave out of a second drawing of the same rows,
    ``batch["difference_pixels"]``, which MotionJEPA's difference encoder then reads in place of ``pixels``.
    A batch with ``inverse_state``, a second version of the ``state`` column, also gets those rows drawn
    as ``batch["inverse_pixels"]``.
    With ``spec["float"]`` the env's ``render_float`` draws, so frames are never rounded to uint8, and an
    overlay may take ``pixels`` past 1.
    ``spec["steady_difference"]`` may also be a mapping, which gives each named overlay config arguments to
    override in the second drawing, such as ``{camera: {rate: 0}}``; a null entry leaves the overlay out.
    """

    def __init__(self, spec, ids, command_indicator=None):
        super().__init__()
        self.spec = spec
        self.ids = ids
        mode = spec.get("command_indicator")
        if mode == "off" and command_indicator is None:
            command_indicator = CommandIndicator()
        if mode in ("coupled", "replay") and command_indicator is None:
            raise ValueError("active command indicator requires a dataset-bound command source")
        if mode and command_indicator is not None and command_indicator.mode != mode:
            raise ValueError("command source does not match frame spec")
        self.command_indicator = command_indicator
        overlays = {k: hydra.utils.instantiate(c) for k, c in (spec.get("nuisance") or {}).items()}
        self.nuisance = list(overlays.values())
        self.steady = self._steady(overlays)
        target = spec.get("pixel_target")
        self.pixel_target = hydra.utils.instantiate(target) if target else None
        self.leaves = [(v["leaf"], v["column"], *v["columns"]) for v in spec["leaves"].values()]
        self._env = self._template = None
        self._states = {}

    def _steady(self, overlays):
        """The overlays of the second drawing, or None without one."""
        changes = self.spec.get("steady_difference")
        if changes is None:
            return None
        if not isinstance(changes, Mapping):
            if isinstance(changes, str) or not isinstance(changes, Sequence):
                raise TypeError("steady_difference must be a sequence or mapping of nuisance names")
            changes = dict.fromkeys(changes)
        if any(not isinstance(name, str) or name not in overlays for name in changes):
            raise ValueError("steady_difference must contain only configured nuisance names")
        if any(v is not None and not isinstance(v, Mapping) for v in changes.values()):
            raise TypeError("steady_difference values must be null or arguments to override")
        if not changes:
            return None
        steady = []
        for name, overlay in overlays.items():
            if name not in changes:
                steady.append(overlay)
            elif changes[name] is not None:
                config = self.spec["nuisance"][name]
                steady.append(hydra.utils.instantiate(config, **changes[name]))
        return steady

    def __getstate__(self):
        # gymnasium deep-copies env kwargs (Wrapper.spec); drop the live env from copies.
        state = self.__dict__.copy()
        state.update(_env=None, _template=None, _states={})
        return state

    def _env_on(self, device):
        if self._env is None:
            self._env = snv.make(
                self.spec["env"], num_envs=1, device=str(device), **(self.spec.get("kwargs") or {})
            )
            self._env.reset(seed=0)
            self._template = self._env.get_state()
        return self._env

    def _state(self, n):
        if n not in self._states:
            self._states[n] = self._template.expand(n).clone()
        return self._states[n]

    @torch.no_grad()
    def draw(self, batch, overlays=None):
        """Return the ``(B, T, H, W, 3)`` frames of the ``(B, T, D)`` columns of ``batch``.

        They are uint8, or float in the same 0-255 units with ``spec["float"]``. ``overlays`` replaces the
        overlays of the spec.
        """
        column = self.leaves[0][1]
        b, t = batch[column].shape[:2]
        env = self._env_on(batch[column].device)
        state = self._state(b * t)
        for leaf, column, start, stop in self.leaves:
            field = get_field(state, leaf)
            field.copy_(batch[column][..., start:stop].reshape(field.shape).to(field.dtype))
        for leaf in self.spec.get("zero") or ():
            get_field(state, leaf).zero_()
        render = env.render_float if self.spec.get("float") else env.render
        overlays = self.nuisance if overlays is None else overlays
        variation = {
            leaf: batch[column].reshape(b * t, -1)
            for leaf, column in (self.spec.get("variation_columns") or {}).items()
        }
        for overlay in overlays:
            if hasattr(overlay, "variation"):
                variation |= overlay.variation(batch[self.ids["episode"]])
        options = {"variation": variation} if variation else {}
        render_size = self.spec.get("render_size", self.spec["size"])
        frames = render(state, size=render_size, **options)
        if render_size != self.spec["size"]:
            frames = TF.resize(frames.permute(0, 3, 1, 2), [self.spec["size"]] * 2).permute(
                0, 2, 3, 1
            )
        frames = rearrange(frames, "(b t) h w c -> b t h w c", b=b)
        for overlay in overlays:
            if not hasattr(overlay, "variation"):
                frames = overlay(frames, batch[self.ids["episode"]], batch[self.ids["step"]])
        if self.command_indicator is not None:
            if self.command_indicator.mode == "off":
                frames = self.command_indicator(frames)
            else:
                frames = self.command_indicator(
                    frames, batch[self.ids["episode"]], batch[self.ids["step"]]
                )
        return frames

    def columns(self, state):
        """Read the columns of a State, shaped ``(B, 1, D)``: the inverse of what ``draw`` writes."""
        out = {}
        for leaf, column, start, stop in self.leaves:
            field = get_field(state, leaf)
            if column not in out:
                width = max(stop for _, c, _, stop in self.leaves if c == column)
                out[column] = field.new_zeros(field.shape[0], 1, width)
            out[column][..., start:stop] = field.reshape(field.shape[0], 1, stop - start)
        return out

    def _pixels(self, batch, overlays=None):
        frames = self.draw(batch, overlays)
        return rearrange(frames, "b t h w c -> b t c h w").float().div_(255)

    def forward(self, batch):
        batch["pixels"] = self._pixels(batch)
        if self.pixel_target is not None:
            target = rearrange(batch["pixels"].clone().mul_(255), "b t c h w -> b t h w c")
            target = self.pixel_target(target, batch[self.ids["episode"]], batch[self.ids["step"]])
            batch["target_pixels"] = rearrange(target, "b t h w c -> b t c h w").float().div_(255)
        if self.steady is not None:
            batch["difference_pixels"] = self._pixels(batch, self.steady)
        if "inverse_state" in batch:
            batch["inverse_pixels"] = self._pixels({**batch, "state": batch["inverse_state"]})
        return batch
