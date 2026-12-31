"""Draw frames from stored state rows with stable-envs.

Following stable-envs' ``examples/lewm/state_render.py``, fill State fields from dataset rows and
call ``env.render(state)``, or ``env.render_float(state)`` for a float spec, as a stable-pretraining
GPU transform. Each leaf of the frame spec maps a range of a dataset column to one State field. During
training, stable-pretraining calls this transform after batch transfer; the overlays of
``spec["nuisance"]`` are drawn on the rendered frames.
"""

from collections.abc import Sequence

import hydra
import stable_envs as snv
import torch
from einops import rearrange
from stable_envs import get_field
from torch import nn

from insight import envs  # noqa: F401  registers the toy environments


def frame_columns(spec, ids, overlays):
    """Dataset columns needed to draw frames, including overlay identifiers when used."""
    columns = {leaf["column"] for leaf in spec["leaves"].values()}
    if overlays:
        columns.update(ids.values())
    return sorted(columns)


class Frames(nn.Module):
    """Write ``(B, T, D)`` state columns into States and set ``batch["pixels"]`` to ``(B, T, 3, H, W)`` floats in [0, 1].

    Fields not named in ``spec["leaves"]`` keep their ``env.reset(seed=0)`` values, and the fields in
    ``spec["zero"]`` are cleared. ``spec`` is a plain container. The overlays of ``spec["nuisance"]``,
    applied in order, read the dataset's ``ids`` columns (``{"episode": name, "step": name}``) of the batch.
    ``spec["steady_difference"]`` names overlays to leave out of a second drawing of the same rows,
    ``batch["difference_pixels"]``, which MotionJEPA's difference encoder then reads in place of ``pixels``.
    A batch with ``inverse_state``, a second version of the ``state`` column, also gets those rows drawn
    as ``batch["inverse_pixels"]``.
    With ``spec["float"]`` the env's ``render_float`` draws, so frames are never rounded to uint8, and an
    overlay may take ``pixels`` past 1.
    """

    def __init__(self, spec, ids):
        super().__init__()
        self.spec = spec
        self.ids = ids
        overlays = {k: hydra.utils.instantiate(c) for k, c in (spec.get("nuisance") or {}).items()}
        self.nuisance = list(overlays.values())
        left_out = spec.get("steady_difference")
        if left_out is None:
            left_out = ()
        if isinstance(left_out, str) or not isinstance(left_out, Sequence):
            raise TypeError("steady_difference must be a sequence of configured nuisance names")
        if any(not isinstance(name, str) or name not in overlays for name in left_out):
            raise ValueError("steady_difference must contain only configured nuisance names")
        self.steady = [v for k, v in overlays.items() if k not in left_out] if left_out else None
        self.leaves = [(v["leaf"], v["column"], *v["columns"]) for v in spec["leaves"].values()]
        self._env = self._template = None
        self._states = {}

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
        frames = render(state, size=self.spec["size"])
        frames = rearrange(frames, "(b t) h w c -> b t h w c", b=b)
        for overlay in self.nuisance if overlays is None else overlays:
            frames = overlay(frames, batch[self.ids["episode"]], batch[self.ids["step"]])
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
        if self.steady is not None:
            batch["difference_pixels"] = self._pixels(batch, self.steady)
        if "inverse_state" in batch:
            batch["inverse_pixels"] = self._pixels({**batch, "state": batch["inverse_state"]})
        return batch
