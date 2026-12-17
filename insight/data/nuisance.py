"""Nuisance overlays: seeded axes of a dataset, drawn on each rendered frame, uint8 or float.

``CornerSquare`` ports the corner tag of Enigma-Incorporated/The-Obsessed-Encoder@37819425
(``pixel_tag.py``). ``UniformNoise`` implements the uniform pixel noise described by Sobal et al. (2022,
arXiv 2211.10831, App. A.2). Their parameters are pure functions of ``(seed, episode)`` or
``(seed, episode, step)``, so train, measure and eval draw the same overlay for the same dataset row,
independent of how rows are batched. The hash is the counter-based ``lowbias32`` of stable-envs
``envs/miniworld/simulation/rng.py`` (torch version), which is private to its family.

Each overlay keeps a small *state* vector -- a tag's colours, a noise pattern's offsets -- and one config
sets how that state moves in time (``vary``), how many independent variables it carries (``k``) and, for a
tag, where each patch sits (``positions``):

- ``episode``: the state is fixed within an episode, so the past can predict it.
- ``frame``: the state is redrawn on every dataset row, which the past cannot predict.
- ``drift``: the state moves by a per-episode velocity, ``state(t) = state(0) + t * velocity``.
- ``walk``: the state accumulates seeded Gaussian steps of std ``sigma``,
  ``state(t) = state(0) + sum_{i=1..t} N(0, sigma^2)``.
- ``mixture``: one Bernoulli(p) per episode holds the state through the episode, else it is redrawn every
  frame; ``UniformNoise`` only.
- ``refresh``: each transition keeps the state with probability p, else redraws it, so the state at step t
  is the draw keyed by the last refresh step at or before t; ``UniformNoise`` only.

``episode`` and ``frame`` draw the state from ``(seed, episode)`` or ``(seed, episode, step)``; ``drift``
and ``walk`` build on the same draws; ``mixture`` and ``refresh`` choose between or key those draws with
seeded Bernoulli draws of hold probability ``p``, so an adjacent pair shares the state with probability
``p`` in both. States are wrapped into range when drawn -- colours modulo 256, noise offsets modulo the
frame -- so a drifted or walked state still renders valid pixels.
"""

import math

import torch

_M32 = 0xFFFFFFFF
_C1, _C2 = 0x7FEB352D, 0x846CA68B


def _mul(x, c):
    """``x * c mod 2**32`` for ``x, c < 2**32`` in int64 without overflow."""
    return (x * (c & 0xFFFF) + (((x * (c >> 16)) & 0xFFFF) << 16)) & _M32


def mix(x):
    """The ``lowbias32`` integer hash of an int or an int64 tensor."""
    x = x & _M32
    x = x ^ (x >> 16)
    x = _mul(x, _C1)
    x = x ^ (x >> 15)
    x = _mul(x, _C2)
    return x ^ (x >> 16)


def draw(seed, episode, step, k):
    """32 random bits for draw ``k`` of the stream of ``(seed, episode[, step])``, as int64.

    ``seed`` is an int; ``episode`` and ``step`` are int64 tensors of one shape, or ``step`` is None; ``k``
    is an int or an int64 tensor that broadcasts against them.
    """
    base = mix(mix(mix((seed & _M32) ^ 0x3C6EF372) ^ ((seed >> 32) & _M32)) ^ (episode & _M32))
    if step is not None:
        base = mix(base ^ mix(step))
    return mix(base ^ mix(k))


# Random-stream layout. Every field owns a fixed block of draw indices and puts its variable index inside
# its block, so adding a variable to one field never redraws another's: a k = 1 and a k = 2 run draw the
# same values for their first variables, which keeps a k ablation paired. The blocks sit above any pattern
# region, whose reach is k * H * W.
_FIELD = 1 << 22
_TAG_COLOUR, _TAG_VELOCITY, _TAG_WALK = 0, _FIELD, 2 * _FIELD
_NOISE_OFFSET, _NOISE_VELOCITY, _NOISE_WALK = 3 * _FIELD, 4 * _FIELD, 5 * _FIELD
_NOISE_HOLD, _NOISE_REFRESH = 6 * _FIELD, 7 * _FIELD


def _unit(seed, episode, step, index):
    """A uniform draw in ``[0, 1)`` from the already-shaped ``(seed, episode, step, index)`` stream."""
    return (draw(seed, episode, step, index) >> 8).float().div_(1 << 24)


def _uniform(seed, episode, step, index):
    """A uniform draw in ``[0, 1)`` for the variables ``index`` of ``(seed, episode[, step])``.

    ``episode`` and ``step`` are ``(...,)`` and ``index`` an int64 tensor of variable ids; the variable
    axis is last, so the result broadcasts against an episode of any shape.
    """
    step = step.long()[..., None] if step is not None else None
    return _unit(seed, episode.long()[..., None], step, index)


def _gauss(u1, u2):
    """A standard normal from two ``[0, 1)`` uniforms (Box-Muller); ``u1`` is floored away from 0."""
    return torch.sqrt(-2 * torch.log(u1.clamp(min=1e-7))) * torch.cos(2 * math.pi * u2)


def _signed(seed, episode, step, index):
    """A uniform draw in ``[-1, 1)`` for the variables ``index`` of ``(seed, episode[, step])``."""
    return 2 * _uniform(seed, episode, step, index) - 1


def _wrap(state):
    """Wrap an unwrapped float colour state into uint8 in 0-255.

    Flooring before the modulus keeps a state just below zero at 255 rather than at 256, which a float
    ``remainder`` can return and which casts to uint8 differently on different devices.
    """
    return state.floor().long().remainder(256).to(torch.uint8)


def _walk(seed, episode, step, n, sigma, index):
    """Cumulative Gaussian walk of ``n`` variables at each row's ``step``, shaped ``(..., n)``.

    The walk is exactly zero at step 0. The increment from step ``i - 1`` to ``i`` is a Box-Muller pair of
    std ``sigma`` drawn from ``(seed, episode, i)`` at the indices ``index + 2m`` and ``index + 2m + 1`` of
    variable ``m``, so the increments are independent across variables, steps and episodes. Each row
    gathers its own prefix of a scan accumulated in float64, so a row's state does not depend on the
    batch's longest step. The scan costs O(B, T, max_step, n) and one host sync, cheap at current episode
    lengths. ``step`` None gives a zero walk.
    """
    if step is None:
        return episode.new_zeros(*episode.shape, n)
    episode, step = episode.long(), step.long()
    max_step = int(step.max().item())
    steps = torch.arange(1, max_step + 1, device=step.device, dtype=step.dtype)
    m = torch.arange(n, device=step.device).view(1, 1, n)
    u1 = _unit(seed, episode[..., None, None], steps.view(1, -1, 1), index + 2 * m)
    u2 = _unit(seed, episode[..., None, None], steps.view(1, -1, 1), index + 2 * m + 1)
    cum = (sigma * _gauss(u1, u2)).cumsum(dim=-2, dtype=torch.float64)
    cum = torch.cat([cum.new_zeros(*episode.shape, 1, n), cum], dim=-2)
    at = step.unsqueeze(-1).unsqueeze(-1).expand(*step.shape, 1, n)
    return cum.gather(-2, at).squeeze(-2).float()


def _last_refresh(seed, episode, step, p, index):
    """The last refresh step at or before each row's ``step``, shaped like ``step``.

    The transition into step ``t >= 1`` keeps the state with probability ``p``: its refresh event is a
    uniform draw at ``index`` of ``(seed, episode, t)``, which refreshes once it reaches ``p``, and step 0
    always refreshes. Each row scans the events at steps 1..max_step, takes the running max of the
    refreshing steps and gathers its own entry, so its key is a pure function of ``(seed, episode)`` and
    the steps up to the row's, not of the batch's longest step. ``step`` None gives step 0 everywhere.
    """
    if step is None:
        return episode.new_zeros(*episode.shape)
    episode, step = episode.long(), step.long()
    max_step = int(step.max().item())
    steps = torch.arange(1, max_step + 1, device=step.device, dtype=step.dtype)
    u = _unit(seed, episode[..., None, None], steps.view(1, -1, 1), index).squeeze(-1)
    refresh = u >= p
    refresh = torch.cat([refresh.new_ones(*episode.shape, 1), refresh], dim=-1)
    pos = torch.arange(max_step + 1, device=step.device, dtype=step.dtype)
    last = torch.cummax(torch.where(refresh, pos, -1), dim=-1).values
    return last.gather(-1, step[..., None]).squeeze(-1)


class CornerSquare:
    """A square of ``size`` pixels per tag, in its own colour, at one of ``positions``.

    ``vary`` is the temporal mode of the colour state (``episode``, ``frame``, ``drift``, ``walk``); see
    the module docstring. ``positions`` is one ``(row, col)`` top-left corner per tag, so ``k`` tags give
    ``k`` patches; the default ``[(0, 0)]`` puts the single tag in the top-left corner. ``rate`` is
    the drift speed and ``sigma`` the walk step size, both in colour units (0-255) per step.
    """

    def __init__(self, size, vary, seed, positions=None, rate=1.0, sigma=1.0):
        assert vary in ("episode", "frame", "drift", "walk"), vary
        self.size, self.vary, self.seed = size, vary, seed
        self.positions = [tuple(p) for p in (positions if positions is not None else [(0, 0)])]
        self.k = len(self.positions)
        self.rate, self.sigma = rate, sigma

    def _base(self, episode, step):
        """The step-0 colour state ``(..., k, 3)`` in 0-255, from ``(seed, episode[, step])``."""
        # A colour is the top byte of the draw, not the [0, 1) draw _uniform gives.
        step = step.long()[..., None] if self.vary == "frame" else None
        bits = draw(
            self.seed,
            episode.long()[..., None],
            step,
            torch.arange(3 * self.k, device=episode.device) + _TAG_COLOUR,
        )
        return (bits >> 24).float().reshape(*episode.shape, self.k, 3)

    def velocity(self, episode):
        """Per-episode drift velocity ``(..., k, 3)`` in colour units per step."""
        idx = torch.arange(3 * self.k, device=episode.device) + _TAG_VELOCITY
        return (self.rate * _signed(self.seed, episode, None, idx)).reshape(
            *episode.shape, self.k, 3
        )

    def state(self, episode, step=None):
        """The colour state ``(..., k, 3)`` at ``step``, unwrapped, so it may leave 0-255 for drift/walk."""
        base = self._base(episode, step)
        if self.vary == "drift" and step is not None:
            return base + step.long()[..., None, None] * self.velocity(episode)
        if self.vary == "walk":
            walked = _walk(self.seed, episode, step, 3 * self.k, self.sigma, _TAG_WALK)
            return base + walked.reshape(*base.shape)
        return base

    def colour(self, episode, step=None):
        """RGB uint8 colours ``(..., 3)`` for ``k == 1`` or ``(..., k, 3)`` of the state wrapped into 0-255."""
        colours = _wrap(self.state(episode, step))
        return colours.squeeze(-2) if self.k == 1 else colours

    def __call__(self, frames, episode, step=None):
        """Stamp ``(..., H, W, 3)`` uint8 ``frames`` in place and return them."""
        colours = _wrap(self.state(episode, step))
        for j, (row, col) in enumerate(self.positions):
            frames[..., row : row + self.size, col : col + self.size, :] = colours[..., j, :][
                ..., None, None, :
            ]
        return frames


class UniformNoise:
    """Blend uniform noise into a frame: ``(o + alpha * 255 * Z) / (1 + alpha)`` with Z in [0, 1).

    Z is drawn per pixel and shared by the three channels, and its marginal is U[0, 1) for every ``k``, so
    ``alpha`` sets the noise amplitude whatever the other knobs are. ``vary`` is the temporal mode of the
    noise state (``episode``, ``frame``, ``drift``, ``walk``, ``mixture``, ``refresh``); see the module
    docstring. ``k`` is the number of independent noise components, each a per-episode pattern rolled by
    its own seeded offset and summed modulo 1; it needs ``drift`` or ``walk``, which carry the components.
    ``patch`` is a ``(size, row, col)`` box to blend inside, or None for the whole frame; the pixels outside
    keep their values. ``rate`` and ``sigma`` are the drift speed and walk step size, in fractions of H * W
    per step, and a raster-order roll: one unit of offset moves the pattern a whole frame, so the same
    ``rate`` moves about as many pixels per step as the frame is wide. ``episode`` and ``frame`` draw Z per
    pixel from ``(seed, episode)`` or ``(seed, episode, step)``; ``drift`` and ``walk`` keep a per-episode
    pattern and move its offset; ``mixture`` and ``refresh`` draw a seeded Bernoulli of hold probability
    ``p``: ``mixture`` holds the per-episode pattern through the episode with probability ``p`` and
    redraws it per frame otherwise, and ``refresh`` keeps the pattern across a transition with probability
    ``p``, so the pattern at ``step`` is the draw keyed by the last refresh step at or before it. Dividing
    by ``1 + alpha`` keeps a uint8 frame in range at the paper's signal-to-noise ratio. A float frame has
    no range to keep and gets ``o + alpha * 255 * Z``, following the authors' code
    (vladisai/JEPA_SSL_NeurIPS_2022 at 03eb1730, ``data/single.py``).
    """

    def __init__(self, alpha, vary="frame", seed=0, k=1, rate=None, sigma=None, patch=None, p=0.8):
        assert vary in ("episode", "frame", "drift", "walk", "mixture", "refresh"), vary
        if vary in ("episode", "frame", "mixture", "refresh"):
            assert k == 1, "k components need drift or walk, which carry the offsets"
        if vary == "drift":
            assert rate is not None, "drift needs an explicit rate"
        if vary == "walk":
            assert sigma is not None, "walk needs an explicit sigma"
        self.alpha, self.vary, self.seed = alpha, vary, seed
        self.k, self.rate, self.sigma, self.patch, self.p = k, rate, sigma, patch, p

    def pattern(self, episode, step, height, width):
        """Z of ``(..., H, W)`` for the int tensors of dataset ids ``episode`` and ``step``."""
        if self.vary == "mixture":
            pixel = torch.arange(height * width, device=episode.device)
            held = _uniform(self.seed, episode, None, _NOISE_HOLD) < self.p
            z = torch.where(
                held,
                _uniform(self.seed, episode, None, pixel),
                _uniform(self.seed, episode, step, pixel),
            )
            return z.reshape(*episode.shape, height, width)
        if self.vary in ("episode", "frame", "refresh"):
            pixel = torch.arange(height * width, device=episode.device)
            key = None
            if self.vary == "frame":
                key = step
            elif self.vary == "refresh":
                key = _last_refresh(self.seed, episode, step, self.p, _NOISE_REFRESH)
            z = _uniform(self.seed, episode, key, pixel)
            return z.reshape(*episode.shape, height, width)
        return self._shifted(episode, step, height, width)

    def _shifted(self, episode, step, height, width):
        """``k`` per-episode patterns rolled by seeded offsets that drift or walk, then summed mod 1."""
        length = height * width
        pixel = torch.arange(self.k * length, device=episode.device)
        z = _uniform(self.seed, episode, None, pixel).reshape(*episode.shape, self.k, length)
        idx = torch.arange(self.k, device=episode.device)
        offset = _uniform(self.seed, episode, None, _NOISE_OFFSET + idx)
        if self.vary == "drift":
            velocity = self.rate * _signed(self.seed, episode, None, _NOISE_VELOCITY + idx)
            if step is not None:
                offset = offset + step.long()[..., None] * velocity
        else:
            offset = offset + _walk(self.seed, episode, step, self.k, self.sigma, _NOISE_WALK)
        shift = (offset * length).round().long()
        position = torch.arange(length, device=episode.device)
        index = (position.view(1, 1, length) - shift.unsqueeze(-1)) % length
        # A sum modulo 1 of independent uniforms is uniform, so Z keeps its U[0, 1) marginal for every k.
        return z.gather(-1, index).sum(dim=-2).remainder(1.0).reshape(*episode.shape, height, width)

    def __call__(self, frames, episode, step=None):
        """Return ``(B, T, H, W, 3)`` uint8 or float ``frames`` with the noise over the frame or ``patch``."""
        height, width = frames.shape[-3:-1]
        if self.patch is None:
            z = self.pattern(episode, step, height, width)
            noisy = frames.float() + self.alpha * 255 * z[..., None]
            if frames.is_floating_point():
                return noisy
            return (noisy / (1 + self.alpha)).round().to(torch.uint8)
        size, row, col = self.patch
        z = self.pattern(episode, step, size, size)
        noisy = (
            frames[..., row : row + size, col : col + size, :].float()
            + self.alpha * 255 * z[..., None]
        )
        if not frames.is_floating_point():
            noisy = (noisy / (1 + self.alpha)).round()
        out = frames.clone()
        out[..., row : row + size, col : col + size, :] = noisy.to(frames.dtype)
        return out
