"""The Dino game of MotionJEPA (mkarmann/motion-jepa, commit 1ef29a7, ``src/data/dino.py``), as a stable-envs environment.

The release is copyright 2026 the MotionJEPA authors under CC BY-NC 4.0 (licence added at commit 6ac707d).
This port adapts its step and renderer, so it carries that attribution and the non-commercial
restriction.

A dino jumps over a cactus that scrolls towards it; clouds scroll behind in three parallax layers, a
row of hearts counts the lives left, and the sky is tinted. One action jumps when it is at least 0.5
and the dino is on the ground. The release's step and renderer are ported operation by operation, so
every state field and every frame equals ``DinoDataset.simulate`` and ``draw_states``. The State holds
the release's 10 fields in its column order, then four fields for the knobs below.

The release derives its collision constants from the sprites' pixel sizes, so its physics change with
``img_size``. They are frozen here at 112 px, the size of every release Dino run, and ``_step`` never
reads the render size, so a frame may be drawn at any size. Heights are fractions of the jump apex, as in
the ``dino_y`` field.

Each knob is off by default and then leaves the release unchanged:

- ``decoy``: a second cactus, in its own lane above the jump, with the real cactus's sprite and speed law
  and its own phase and speed. It never collides.
- ``ceiling``: ``(low, high)`` of a per-episode height, uniform and constant within the episode. It is
  drawn as a bar and stops the jump there, so the dino lands sooner and may jump again. Start states are
  drawn without it, so a start may hold the dino above the bar, and the first step caps it. With
  ``ceiling_levels``, a subset of that range, the height is one of those values instead.
- ``lamp``: an indicator that row ``t + 1`` draws, lit when action ``t`` was a jump; the first row's lamp
  is off. With ``"replay"`` it is lit by the jump of the previous environment in the batch instead, so
  it has the actions' marginal and is independent of the episode's own actions when the episodes'
  actions are.
  Replay needs a batch of at least two environments to step.
- ``cloud_scale``: a scale on the cloud shapes; 1 is the release.

The variation ``backdrop.lattice`` of ``render`` is a coarse grid of brightness added smoothly to the sky,
behind the clouds and everything else; its default of zeros is the release's plain sky.
"""

import functools
import math
from typing import NamedTuple

import numpy as np
import stable_envs as snv
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from stable_envs import spaces
from stable_envs.registry import register

from insight.data.nuisance import Backdrop

PHYSICS_SIZE = 112  # px; the render size the collision constants come from
SPEED_STEP = 0.5 * (math.sqrt(5.0) - 1.0)  # golden-ratio conjugate: low-discrepancy cactus speeds
N_HEARTS = 10
CLOUD_SCROLL = 0.022  # base scroll per step, the middle layer's; the multipliers scale it
CLOUD_SPEED_MULTS = (0.45, 1.0, 1.85)  # highest, middle, lowest cloud
CLOUD_Y_SHIFT = 0.08
HEARTS_PER_ROW = 5
JUMP_SPEED = 0.18
GRAVITY = 0.05
CACTUS_SPEED = 0.055
CACTUS_SPEED_LO, CACTUS_SPEED_HI = 0.5 * CACTUS_SPEED, 1.5 * CACTUS_SPEED
WARMUP_STEPS = 64
DINO_X = 0.14
DINO_HALF_W = 0.028
GROUND_THICKNESS = 0.07
GROUND_CY = 1.0 - GROUND_THICKNESS
GROUND_COLOR = (0.06, 0.05, 0.04)
SKY_TOP, SKY_MID, SKY_HORIZON = (0.015, 0.02, 0.07), (0.12, 0.12, 0.38), (0.72, 0.58, 0.88)
SKY_DELTA = ((-0.02, 0.02, 0.04), (-0.05, 0.04, 0.08), (-0.14, 0.08, 0.06))
BACKDROP_GAIN = 0.2  # brightness a lattice value of 1 adds to the sky
CEILING_COLOR = (0.10, 0.09, 0.08)
LAMP_ON, LAMP_OFF = (1.0, 0.85, 0.2), (0.16, 0.16, 0.18)
DECOY_FEET = 0.58  # frame fraction; above the highest jump, so the lane never meets the dino

# Columns of the full state: the release's 10 in its order, then the knobs'.
(CLOUD0, DINO_Y, DINO_VY, CACTUS_X, CACTUS_V, HEARTS, CLOUD_H, TINT, CLOUD1, CLOUD2) = range(10)
DECOY_X, DECOY_V, CEILING, LAMP = range(10, 14)
SCROLL_COLUMNS = (CLOUD0, CLOUD1, CLOUD2)
FIELDS = (
    ("cloud0_scroll", ("clouds", "scroll0")),
    ("dino_y", ("dino", "y")),
    ("dino_vy", ("dino", "vy")),
    ("cactus_x", ("cactus", "x")),
    ("cactus_speed", ("cactus", "speed")),
    ("hearts", ("hearts",)),
    ("cloud_height", ("clouds", "height")),
    ("sky_tint", ("sky", "tint")),
    ("cloud1_scroll", ("clouds", "scroll1")),
    ("cloud2_scroll", ("clouds", "scroll2")),
    ("decoy_x", ("decoy", "x")),
    ("decoy_speed", ("decoy", "speed")),
    ("ceiling_height", ("ceiling", "height")),
    ("lamp", ("lamp", "on")),
)
# Columns every frame draws; the velocities never appear in one.
DRAWN = (CLOUD0, DINO_Y, CACTUS_X, HEARTS, CLOUD_H, TINT, CLOUD1, CLOUD2)


def _jump_apex():
    y, vy, apex = 0.0, JUMP_SPEED, 0.0
    for _ in range(64):
        y += vy
        vy -= GRAVITY
        apex = max(apex, y)
        if y <= 0.0:
            break
    return apex


APEX = _jump_apex()
JUMP_RANGE = 0.40 * APEX  # frame fraction the dino rises at the apex


def _rgba(img):
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _crop_alpha(tex, thresh=0.05):
    opaque = tex[3] > thresh
    rows = opaque.any(dim=1).nonzero(as_tuple=False)
    cols = opaque.any(dim=0).nonzero(as_tuple=False)
    if rows.numel() == 0 or cols.numel() == 0:
        return tex
    return tex[:, int(rows[0]) : int(rows[-1]) + 1, int(cols[0]) : int(cols[-1]) + 1]


def _scale(tex, height):
    _, h0, w0 = tex.shape
    width = max(8, round(height * w0 / max(h0, 1)))
    return F.interpolate(tex.unsqueeze(0), size=(height, width), mode="nearest").squeeze(0)


def _fill_transparent_rgb(tex, rgb):
    fill = torch.tensor(rgb, dtype=tex.dtype).view(3, 1, 1)
    tex = tex.clone()
    tex[:3] = torch.where(tex[3:4] > 0, tex[:3], fill.expand_as(tex[:3]))
    return tex


def _boxes(size, grid_w, grid_h, out_h, parts, fill_rgb):
    img = Image.new("RGBA", (grid_w, grid_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    for x0, y0, x1, y1, color in parts:
        draw.rectangle((x0, y0, x1, y1), fill=color)
    tex = _scale(_crop_alpha(_rgba(img)), max(10, round(size * out_h)))
    return _fill_transparent_rgb(tex, fill_rgb)


def _make_dino(size):
    body, dark, eye, belly = (18, 18, 16, 255), (8, 8, 7, 255), (4, 4, 4, 255), (28, 28, 24, 255)
    parts = [
        (2, 20, 10, 24, body), (0, 18, 6, 22, body),
        (10, 16, 28, 28, body), (12, 22, 26, 30, belly),
        (24, 10, 32, 20, body), (28, 6, 42, 16, body), (30, 8, 40, 14, belly), (38, 8, 40, 10, eye),
        (40, 10, 46, 15, body), (42, 12, 46, 13, dark),
        (26, 20, 32, 23, body), (30, 22, 34, 24, dark),
        (12, 28, 18, 36, body), (12, 34, 18, 38, dark),
        (20, 28, 26, 36, body), (20, 34, 26, 38, dark),
    ]  # fmt: skip
    return _boxes(size, 48, 40, 0.11, parts, [18 / 255, 18 / 255, 16 / 255])


def _make_cactus(size):
    green, dark, light = (16, 22, 16, 255), (8, 12, 8, 255), (24, 30, 22, 255)
    parts = [
        (11, 4, 17, 47, green), (11, 4, 13, 47, dark), (15, 4, 17, 47, light),
        (4, 16, 12, 20, green), (4, 10, 8, 20, green), (4, 10, 6, 20, dark),
        (16, 22, 24, 26, green), (20, 14, 24, 26, green), (22, 14, 24, 26, light),
        (12, 2, 16, 6, green),
    ]  # fmt: skip
    return _boxes(size, 28, 48, 0.14, parts, [16 / 255, 22 / 255, 16 / 255])


# The 7x6 pixel heart, one cell per pixel.
_HEART_FILLED = frozenset(
    {(1, 0), (2, 0), (4, 0), (5, 0)}
    | {(x, y) for y in (1, 2) for x in range(7)}
    | {(x, 3) for x in range(1, 6)}
    | {(2, 4), (3, 4), (4, 4), (3, 5)}
)
_HEART_OUTLINE = frozenset(
    (x, y)
    for x, y in _HEART_FILLED
    if any((x + dx, y + dy) not in _HEART_FILLED for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)))
)


def _make_heart(size, pixels):
    img = Image.new("RGBA", (7, 6), (0, 0, 0, 0))
    for x, y in pixels:
        img.putpixel((x, y), (255, 255, 255, 255))
    tex = _rgba(img)
    cell = max(1, round(size * 0.075 / 6.0))
    if cell > 1:
        tex = tex.repeat_interleave(cell, dim=1).repeat_interleave(cell, dim=2)
    return _fill_transparent_rgb(tex, [1.0, 1.0, 1.0])


def _make_heart_strips(size):
    """The HUD for 0 to ``N_HEARTS`` filled hearts, wrapped into rows of ``HEARTS_PER_ROW``."""
    filled, empty = _make_heart(size, _HEART_FILLED), _make_heart(size, _HEART_OUTLINE)
    _, sh, sw = filled.shape
    gap = max(1, round(size * 0.010))
    n_cols = min(HEARTS_PER_ROW, N_HEARTS)
    n_rows = (N_HEARTS + n_cols - 1) // n_cols
    strips = filled.new_zeros(
        N_HEARTS + 1, 4, n_rows * sh + (n_rows - 1) * gap, n_cols * sw + (n_cols - 1) * gap
    )
    for n_filled in range(N_HEARTS + 1):
        for i in range(N_HEARTS):
            row, col = divmod(i, n_cols)
            y0, x0 = row * (sh + gap), col * (sw + gap)
            strips[n_filled, :, y0 : y0 + sh, x0 : x0 + sw] = filled if i < n_filled else empty
    return strips


def _make_cloud_layers(size, cloud_scale):
    """Three x-tilable cloud tiles, highest first. ``cloud_scale`` scales every ellipse's radii."""
    s = size
    fill = (214, 220, 238, 235)

    def layer(ellipses):
        img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        for cx, cy, rx, ry in ellipses:
            rx, ry = rx * cloud_scale, ry * cloud_scale
            for dx in (-s, 0, s):
                draw.ellipse((cx + dx - rx, cy - ry, cx + dx + rx, cy + ry), fill=fill)
        return _fill_transparent_rgb(_rgba(img), [c / 255.0 for c in fill[:3]])

    compact = layer([
        (0.18 * s, 0.28 * s + 0.010 * s, 0.095 * s, 0.030 * s),
        (0.18 * s - 0.048 * s, 0.28 * s - 0.004 * s, 0.042 * s, 0.028 * s),
        (0.18 * s + 0.012 * s, 0.28 * s - 0.016 * s, 0.046 * s, 0.032 * s),
        (0.18 * s + 0.055 * s, 0.28 * s - 0.002 * s, 0.036 * s, 0.026 * s),
    ])  # fmt: skip
    k = 0.78
    peanut = layer([
        (0.52 * s - 0.038 * s * k, 0.42 * s, 0.070 * s * k, 0.052 * s * k),
        (0.52 * s + 0.042 * s * k, 0.42 * s + 0.006 * s * k, 0.058 * s * k, 0.042 * s * k),
        (0.52 * s, 0.42 * s - 0.018 * s * k, 0.040 * s * k, 0.032 * s * k),
    ])  # fmt: skip
    train = layer([
        (0.84 * s, 0.34 * s + 0.010 * s, 0.17 * s, 0.032 * s),
        (0.84 * s - 0.112 * s, 0.34 * s - 0.002 * s, 0.042 * s, 0.030 * s),
        (0.84 * s - 0.038 * s, 0.34 * s - 0.018 * s, 0.050 * s, 0.038 * s),
        (0.84 * s + 0.042 * s, 0.34 * s - 0.010 * s, 0.044 * s, 0.032 * s),
        (0.84 * s + 0.118 * s, 0.34 * s + 0.004 * s, 0.038 * s, 0.026 * s),
    ])  # fmt: skip
    return torch.stack([compact, train, peanut], dim=0)


# The collision constants come from the cactus sprite at ``PHYSICS_SIZE``, as the release computes them:
# the dino and cactus collide when their x gap is under their half widths and ``dino_y`` is under ``CLEAR_Y``.
_cactus_ref = _make_cactus(PHYSICS_SIZE)
CACTUS_HALF_W = 0.45 * (_cactus_ref.shape[2] / float(PHYSICS_SIZE))
CLEAR_Y = max(0.25, (_cactus_ref.shape[1] / float(PHYSICS_SIZE) - 0.03) / JUMP_RANGE)


class Sprites(NamedTuple):
    dino: torch.Tensor
    cactus: torch.Tensor
    hearts: torch.Tensor
    clouds: torch.Tensor


@functools.cache
def _sprites(size, cloud_scale, device):
    return Sprites(
        _make_dino(size).to(device),
        _make_cactus(size).to(device),
        _make_heart_strips(size).to(device),
        _make_cloud_layers(size, cloud_scale).to(device),
    )


def _heart_count(hearts):
    return torch.round(hearts * N_HEARTS).long().clamp(0, N_HEARTS)


def _cactus_step(vel):
    """Leftward distance per step of a cactus speed in [0, 1]."""
    return CACTUS_SPEED_LO + vel * (CACTUS_SPEED_HI - CACTUS_SPEED_LO)


def _move_cactus(x, vel):
    """Position and speed of a cactus one step later; one that leaves on the left re-enters on the
    right at the next speed."""
    x = x - _cactus_step(vel)
    wrap = x < 0.0
    return (
        torch.where(wrap, torch.ones_like(x), x),
        torch.where(wrap, torch.remainder(vel + SPEED_STEP, 1.0), vel),
    )


def _blit(images, sprite, cx, feet_cy):
    """Alpha-composite ``sprite`` with its feet at ``(cx, feet_cy)``, one position per image."""
    n, _, h, w = images.shape
    sprite = sprite.to(device=images.device, dtype=images.dtype)
    _, sh, sw = sprite.shape
    px = (cx * w - sw * 0.5).round().long()
    py = (feet_cy * h - sh).round().long()
    # Keep each sprite's window inside the image, masking the clipped sprite pixels.
    wh, ww = min(sh, h), min(sw, w)
    ys = torch.arange(wh, device=images.device)
    xs = torch.arange(ww, device=images.device)
    y = py.clamp(0, h - wh)[:, None, None] + ys[None, :, None]
    x = px.clamp(0, w - ww)[:, None, None] + xs[None, None, :]
    sy, sx = y - py[:, None, None], x - px[:, None, None]
    valid = (sy >= 0) & (sy < sh) & (sx >= 0) & (sx < sw)
    patch = sprite[:, sy.clamp(0, sh - 1), sx.clamp(0, sw - 1)].permute(1, 2, 3, 0)
    a = patch[..., 3:4] * valid.unsqueeze(-1)
    b = torch.arange(n, device=images.device)[:, None, None]
    images[b, :, y, x] = patch[..., :3] * a + images[b, :, y, x] * (1.0 - a)
    return images


def _draw_hearts(images, strips, hearts):
    _, _, h, w = images.shape
    hud = strips[_heart_count(hearts)].to(device=images.device, dtype=images.dtype)
    _, _, sh, sw = hud.shape
    py, px = round(0.028 * h), w - round(0.03 * w) - sw
    patch = images[:, :, py : py + sh, px : px + sw]
    patch.copy_(hud[:, :3] * hud[:, 3:4] + patch * (1.0 - hud[:, 3:4]))
    return images


def _sky(tint, device, dtype):
    """Top, middle and horizon colours; tint 0.5 is the default palette."""
    t = tint.view(-1, 1).to(device=device, dtype=dtype)
    default = torch.tensor([SKY_TOP, SKY_MID, SKY_HORIZON], device=device, dtype=dtype)
    delta = torch.tensor(SKY_DELTA, device=device, dtype=dtype)
    palette = default.unsqueeze(0) + (2.0 * t.view(-1, 1, 1) - 1.0) * delta.unsqueeze(0)
    return palette.clamp(0.0, 1.0).unbind(dim=1)


def _cloud_layers(layers, scrolls, h, w, y_shift):
    """Scroll each cloud tile on its own. ``scrolls`` is ``(N, 3)``; returns rgb and alpha per layer."""
    n, k = scrolls.shape
    device, dtype = scrolls.device, scrolls.dtype
    layers = layers.to(device=device, dtype=dtype)
    tile_w = layers.shape[-1]
    ys = torch.linspace(-1.0 + 1.0 / h, 1.0 - 1.0 / h, h, device=device, dtype=dtype)
    xs = torch.linspace(-1.0 + 1.0 / w, 1.0 - 1.0 / w, w, device=device, dtype=dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    nk = n * k
    scroll = scrolls.T.reshape(nk, 1, 1)
    dy = (y_shift.repeat(k).reshape(nk, 1, 1) - 0.5) * 4.0 * CLOUD_Y_SHIFT
    sample_x = ((grid_x + 1.0) * 0.5 * w + scroll * tile_w + 0.5) * (1.0 / tile_w) * 2.0 - 1.0
    sample_x = torch.remainder(sample_x + 1.0, 2.0) - 1.0
    sample_y = grid_y.expand(nk, -1, -1) - dy
    # Stack each texture's frame grids along height to share the texture across the whole batch.
    grid = torch.stack([sample_x, sample_y], dim=-1).reshape(k, n * h, w, 2)
    premult = torch.cat([layers[:, :3] * layers[:, 3:4], layers[:, 3:4]], dim=1)
    sampled = F.grid_sample(
        premult, grid, mode="bilinear", padding_mode="border", align_corners=False
    )
    sampled = sampled.reshape(k, 4, n, h, w).permute(2, 0, 1, 3, 4)
    a = sampled[:, :, 3:4].clamp(0.0, 1.0)
    rgb = sampled[:, :, :3] / a.clamp(min=1e-6)
    return rgb, a


@register
class Dino(snv.Env):
    """The state is the release's 10 fields and the knobs' 4; see the module docstring.

    The velocities ``dino.vy`` and ``cactus.speed`` and the knob fields a knob does not draw are hidden
    State fields: ``get_state`` returns them and ``set_state`` restores them, and frames ignore them.
    """

    family = "toy"
    action_dim = 1
    action_low, action_high = 0.0, 1.0
    default_size = PHYSICS_SIZE

    def __init__(
        self,
        *args,
        decoy=False,
        ceiling=None,
        ceiling_levels=None,
        lamp=None,
        cloud_scale=1.0,
        **kwargs,
    ):
        if lamp not in (None, "coupled", "replay"):
            raise ValueError(f"lamp must be None, 'coupled' or 'replay', got {lamp!r}")
        if ceiling is not None:
            ceiling = tuple(float(v) for v in ceiling)
            if not CLEAR_Y < ceiling[0] <= ceiling[1] <= 1.0:
                raise ValueError(
                    f"ceiling heights must satisfy {CLEAR_Y:.3f} < low <= high <= 1, so that a "
                    f"well-timed jump still clears the cactus; got {ceiling}"
                )
        if ceiling_levels is not None:
            ceiling_levels = tuple(float(v) for v in ceiling_levels)
            if (
                ceiling is None
                or not ceiling_levels
                or not all(ceiling[0] <= v <= ceiling[1] for v in ceiling_levels)
            ):
                raise ValueError(
                    f"ceiling_levels {ceiling_levels} must lie within ceiling {ceiling}"
                )
        self.decoy, self.ceiling, self.lamp = bool(decoy), ceiling, lamp
        self.ceiling_levels = ceiling_levels
        self.cloud_scale = float(cloud_scale)
        on = {DECOY_X: self.decoy, CEILING: ceiling is not None, LAMP: lamp is not None}
        self._drawn = [c for c in range(len(FIELDS)) if c in DRAWN or on.get(c)]
        self._hidden_columns = [c for c in range(len(FIELDS)) if c not in self._drawn]
        self.state_dim = len(self._drawn)
        self.state_names = tuple(FIELDS[c][0] for c in self._drawn)
        self.state_layout = tuple((FIELDS[c][1], 1, i) for i, c in enumerate(self._drawn)) + tuple(
            (FIELDS[c][1], 1, None) for c in self._hidden_columns
        )
        super().__init__(*args, **kwargs)
        self._plain_style = self._style
        self._hidden = torch.zeros(self.B, len(self._hidden_columns), device=self.device)

    def make_variation_space(self):
        lattice = spaces.Box(0.0, 1.0, shape=(Backdrop.NODES**2,))
        return spaces.Dict({"backdrop": spaces.Dict({"lattice": lattice})})

    def _hidden_state(self):
        n = self._live_rows
        return {FIELDS[c][1]: self._hidden[:n, j] for j, c in enumerate(self._hidden_columns)}

    def _restore_state(self, state):
        self._set_render_state(self._pack_render_state(state))
        for j, c in enumerate(self._hidden_columns):
            self._hidden[: len(state), j] = state[FIELDS[c][1]].reshape(-1)

    def _gather(self):
        """The live full state as ``(B, 14)`` rows in column order."""
        rows = self._get_render_state()
        full = rows.new_empty(len(rows), len(FIELDS))
        full[:, self._drawn] = rows
        full[:, self._hidden_columns] = self._hidden[: len(rows)]
        return full

    def _scatter(self, full):
        self._get_render_state().copy_(full[:, self._drawn])
        self._hidden[: len(full)] = full[:, self._hidden_columns]

    def _start(self, n, rng):
        """``(n, 14)`` start rows, drawn as the release's ``generate_states`` does.

        Clouds, cactus and tint are drawn uniformly, the dino starts on the ground with all hearts, and
        64 steps of random jumps scatter them; a random one of those rows is the start, with hearts, cloud
        height and tint redrawn. The decoy and the ceiling are drawn after that, and the lamp starts off.
        """

        def uniform(low=0.0, high=1.0):
            return torch.from_numpy(rng.uniform(low, high, size=n)).float()

        warm = torch.zeros(n, len(FIELDS))
        for column in (CLOUD0, CACTUS_X, CACTUS_V, CLOUD_H, TINT, CLOUD1, CLOUD2):
            warm[:, column] = uniform()
        warm[:, DINO_VY], warm[:, HEARTS] = 0.5, 1.0
        warm[:, CEILING] = 2.0  # above any reachable height: the warm-up is the release's, uncapped
        jumps = torch.from_numpy(rng.integers(0, 2, size=(n, WARMUP_STEPS))).float()
        history = [warm]
        for i in range(WARMUP_STEPS - 1):
            history.append(self._advance(history[-1], jumps[:, i]))
        start = torch.stack(history, 1)[torch.arange(n), rng.integers(0, WARMUP_STEPS, size=n)]
        start[:, HEARTS] = (
            torch.from_numpy(rng.integers(1, N_HEARTS + 1, size=n)).float() / N_HEARTS
        )
        start[:, CLOUD_H], start[:, TINT] = uniform(), uniform()
        # The knobs' fields come last and are drawn whether or not a knob is on, so the other columns and
        # the stream of later resets are the same for every knob setting.
        decoy_x, decoy_v = uniform(), uniform()
        if self.ceiling_levels:
            levels = torch.tensor(self.ceiling_levels)
            ceiling = levels[(uniform() * len(levels)).long().clamp(max=len(levels) - 1)]
        else:
            ceiling = uniform(*(self.ceiling or (1.0, 1.0)))
        start[:, DECOY_X], start[:, DECOY_V] = (decoy_x, decoy_v) if self.decoy else (0.0, 0.0)
        start[:, CEILING] = ceiling  # 1 (no cap) when the ceiling is off
        start[:, LAMP] = 0.0  # no action precedes the first row
        return start

    def sample_states(self, batch, rng=None):
        rng = self.rng if rng is None else rng
        return self._start(batch, rng)[:, self._drawn].numpy()

    def reset(self, seed=None):
        self._require_state("reset")
        self._reseed(seed)
        self.draw_reset_values(seed)
        self._live_rows = self.B
        self._scatter(self._start(self.B, self.rng).to(self.device))
        return self.state

    def _step(self, actions):
        if self.lamp == "replay" and self.B < 2:
            raise ValueError(
                "the replayed lamp shows another environment's jump, so it needs num_envs >= 2"
            )
        jump = torch.as_tensor(actions, dtype=torch.float32, device=self.device)[:, 0]
        self._scatter(self._advance(self._gather(), jump))
        return self._step_result(self.get_state())

    def _advance(self, prev, jump):
        """One step of ``(n, 14)`` rows; the release's ``simulate`` loop body, knobs added.

        A row with no hearts left holds still, except for its lamp.
        """
        alive = _heart_count(prev[:, HEARTS]) > 0
        s = prev.clone()
        speeds = CLOUD_SCROLL * torch.tensor(CLOUD_SPEED_MULTS, device=s.device, dtype=s.dtype)
        for column, speed in zip(SCROLL_COLUMNS, speeds, strict=True):
            s[:, column] = (s[:, column] + speed) % 1.0

        y = s[:, DINO_Y] * APEX
        vy = (s[:, DINO_VY] - 0.5) * 2.0 * JUMP_SPEED
        on_ground = (y <= 1e-6) & (vy <= 1e-6)
        vy = torch.where(on_ground & (jump >= 0.5), torch.full_like(vy, JUMP_SPEED), vy)
        y = y + vy
        if self.ceiling is not None:
            cap = s[:, CEILING] * APEX
            hit_ceiling = y > cap
            y = torch.where(hit_ceiling, cap, y)
            vy = torch.where(hit_ceiling, torch.zeros_like(vy), vy)
        vy = vy - GRAVITY
        landed = y <= 0.0
        y = torch.where(landed, torch.zeros_like(y), y)
        vy = torch.where(landed, torch.zeros_like(vy), vy)
        s[:, DINO_Y] = y / APEX
        s[:, DINO_VY] = (0.5 + 0.5 * (vy / JUMP_SPEED)).clamp(0.0, 1.0)

        x, vel = _move_cactus(s[:, CACTUS_X], s[:, CACTUS_V])
        s[:, CACTUS_X], s[:, CACTUS_V] = x, vel

        if self.decoy:
            s[:, DECOY_X], s[:, DECOY_V] = _move_cactus(s[:, DECOY_X], s[:, DECOY_V])

        hit = ((x - DINO_X).abs() < CACTUS_HALF_W + DINO_HALF_W) & (s[:, DINO_Y] < CLEAR_Y)
        hearts = _heart_count(s[:, HEARTS]).to(dtype=s.dtype)
        fatal = hit & (hearts <= 1)
        recover = hit & ~fatal
        s[:, DINO_Y] = torch.where(recover, torch.zeros_like(s[:, DINO_Y]), s[:, DINO_Y])
        s[:, DINO_VY] = torch.where(recover, torch.full_like(s[:, DINO_VY], 0.5), s[:, DINO_VY])
        s[:, CACTUS_X] = torch.where(recover, torch.ones_like(x), s[:, CACTUS_X])
        s[:, CACTUS_V] = torch.where(
            recover, torch.remainder(s[:, CACTUS_V] + SPEED_STEP, 1.0), s[:, CACTUS_V]
        )
        hearts = torch.where(hit, hearts - 1.0, hearts).clamp(min=0.0)
        s[:, HEARTS] = hearts / float(N_HEARTS)

        s = torch.where(alive.unsqueeze(-1), s, prev)
        if self.lamp is not None:
            shown = jump if self.lamp == "coupled" else jump.roll(1)
            s[:, LAMP] = (shown >= 0.5).to(s.dtype)
        return s

    @torch.no_grad()
    def _render(
        self, states=None, size=None, supersample=None, variation=None, style=None, out=None
    ):
        """Frames ``(..., size, size, 3)`` uint8 of ``(..., state_dim)`` rows, at any ``size``."""
        lead = states.shape[:-1]
        rows = states.reshape(-1, self.state_dim)
        lattice = None
        # Without a variation, passed here or installed by set_variation, the sky stays plain.
        if variation is not None or style is not None or self._style is not self._plain_style:
            lattice = self.resolve_style(style, variation, batch=len(rows))["backdrop.lattice"]
        frames = self._draw(rows, size or self.size, lattice)
        frames = frames.permute(0, 2, 3, 1).mul(255).round().to(torch.uint8)
        frames = frames.reshape(*lead, *frames.shape[1:])
        if out is not None:
            return out.copy_(frames)
        return frames

    def _draw(self, rows, size, lattice=None):
        """The release's ``draw_states``: ``(n, 3, size, size)`` floats in [0, 1], knobs added."""
        col = {FIELDS[c][0]: rows[:, i] for i, c in enumerate(self._drawn)}
        n, device, dtype = len(rows), rows.device, rows.dtype
        h = w = size
        sprites = _sprites(size, self.cloud_scale, device)
        top, mid, bot = _sky(col["sky_tint"], device, dtype)
        t = torch.linspace(0.0, 1.0, h, device=device, dtype=dtype).view(1, 1, h, 1)
        u = t.pow(0.85)
        split = 0.48
        lo = (u * (1.0 / split)).clamp(0.0, 1.0)
        hi = ((u - split) / (1.0 - split)).clamp(0.0, 1.0)
        top, mid, bot = (c.view(n, 3, 1, 1) for c in (top, mid, bot))
        images = (top + (mid - top) * lo + (bot - mid) * hi).expand(n, 3, h, w).clone()
        if lattice is not None:
            nodes = lattice.to(dtype).view(n, 1, Backdrop.NODES, Backdrop.NODES)
            texture = F.interpolate(nodes, size=(h, w), mode="bicubic", align_corners=True)
            images = (images + BACKDROP_GAIN * texture.clamp(0.0, 1.0)).clamp(0.0, 1.0)
        scrolls = torch.stack([col[f"cloud{i}_scroll"] for i in range(3)], dim=1)
        rgb, a = _cloud_layers(sprites.clouds, scrolls, h, w, col["cloud_height"])
        for i in range(rgb.shape[1]):
            images = rgb[:, i] * a[:, i] + images * (1.0 - a[:, i])
        ground = torch.tensor(GROUND_COLOR, device=device, dtype=dtype).view(1, 3, 1, 1)
        images[:, :, round(GROUND_CY * h) : h, :] = ground
        ys = torch.arange(h, device=device)

        def full(value):
            return torch.full((n,), value, device=device, dtype=dtype)

        if "ceiling_height" in col:
            feet = GROUND_CY - col["ceiling_height"] * JUMP_RANGE
            bottom = (feet * h - sprites.dino.shape[1]).round().long().view(n, 1, 1)
            bar = (ys.view(1, h, 1) >= bottom - max(2, round(0.03 * h))) & (
                ys.view(1, h, 1) < bottom
            )
            color = torch.tensor(CEILING_COLOR, device=device, dtype=dtype).view(1, 3, 1, 1)
            images = torch.where(bar.unsqueeze(1), color, images)
        if "decoy_x" in col:
            rail = round(DECOY_FEET * h)
            images[:, :, rail : rail + max(1, round(0.018 * h)), :] = ground
            images = _blit(images, sprites.cactus, col["decoy_x"], full(DECOY_FEET))
        images = _blit(images, sprites.cactus, col["cactus_x"], full(GROUND_CY))
        feet = GROUND_CY - col["dino_y"] * JUMP_RANGE
        images = _blit(images, sprites.dino, full(DINO_X), feet)
        images = _draw_hearts(images, sprites.hearts, col["hearts"])
        if "lamp" in col:
            xs = torch.arange(h, device=device, dtype=dtype) + 0.5
            radius = max(2.0, 0.03 * h)
            disc = (xs.view(1, 1, h) - 0.07 * h).square() + (
                xs.view(1, h, 1) - 0.07 * h
            ).square() <= radius**2
            off = torch.tensor(LAMP_OFF, device=device, dtype=dtype).view(1, 3, 1, 1)
            on = torch.tensor(LAMP_ON, device=device, dtype=dtype).view(1, 3, 1, 1)
            lit = off + col["lamp"].view(n, 1, 1, 1) * (on - off)
            images = torch.where(disc.unsqueeze(1), lit, images)
        return images.clamp(0.0, 1.0)
