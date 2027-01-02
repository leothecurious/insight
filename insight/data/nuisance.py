"""Nuisance overlays: seeded axes of a dataset, drawn on each rendered frame, uint8 or float, except
``Backdrop``, which the renderer draws behind the scene.

``CornerSquare`` ports the corner tag of Enigma-Incorporated/The-Obsessed-Encoder@37819425
(``pixel_tag.py``). ``UniformNoise`` implements the uniform pixel noise described by Sobal et al. (2022,
arXiv 2211.10831, App. A.2). ``WoodBackground`` ports the released white-background wood distractor of
MotionJEPA (vivoTechResearch/motionjepa at d732c4f, ``wood_augmentation.py``). Their parameters are
pure functions of ``(seed, episode)`` or ``(seed, episode, step)``, so train, measure and eval draw the
same overlay for the same dataset row, independent of how rows are batched. The hash of the first two
is the counter-based ``lowbias32`` of stable-envs ``envs/miniworld/simulation/rng.py`` (torch version),
which is private to its family; the wood crop keeps the release's own uint64 arithmetic.
"""

import hashlib
from pathlib import Path

import torch
from torchvision.io import ImageReadMode, decode_image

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


class CornerSquare:
    """A square of ``size`` pixels in the top-left corner, in one colour per episode or per frame.

    ``vary`` is ``episode`` (the colour is constant within an episode, so it is predictable from the
    past) or ``frame`` (a new colour on every dataset row, which the past cannot predict).
    """

    def __init__(self, size, vary, seed):
        assert vary in ("episode", "frame"), vary
        self.size, self.vary, self.seed = size, vary, seed

    def colour(self, episode, step=None):
        """RGB uint8 colours of ``(..., 3)`` for the int tensors of dataset ids ``episode`` and ``step``."""
        step = step.long() if self.vary == "frame" else None
        rgb = [draw(self.seed, episode.long(), step, channel) >> 24 for channel in range(3)]
        return torch.stack(rgb, -1).to(torch.uint8)

    def __call__(self, frames, episode, step=None):
        """Stamp ``(..., H, W, 3)`` uint8 ``frames`` in place and return them."""
        frames[..., : self.size, : self.size, :] = self.colour(episode, step)[..., None, None, :]
        return frames


class MovingTag(CornerSquare):
    """An episode-coloured tag in two adjacent ground slots of a 112 px Dino frame."""

    def __init__(self, moving, seed):
        super().__init__(size=5, vary="episode", seed=seed)
        self.moving = moving

    def side(self, episode, step):
        """The episode's initial side, toggled on each absolute step when moving."""
        side = draw(self.seed, episode.long(), None, 3) & 1
        return (side + step.long()) % 2 if self.moving else side

    def __call__(self, frames, episode, step):
        if frames.shape[-3:-1] != (112, 112):
            raise ValueError("MovingTag requires 112x112 frames")
        side = self.side(episode, step)[..., None, None, None]
        colour = self.colour(episode)[..., None, None, :].to(frames.dtype)
        for i, start in enumerate((44, 49)):
            slot = frames[..., 106:111, start : start + 5, :]
            slot.copy_(torch.where(side == i, colour, slot))
        return frames


class GroundTexture:
    """Episode-specific Dino ground strip, fixed or shifted by absolute frame index."""

    def __init__(self, scrolling, seed):
        self.scrolling, self.seed = scrolling, seed

    def texture(self, episode):
        """Return episode-specific ``(..., 8, 112, 3)`` RGB bytes."""
        indices = torch.arange(8 * 112 * 3, device=episode.device)
        values = draw(self.seed, episode.long()[..., None], None, indices) >> 24
        return values.to(torch.uint8).reshape(*episode.shape, 8, 112, 3)

    def phase(self, episode, step):
        """Return the starting phase, advanced two pixels per absolute step when scrolling."""
        phase = draw(self.seed, episode.long(), None, 8 * 112 * 3) % 112
        return (phase + 2 * step.long()) % 112 if self.scrolling else phase

    def apply(self, frames, texture, phase):
        """Stamp a texture at a phase, independently supplied for paired comparisons."""
        if frames.shape[-3:-1] != (112, 112):
            raise ValueError("GroundTexture requires 112x112 frames")
        shape = (*frames.shape[:-3], 8, 112, 3)
        texture = texture.expand(shape)
        columns = (torch.arange(112, device=frames.device) - phase[..., None]) % 112
        columns = columns[..., None, :, None].expand(shape)
        frames[..., 104:112, :, :] = texture.gather(-2, columns).to(frames.dtype)
        return frames

    def __call__(self, frames, episode, step):
        return self.apply(frames, self.texture(episode), self.phase(episode, step))


class CameraBob:
    """Move the whole view up and down by ``amplitude`` pixels, as the gait of a walking robot moves its camera.

    The offset is ``amplitude * cos(2 pi (phase + rate * step))``, rounded to whole pixels, with ``rate`` in
    cycles per dataset row and the edge row repeated where the view leaves the frame. The phase is uniform and
    fixed per episode, since a camera is not synchronised with the gait. At ``rate`` 0 every episode holds one
    offset from the same distribution.
    """

    def __init__(self, amplitude, rate, seed):
        self.amplitude, self.rate, self.seed = amplitude, rate, seed

    def angle(self, episode, step):
        """Radians of the camera's cycle for the int tensors of dataset ids ``episode`` and ``step``."""
        phase = (draw(self.seed, episode.long(), None, 0) >> 8).double() / (1 << 24)
        return 2 * torch.pi * (phase + self.rate * step.long())

    def offset(self, episode, step):
        """Whole-pixel offsets for the int tensors of dataset ids ``episode`` and ``step``."""
        return (self.amplitude * torch.cos(self.angle(episode, step))).round().long()

    @staticmethod
    def shift(frames, offset, dim):
        """Show at index ``i`` of ``dim`` of ``(..., H, W, 3)`` ``frames`` what was at ``i + offset``."""
        size = frames.shape[dim]
        index = torch.arange(size, device=frames.device) + offset[..., None]
        index = index.clamp(0, size - 1)[..., None, None]
        if dim == -2:
            index = index.transpose(-2, -3)
        return frames.gather(dim, index.expand(frames.shape))

    def __call__(self, frames, episode, step):
        """Return the shifted ``(..., H, W, 3)`` frames."""
        return self.shift(frames, self.offset(episode, step), -3)


class CameraSway(CameraBob):
    """Move the whole view round a circle of radius ``amplitude`` pixels, with ``CameraBob``'s phase and rate.

    Each offset is the whole-pixel point of the disc of that radius nearest to the point on the circle, so
    no view moves farther than ``amplitude``. At ``rate`` 0 every episode holds one offset from the same
    distribution.
    """

    def offset(self, episode, step):
        """``(..., 2)`` whole-pixel ``(dx, dy)``: pixel ``(row, column)`` of a frame shows the scene at
        ``(row + dy, column + dx)``, so image coordinates are scene coordinates minus ``(dx, dy)``."""
        angle = self.angle(episode, step)
        circle = self.amplitude * torch.stack([torch.sin(angle), torch.cos(angle)], -1)
        side = torch.arange(-self.amplitude, self.amplitude + 1, device=angle.device)
        disc = torch.cartesian_prod(side, side)
        disc = disc[disc.square().sum(-1) <= self.amplitude**2]
        return disc[(circle[..., None, :] - disc).square().sum(-1).argmin(-1)]

    def __call__(self, frames, episode, step):
        dx, dy = self.offset(episode, step).unbind(-1)
        return self.shift(self.shift(frames, dy, -3), dx, -2)


class Backdrop:
    """A smooth random texture on Dino's sky, fixed per episode and drawn behind every scene element.

    It changes no finished frame: ``variation`` gives the values that ``Frames`` passes to ``env.render``,
    a ``NODES`` x ``NODES`` lattice of brightness in [0, 1) per row, which the renderer interpolates.
    """

    NODES = 9

    def __init__(self, seed):
        self.seed = seed

    def variation(self, episode):
        """The ``variation`` of ``env.render`` for the rows of the int tensor of dataset ids ``episode``."""
        # From draw 1: under a shared seed, draw 0 is the camera's phase.
        node = torch.arange(1, self.NODES**2 + 1, device=episode.device)
        bits = draw(self.seed, episode.long().reshape(-1, 1), None, node)
        return {"backdrop.lattice": (bits >> 8).float() / (1 << 24)}


class GroundLight:
    """One colour per episode on Dino's ground strip, held or swapped with its complement every frame.

    The colour is uniform in RGB and the starting side is random per episode, so a single frame has
    the same distribution whether the light blinks or not. No moving part of the scene enters the strip.
    """

    def __init__(self, blinking, seed):
        self.blinking, self.seed = blinking, seed

    def __call__(self, frames, episode, step):
        if frames.shape[-3:-1] != (112, 112):
            raise ValueError("GroundLight requires 112x112 frames")
        channels = torch.arange(3, device=episode.device)
        colour = draw(self.seed, episode.long()[..., None], None, channels) >> 24
        side = draw(self.seed, episode.long(), None, 3) & 1
        if self.blinking:
            side = (side + step.long()) % 2
        colour = torch.where(side[..., None].bool(), 255 - colour, colour)
        frames[..., 104:112, :, :] = colour[..., None, None, :].to(frames.dtype)
        return frames


class Tint:
    """One faint colour offset over the whole image per episode, held or flipped in sign every frame.

    Each episode draws a whole number of levels per channel, uniform from ``-levels`` to ``levels``, and a
    starting sign, so a single frame has the same distribution whether the tint flickers or not. Scene
    values are first limited to ``[levels, 255 - levels]``, which keeps the offset equal at every pixel.
    """

    def __init__(self, flicker, levels, seed):
        self.flicker, self.levels, self.seed = flicker, levels, seed

    def __call__(self, frames, episode, step):
        channels = torch.arange(3, device=episode.device)
        offset = draw(self.seed, episode.long()[..., None], None, channels)
        offset = offset % (2 * self.levels + 1) - self.levels
        side = draw(self.seed, episode.long(), None, 3) & 1
        if self.flicker:
            side = (side + step.long()) % 2
        offset = (offset * (1 - 2 * side)[..., None]).to(torch.int16)
        scene = frames.clamp(self.levels, 255 - self.levels)
        return (scene + offset[..., None, None, :]).to(frames.dtype)


class UniformNoise:
    """Blend uniform noise into every frame: ``(o + alpha * 255 * Z) / (1 + alpha)`` with Z in [0, 1).

    Z is drawn per pixel and shared by the three channels. ``vary`` is ``episode`` (one pattern per
    episode, so it is predictable from the past) or ``frame`` (a new pattern on every dataset row).
    Dividing by ``1 + alpha`` keeps a uint8 frame in range at the paper's signal-to-noise ratio. A float
    frame has no range to keep and gets ``o + alpha * 255 * Z``, as in the authors' code
    (vladisai/JEPA_SSL_NeurIPS_2022 at 03eb1730, ``data/single.py``).
    """

    def __init__(self, alpha, vary="frame", seed=0):
        assert vary in ("episode", "frame"), vary
        self.alpha, self.vary, self.seed = alpha, vary, seed

    def pattern(self, episode, step, height, width):
        """Z of ``(..., H, W)`` for the int tensors of dataset ids ``episode`` and ``step``."""
        pixel = torch.arange(height * width, device=episode.device)
        step = step.long()[..., None] if self.vary == "frame" else None
        bits = draw(self.seed, episode.long()[..., None], step, pixel)
        return (bits >> 8).float().div_(1 << 24).reshape(*episode.shape, height, width)

    def __call__(self, frames, episode, step=None):
        """Return ``(B, T, H, W, 3)`` uint8 or float ``frames`` with the noise."""
        z = self.pattern(episode, step, *frames.shape[-3:-1])
        noisy = frames.float() + self.alpha * 255 * z[..., None]
        if frames.is_floating_point():
            return noisy
        return (noisy / (1 + self.alpha)).round().to(torch.uint8)


def _load_texture(path, sha256):
    """The texture as a uint8 ``(H, W, 3)`` tensor, checked against ``sha256`` when given."""
    if path is None:
        raise FileNotFoundError(
            "paths.wood_texture is null; set it in configs/local/local.yaml to the released "
            "assets/wood_texture.png"
        )
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"wood texture not found at {path}; set paths.wood_texture in configs/local/local.yaml "
            "to the released assets/wood_texture.png"
        )
    data = path.read_bytes()
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"wood texture {path} does not match sha256 {sha256}")
    rgb = decode_image(torch.frombuffer(bytearray(data), dtype=torch.uint8), mode=ImageReadMode.RGB)
    return rgb.permute(1, 2, 0)


class WoodBackground:
    """Replace the white background of every frame with a wood crop fixed per episode.

    A pixel becomes wood when all three of its channels are at or above ``threshold`` in the 0-255
    units of the frame and every other pixel stays as it is, as in the release. The crop of an
    episode is the release's uint64 arithmetic on ``(episode, seed)``, constant within an episode,
    so a recorded row renders the same every time and an episode shares one crop with its goal
    frame. ``step`` belongs to the overlay contract but the crop never varies with it. Wood must come
    before other overlays: the mask reads the frames as they arrive, and an overlay drawn earlier that
    darkens white pixels would hide them from the wood.

    The texture is a photograph the release ships without a licence of its own, so it is not
    redistributed here: ``texture`` names a local copy (``paths.wood_texture``) and ``sha256``
    verifies it at load.
    """

    def __init__(self, texture, seed, threshold=245, sha256=None):
        self.texture = _load_texture(texture, sha256)
        self.seed, self.threshold = int(seed), threshold

    def crop_coordinates(self, episode, height, width):
        """Top-left ``(x, y)`` of the crop of every id of ``episode``, as flat int64 tensors.

        The release's uint64 wrap of ``ids * a + seed * b + c`` over the crop span, so the same
        ``(episode, seed, size)`` always picks the same corner of the texture.
        """
        tex_h, tex_w = self.texture.shape[:2]
        if tex_h < height or tex_w < width:
            raise ValueError(f"wood texture must be at least {height}x{width}, got {tex_h}x{tex_w}")
        ids = episode.detach().cpu().reshape(-1).tolist()
        xs = [
            (e * 1103515245 + self.seed * 12345 + 1013904223) % 2**64 % (tex_w - width + 1)
            for e in ids
        ]
        ys = [
            (e * 214013 + self.seed * 2531011 + 1376312589) % 2**64 % (tex_h - height + 1)
            for e in ids
        ]
        return torch.tensor(xs), torch.tensor(ys)

    def crops(self, episode, height, width):
        """The uint8 crop ``(N, H, W, 3)`` of the ``N`` ids of ``episode``, flattened."""
        xs, ys = self.crop_coordinates(episode, height, width)
        rows = ys[:, None] + torch.arange(height)
        cols = xs[:, None] + torch.arange(width)
        return self.texture[rows[:, :, None], cols[:, None, :]]

    def __call__(self, frames, episode, step=None):
        """Return ``(B, T, H, W, 3)`` uint8 or float ``frames`` with the wood background."""
        height, width = frames.shape[-3:-1]
        crops = self.crops(episode, height, width)
        crops = (
            crops.view(*episode.shape, height, width, 3) if episode.ndim == 2 else crops[:, None]
        )
        mask = (frames >= self.threshold).all(-1)[..., None]
        return torch.where(mask, crops.to(frames), frames)


class DelayedGround:
    """Eight binary RGB panels, each followed by its previous colour."""

    def __init__(self, seed, independent_target=False):
        self.seed = seed
        self.independent_target = independent_target

    def __call__(self, frames, episode, step):
        if frames.shape[-3:-1] != (112, 112):
            raise ValueError("DelayedGround requires 112x112 frames")
        panel = torch.arange(8, device=episode.device)[..., None]
        channel = torch.arange(3, device=episode.device)
        index = panel * 3 + channel
        episode, step = episode.long()[..., None, None], step.long()[..., None, None]
        left = (draw(self.seed, episode, step, index) & 1) * 255
        right = (
            draw(
                self.seed,
                episode,
                step if self.independent_target else step - 1,
                index + (24 if self.independent_target else 0),
            )
            & 1
        ) * 255
        strip = torch.stack((left, right), dim=-2).repeat_interleave(7, dim=-2)
        strip = strip.reshape(*frames.shape[:-3], 112, 3)
        frames[..., 104:112, :, :] = strip[..., None, :, :].to(frames.dtype)
        return frames
