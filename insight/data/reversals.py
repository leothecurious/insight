"""A deterministic bank of Dino histories that test whether a model knows when a jump works, and which jump is safe.

Every history is three frames and two executed actions; candidate schedules of 0/1 actions follow the last frame.

**Decision sections** (``decision_free`` without a ceiling, ``decision_capped`` under one fixed ceiling). A family is
four worlds, two cactus positions in the last frame crossed with two speeds, that share the dino, the commands, the
background and two candidate schedules of equal press count and equal last press. Kinds of family:

- ``crossed``: the safe schedule flips along each factor with the other held fixed, so neither the last frame, nor the
  speed alone, nor the commands give it.
- ``unchanged``: the same two schedules, safe schedule the same in all four worlds. Each crossed family brings two, one
  won by each schedule.
- ``no_effect``: the crossed histories with two schedules that differ in a press the dino ignores.
- ``stress``: crossed at the drawn motion, but another position or speed that draws the same frames changes an outcome.

A branch is settled when the dino has lost a heart or the cactus has passed it; ``settled`` is the step by which all
eight branches of a family are, and ``endpoint``, the step the risks are read at, is the later of that and the last
scheduled press, so that both candidates have shown all their presses. A family is kept only if no branch meets another
hazard by then, a hit costs one heart, the candidates differ and agree in press count and last press up to the endpoint,
and the hearts lost at the endpoint are the same under every motion on a grid that draws the same frames (and, under a
ceiling, at every bar height that draws the same frame). A frame shows the cactus only to the pixel, so the three frames
admit a polygon of (position, speed) pairs. All but the stress families have the same outcomes over the whole polygon.

**Press sections** (``press_capped``, ``press_free``). A case presses once more or not, on top of commands shared by all
its worlds, and reads the dino's height at that step. Under a ceiling its four worlds are two runner states of the last
frame crossed with a low and a high bar, and the decisive press acts under one bar of each state and not under the other:
the low-minus-high interaction has the opposite sign in the two states. ``ignored`` and ``landed`` controls, each with
presses of its own, act in no world or in all. Without a ceiling there is one world and no decisive press.
``observable`` marks cases whose effects are the same at every bar height that draws the same frame. Each case also
stores the true history that ends just before the press.

A ``template`` is the timing of a family: the dino's state in the last frame with the steps at which the cactus of each
of the four worlds, as it really moves, overlaps the dino (decision), or the commands of the fork (press: context
commands, presses before the compared step, that step). It decides the split, and a crossed family's controls are drawn
on its side, so the development and evaluation splits share no template. Single worlds do recur across them. The commands
of the replayed lamp come from a stream of their own per family, independent of the family's commands.

The simulator is called through ``Dino._advance`` on ``(n, 14)`` rows, the step the environment itself runs.
"""

import hashlib
import itertools
import json
from collections import Counter

import numpy as np
import stable_envs as snv
import torch

from insight.envs import dino as d

KINDS = ("crossed", "unchanged", "no_effect", "stress")
STRATA = ("decisive", "ignored", "landed")
SPLITS = ("development", "evaluation")
SIZE = d.PHYSICS_SIZE
LOWEST = d.CLEAR_Y + 0.001  # bottom of the ceiling range of ``environment``
CEILING = 0.95  # height of the decision_capped section
LOW, HIGH = (0.80, 0.86), (0.95, 0.995)  # ceilings of the press_capped section
REACH = (d.CACTUS_HALF_W + d.DINO_HALF_W) * SIZE
SPEEDS = np.array([d.CACTUS_SPEED_LO, d.CACTUS_SPEED_HI]) * SIZE  # px per step
CACTUS_PX = round(d.CACTUS_HALF_W / 0.45 * SIZE)  # sprite width
MAX_PRESSES = 3
MAX_PREFIX = 4  # presses before the compared step of a signed fork
FORK_LAST = 14  # latest compared step
ACTS = d.JUMP_SPEED / d.APEX  # height a launch adds in its first step, as a share of the apex


def environment(capped):
    """The environment whose step and renderer a section uses; without a ceiling its physics has no cap at all."""
    return snv.make(
        "Dino", num_envs=1, device="cpu", **({"ceiling": (LOWEST, 1.0)} if capped else {})
    )


def simulate(env, rows, actions):
    """Step ``(n, 14)`` rows with ``(n, T)`` actions. Returns the rows after each step ``(n, T, 14)``."""
    out = []
    for t in range(actions.shape[1]):
        rows = env._advance(rows, actions[:, t].float())
        out.append(rows)
    return torch.stack(out, 1)


def context(env, rows, actions):
    """The three context rows ``(n, 3, 14)`` of a start under two executed actions ``(n, 2)``."""
    return torch.cat([rows[:, None], simulate(env, rows, actions)], 1)


def hearts_of(rows):
    return d._heart_count(rows[..., d.HEARTS])


def draw(env, rows):
    """The ``(n, 3, 112, 112)`` uint8 frames of ``(n, 14)`` rows."""
    return env._draw(rows[:, env._drawn], SIZE).mul(255).round().to(torch.uint8)


def plans(presses, horizon):
    """0/1 schedules ``(n, horizon)`` from tuples of 1-based press steps."""
    out = torch.zeros(len(presses), horizon, dtype=torch.uint8)
    for row, steps in zip(out, presses, strict=True):
        row[[s - 1 for s in steps]] = 1
    return out


def _admissible(d1, d2):
    """Points (offset of the last position from its column, speed) that move the drawn cactus by ``d1`` then ``d2`` px,
    and the corners of their polygon, where the position at any step is extreme."""
    lines = [(1, k, at + s) for k, at in ((0, 0), (1, d2), (2, d1 + d2)) for s in (-0.5, 0.5)]
    lines += [(0, 1, v) for v in SPEEDS]
    corners = [
        np.linalg.solve([a[:2], b[:2]], [a[2], b[2]])
        for a, b in itertools.combinations(lines, 2)
        if a[0] * b[1] != a[1] * b[0]
    ]
    grid = itertools.product(np.linspace(-0.5, 0.5, 41), np.linspace(*SPEEDS, 247))

    def inside(points, slack):
        e, v = np.array(points).reshape(-1, 2).T
        ok = (v >= SPEEDS[0] - 1e-9) & (v <= SPEEDS[1] + 1e-9)
        for k, at in ((0, 0), (1, d2), (2, d1 + d2)):
            ok &= np.abs(e + k * v - at) <= 0.5 + slack
        return np.stack([e, v], 1)[ok]

    return inside(list(grid), -0.01), inside(corners, 1e-9)


class Cactus:
    """Every drawable cactus history: its columns in three frames, and when it can overlap the dino afterwards."""

    def __init__(self, horizon):
        self.steps = np.arange(1, horizon + 1)
        self.bits = (1 << np.arange(horizon)).astype(np.int64)
        shapes = {}
        for d1, d2 in itertools.product(range(2, 11), repeat=2):
            points, corners = _admissible(d1, d2)
            if len(points):
                shapes[d1, d2] = points, np.concatenate([points, corners])
        order = sorted(shapes, key=lambda s: shapes[s][0][:, 1].mean())
        self.points = [shapes[s][0] for s in order]
        rows, masks, centre, arrival, settled = [], [], [], [], []
        dino = d.DINO_X * SIZE
        for i, s in enumerate(order):
            mean = self.points[i].mean(0)[None]
            for column in range(SIZE - CACTUS_PX + 1 - sum(s)):
                at = column + CACTUS_PX / 2 - dino
                if at - 0.5 <= REACH:
                    continue
                for where, out in ((shapes[s][1], masks), (mean, centre)):
                    x = at + where[:, :1] - self.steps * where[:, 1:]
                    out.append(np.unique(((np.abs(x) < REACH) * self.bits).sum(1)))
                    if out is masks:
                        settled.append((x[:, -1] < -REACH).all())
                rows.append((i, column))
                arrival.append(round((at + mean[0, 0]) / mean[0, 1]))
        self.shape, self.column = np.array(rows).T
        self.masks, self.centre = masks, centre
        self.arrival, self.settled = np.array(arrival), np.array(settled)
        self.index = np.full((len(order), SIZE), -1)
        self.index[self.shape, self.column] = np.arange(len(rows))

    def outcomes(self, clear, known=False):
        """Whether each schedule surely passes, and surely hits, ``(schedule, history)``. ``clear`` are bit masks of the
        steps at which a schedule holds the dino high enough. ``known`` takes one motion per history."""
        masks = self.centre if known else self.masks
        flat, cuts = np.concatenate(masks), np.cumsum([0] + [len(m) for m in masks[:-1]])
        unique, inverse = np.unique(clear, return_inverse=True)
        low = np.stack([(flat & ~c) != 0 for c in unique])
        hit = np.logical_and.reduceat(low, cuts, axis=1) & self.settled
        safe = ~np.logical_or.reduceat(low, cuts, axis=1) & self.settled
        return safe[inverse], hit[inverse]


def _dino_contexts():
    """Last-frame dino states reachable without a ceiling, each with its starts ``(y, vy, actions, highest y)``."""
    env = environment(False)
    ground = torch.zeros(1, len(d.FIELDS))
    ground[:, d.DINO_VY], ground[:, d.HEARTS], ground[:, d.CACTUS_X] = 0.5, 1.0, 1.0
    flight = context(env, ground, plans([(1,)], 8))[0]
    out = {}
    for start in flight:
        for actions in itertools.product((0, 1), repeat=2):
            row = ground.clone()
            row[0, [d.DINO_Y, d.DINO_VY]] = start[[d.DINO_Y, d.DINO_VY]]
            seen = context(env, row, torch.tensor([actions]))[0, :, [d.DINO_Y, d.DINO_VY]]
            key = tuple(round(float(v), 3) for v in seen[-1])
            out.setdefault(key, []).append(
                (
                    float(row[0, d.DINO_Y]),
                    float(row[0, d.DINO_VY]),
                    actions,
                    float(seen[:, 0].max()),
                )
            )
    return dict(sorted(out.items()))


def _far(env, state, schedules, ceiling):
    """Rows after each step from a dino state with no cactus in reach, ``(n, T, 14)``."""
    row = torch.zeros(len(schedules), len(d.FIELDS))
    row[:, d.DINO_Y], row[:, d.DINO_VY] = state
    row[:, d.HEARTS], row[:, d.CACTUS_X], row[:, d.CEILING] = 1.0, 1.0, ceiling
    return simulate(env, row, schedules)


def _cross(cactus, safe, hit, member):
    """History ids ``(n, 4)`` of crossed worlds: columns p < q by two speeds. One schedule of a group is safe at (p,
    slow) and (q, fast) only, another at the other two only. ``member`` is (schedule, group)."""
    found = []
    for a, b in itertools.combinations(range(len(cactus.index)), 2):
        columns = np.flatnonzero((cactus.index[a] >= 0) & (cactus.index[b] >= 0))
        i, j = cactus.index[a, columns], cactus.index[b, columns]
        first, second = safe[:, i] & hit[:, j], hit[:, i] & safe[:, j]
        for p in np.flatnonzero(first.any(0) & second.any(0)):
            one = member.T @ (first[:, [p]] & second[:, p + 1 :]).astype(np.float32)
            two = member.T @ (second[:, [p]] & first[:, p + 1 :]).astype(np.float32)
            for q in p + 1 + np.flatnonzero((one * two).sum(0)):
                found.append((i[p], j[p], i[q], j[q]))
    return np.array(found, dtype=np.int64).reshape(-1, 4)


def _split(template):
    """A template's split, 0 development (a third) or 1 evaluation, the same in every section and for every bank seed."""
    return int(hashlib.sha256(repr(template).encode()).digest()[0] >= 256 / 3)


def _timing(state, last, horizon):
    """The template of a family with dino ``state`` and last-frame rows ``(4, 14)``. The cactus moves by the simulator's
    own arithmetic, in single precision."""
    x, step, meets = last[:, d.CACTUS_X], d._cactus_step(last[:, d.CACTUS_V]), []
    for _ in range(horizon):
        x = x - step
        meets.append((x - d.DINO_X).abs() < d.CACTUS_HALF_W + d.DINO_HALF_W)
    meets = torch.stack(meets, 1)
    return (state, *(tuple((world.nonzero()[:, 0] + 1).tolist()) for world in meets))


def _background(env, rng):
    """A natural start row with 2 hearts or more, for its sky and clouds."""
    row = env._start(1, rng)
    row[:, d.HEARTS] = int(rng.integers(2, d.N_HEARTS + 1)) / d.N_HEARTS
    return row


def _starts(background, dino, x, speed, ceiling):
    """One start row per (cactus x after two steps, speed) in px, all on one background."""
    row = background.repeat(len(x), 1)
    row[:, d.DINO_Y], row[:, d.DINO_VY] = dino[:2]
    row[:, d.CACTUS_X] = torch.as_tensor((x + 2 * speed) / SIZE)
    row[:, d.CACTUS_V] = torch.as_tensor((speed - SPEEDS[0]) / (SPEEDS[1] - SPEEDS[0]))
    row[:, d.CEILING] = torch.as_tensor(ceiling)
    return row


def _place(cactus, rng, ids, central=False):
    """Positions and speeds in px of four worlds ``(p, slow), (p, fast), (q, slow), (q, fast)``: one offset and two speeds."""
    slow, fast = (cactus.points[cactus.shape[k]] for k in ids[:2])
    if central:
        (e1, v1), (e2, v2) = slow.mean(0), fast.mean(0)
        return cactus.column[ids] + CACTUS_PX / 2 + np.array([e1, e2] * 2), np.array([v1, v2] * 2)
    offset = rng.choice(np.intersect1d(slow[:, 0], fast[:, 0]))
    v = [rng.choice(s[s[:, 0] == offset, 1]) for s in (slow, fast)]
    return cactus.column[ids] + CACTUS_PX / 2 + offset, np.array(v * 2)


MOTIONS = (
    torch.cartesian_prod(torch.linspace(-0.95, 0.95, 81), torch.linspace(-0.95, 0.95, 81)) / SIZE
)


def _alike(env, ctx, own, heights):
    """Last-frame rows ``(m, 14)`` and their world, one per motion of the grid ``MOTIONS`` (offset, speed) that draws the
    same cactus columns in the three context frames of a world; with a ceiling, at a bar height that draws the same frame."""

    def column(x):
        return torch.round(x * SIZE - CACTUS_PX / 2)

    rows, world = [], []
    for w, frames in enumerate(ctx):
        x = frames[0, d.CACTUS_X] + MOTIONS[:, 0]
        v = d._cactus_step(frames[0, d.CACTUS_V]) + MOTIONS[:, 1]
        ok = (v >= d.CACTUS_SPEED_LO) & (v <= d.CACTUS_SPEED_HI) & (x > 0) & (x <= 1)
        start = frames[:1].repeat(int(ok.sum()), 1)
        start[:, d.CACTUS_X] = x[ok]
        start[:, d.CACTUS_V] = (v[ok] - d.CACTUS_SPEED_LO) / (d.CACTUS_SPEED_HI - d.CACTUS_SPEED_LO)
        if heights is not None:
            start[:, d.CEILING] = heights[torch.arange(len(start)) % len(heights)]
        moved = context(env, start, own.expand(len(start), -1))
        keep = (column(moved[..., d.CACTUS_X]) == column(frames[:, d.CACTUS_X])).all(1)
        rows.append(moved[keep][:, -1])
        world += [w] * int(keep.sum())
    return torch.cat(rows), torch.tensor(world)


def _first(flag):
    """1-based step of the first ``True`` along the last axis, 0 where there is none."""
    return torch.where(flag.any(-1), flag.float().argmax(-1) + 1, 0)


def branches(env, last, schedules):
    """Step of the hit by the first cactus, step at which it has passed, and the rows after each step, of ``(n, 14)``
    rows under ``(n, T)`` actions; 0 where there is none. A hit also sends the cactus back to the right edge."""
    rows = simulate(env, last, schedules)
    x = torch.cat([last[:, None, d.CACTUS_X], rows[..., d.CACTUS_X]], 1)
    # A fast cactus can wrap to the right edge without a step to the left of the dino.
    past = (x[:, 1:] < d.DINO_X - REACH / SIZE) | (x[:, 1:] > x[:, :-1])
    hit, past = _first(hearts_of(rows) < hearts_of(last)[:, None]), _first(past)
    return torch.where((past > 0) & (hit > past), 0, hit), past, rows


def _same(cactus, rng, wins):
    """Four worlds (two columns, two speeds) inside the history mask ``wins``, or None."""
    table = (cactus.index >= 0) & wins[cactus.index]
    common = np.triu(table.astype(int) @ table.T, 1) >= 2
    if not common.any():
        return None
    a, b = rng.choice(np.argwhere(common))
    p, q = np.sort(rng.choice(np.flatnonzero(table[a] & table[b]), 2, replace=False))
    return np.array(
        [cactus.index[a, p], cactus.index[b, p], cactus.index[a, q], cactus.index[b, q]]
    )


def _decisions(seed, capped, horizon, per_template, stress):
    """The arrays of a decision section and its counts."""
    env, ceiling = environment(capped), CEILING if capped else 1.0
    heights = same_frame_heights(env, ceiling)[::8] if capped else None
    rng = np.random.default_rng([seed, int(capped)])
    cactus = Cactus(horizon)
    presses = [
        s
        for n in range(1, MAX_PRESSES + 1)
        for s in itertools.combinations(range(1, horizon + 1), n)
    ]
    schedules = plans(presses, horizon)
    group = np.unique([(len(s), s[-1]) for s in presses], axis=0, return_inverse=True)[1].ravel()
    member = np.eye(group.max() + 1, dtype=np.float32)[group]
    items = []
    counts = Counter(histories=len(cactus.shape), histories_settled=int(cactus.settled.sum()))
    pools = {"crossed": {}, "stress": {}}
    tables, contexts = {}, _dino_contexts()
    for state, starts in contexts.items():
        contexts[state] = starts = [s for s in starts if not capped or s[3] < ceiling]
        if not starts:
            continue
        y = _far(env, starts_last(env, starts[0]), schedules, ceiling)[..., d.DINO_Y].numpy()
        clear = y >= d.CLEAR_Y
        mask = (clear * cactus.bits).sum(1)
        # Schedules of three presses, equal but for the middle one, that move the dino alike.
        alike = {}
        for k, s in enumerate(presses):
            if len(s) == 3:
                alike.setdefault((s[0], s[2], y[k].tobytes()), []).append(k)
        alike = [same for same in alike.values() if len(same) > 1]
        tables[state] = clear, alike, *cactus.outcomes(mask), *cactus.outcomes(mask, known=True)
        observable = _cross(cactus, *tables[state][2:4], member)
        seen = set(map(tuple, observable))
        # Every crossed history at its central motion; what the observability check removes is the stress pool.
        central = _cross(cactus, *tables[state][4:6], member) if stress else observable
        for kind, quads in (
            ("crossed", observable),
            ("stress", [q for q in central if tuple(q) not in seen]),
        ):
            counts[kind] += len(quads)
            for quad in quads:
                pools[kind].setdefault((state, *cactus.arrival[quad].tolist()), []).append(quad)
    counts["arrivals"], counts["stress_arrivals"] = map(len, pools.values())

    def worlds_of(background, dino, at):
        """The context rows ``(4, 3, 14)`` of four worlds at positions and speeds ``at``."""
        a = torch.tensor([dino[2]]).expand(4, -1)
        return context(env, _starts(background, dino, *at, ceiling), a)

    def control_worlds(state, wins, side, background, dino):
        """Worlds in which one schedule always wins, drawn until their timing is on ``side``; None if none is found."""
        for _ in range(50):
            ids = _same(cactus, rng, wins)
            if ids is None:
                return None
            ctx = worlds_of(background, dino, _place(cactus, rng, ids))
            if _split(_timing(state, ctx[:, -1], horizon)) == side:
                return ctx
        return None

    def item(kind, family, state, dino, ctx, pair, control=-1):
        """One simulated family read at its endpoint, or None, with its cause counted: a branch meets another hazard before
        the endpoint, loses other than the heart a hit costs, loses a different count under a motion that draws the same
        frames (``stress`` families depend on the motion), or the schedules differ in count, last press or content."""
        template = _timing(state, ctx[:, -1], horizon)
        order = list(pair)[:: rng.choice([1, -1])]
        plan = schedules[order]
        hit, past, rows = branches(env, ctx[:, -1].repeat_interleave(2, 0), plan.repeat(4, 1))
        hit, past, rows = (v.unflatten(0, (4, 2)) for v in (hit, past, rows))
        assert (past > 0).all()
        settled, steps = int(past.max()), torch.arange(1, horizon + 1)
        endpoint = max(settled, int((plan * steps).max()))
        scored = steps <= endpoint
        x = rows[..., d.CACTUS_X]
        # The dino's horizontal band is entered again after the first cactus has passed or hit.
        again = ((x - d.DINO_X).abs() < REACH / SIZE) & (steps > past[..., None]) & scored
        lost = hearts_of(ctx[:, -1])[:, None, None] - hearts_of(rows[:, :, endpoint - 1])
        prefix = (plan * scored).int()
        causes = {
            "hazard": bool(again.any()),
            "hearts": bool((lost != (hit > 0).int()).any()),
            "count": int(prefix[0].sum()) != int(prefix[1].sum()),
            "last": int((prefix[0] * steps).max()) != int((prefix[1] * steps).max()),
            "identical": bool((prefix[0] == prefix[1]).all()),
        }
        if kind != "stress" and not any(causes.values()):
            rows_alike, world = _alike(env, ctx, torch.tensor(dino[2]), heights)
            final = simulate(
                env, rows_alike.repeat_interleave(2, 0), plan.repeat(len(rows_alike), 1)
            )
            gone = hearts_of(rows_alike).repeat_interleave(2) - hearts_of(final[:, endpoint - 1])
            causes["motion"] = bool((gone.reshape(-1, 2) != (hit > 0).int()[world]).any())
        for cause, failed in causes.items():
            counts[f"rejected_{kind}_{cause}"] += failed
        if any(causes.values()):
            return None
        return {
            "kind": KINDS.index(kind), "family": family, "template": repr(template), "split": _split(template),
            "control": control, "ctx": ctx.numpy(), "ctx_actions": np.array(dino[2], np.uint8),
            "schedules": plan.numpy(), "first_hit": hit.numpy().astype(np.int8), "settled": settled, "endpoint": endpoint,
            "clear": tables[state][0][order], "end": rows[:, :, endpoint - 1].numpy(), "dino_y": rows[..., d.DINO_Y].numpy(),
            "donor": donor(seed, family, horizon),
        }  # fmt: skip

    def winners(family):
        """The slot of the safe schedule in each world."""
        lost = family["first_hit"] > 0
        assert (lost.sum(1) == 1).all()
        return lost.argmin(1)

    def pairs(quad, safe, hit):
        """Schedule pairs of one group, the first safe in worlds 0 and 3 only and the second in 1 and 2 only."""
        one = safe[:, quad[0]] & hit[:, quad[1]] & hit[:, quad[2]] & safe[:, quad[3]]
        two = hit[:, quad[0]] & safe[:, quad[1]] & safe[:, quad[2]] & hit[:, quad[3]]
        shared = np.flatnonzero((member.T @ one) * (member.T @ two))
        while True:
            g = rng.choice(shared)
            yield (
                rng.choice(np.flatnonzero(one & (group == g))),
                rng.choice(np.flatnonzero(two & (group == g))),
            )

    family = 10**6 * int(capped)
    for kind, pool in pools.items():
        keys = list(pool)
        if kind == "stress":
            keys = [keys[i] for i in rng.permutation(len(keys))[:stress]]
        for key in keys:
            _, alike, *both = tables[key[0]]
            safe, hit = both[:2] if kind == "crossed" else both[2:]
            kept = 0
            for i in rng.permutation(len(pool[key])):
                if kept == (per_template if kind == "crossed" else 1):
                    break
                quad, starts = pool[key][i], contexts[key[0]]
                dino = starts[rng.integers(len(starts))]
                background = _background(env, np.random.default_rng([seed, family, 2]))
                ctx = worlds_of(
                    background, dino, _place(cactus, rng, quad, central=kind == "stress")
                )
                side = _split(_timing(key[0], ctx[:, -1], horizon))
                for _, (a, b) in zip(range(30), pairs(quad, safe, hit), strict=False):
                    same = [] if kind == "stress" else [control_worlds(key[0], safe[u] & hit[v], side, background, dino) for u, v in ((a, b), (b, a))]  # fmt: skip
                    if any(worlds is None for worlds in same):
                        continue
                    group_of = [item(kind, family, key[0], dino, ctx, (a, b))] + [
                        item("unchanged", family, key[0], dino, worlds, (a, b), winner)
                        for winner, worlds in enumerate(same)
                    ]
                    if all(group_of):
                        break
                else:
                    counts[f"{kind}_dropped"] += 1
                    continue
                best = winners(group_of[0])
                assert (best == best[0] ^ np.array([0, 1, 1, 0])).all()
                assert all(len(set(winners(control))) == 1 for control in group_of[1:])
                items.extend(group_of)
                decided = (safe | hit)[:, quad].all(1)
                for i in rng.permutation(len(alike)) if kind == "crossed" else ():
                    if not decided[alike[i][0]]:
                        continue
                    two = rng.choice(alike[i], 2, replace=False)
                    control = item("no_effect", family, key[0], dino, ctx, two)
                    if control and (control["dino_y"][:, 0] == control["dino_y"][:, 1]).all():
                        items.append(control)
                        break
                family, kept = family + 1, kept + 1
    return _stack(items), dict(counts)


def starts_last(env, start):
    """Last-frame dino ``(y, vy)`` of a ``_dino_contexts`` start."""
    row = torch.zeros(1, len(d.FIELDS))
    row[0, d.DINO_Y], row[0, d.DINO_VY], row[0, d.HEARTS] = start[0], start[1], 1.0
    row[0, d.CACTUS_X], row[0, d.CEILING] = 1.0, 1.0
    return context(env, row, torch.tensor([start[2]]))[0, -1, [d.DINO_Y, d.DINO_VY]]


def same_frame_heights(env, ceiling, points=400):
    """Ceiling heights that draw the same frame as ``ceiling``."""
    rows = torch.zeros(points, len(d.FIELDS))
    rows[:, d.CEILING] = torch.cat(
        [torch.linspace(LOWEST, 1 - 1e-4, points - 1), torch.tensor([ceiling])]
    )
    frames = torch.cat([draw(env, part).flatten(1) for part in rows.split(64)])
    return rows[(frames == frames[-1]).all(1), d.CEILING]


def _prefixes(last, size):
    """Sets of at most ``size`` press steps within 1..``last``, smallest first."""
    return [p for n in range(size + 1) for p in itertools.combinations(range(1, last + 1), n)]


def _effect(env, last, ceiling, schedules, horizon):
    """``f(prefix, step)``: the dino's height after ``step`` steps with a press at ``step``, minus without it, from the
    last-frame state ``last`` under presses ``prefix``. ``schedules`` must hold every prefix and every prefix plus a step."""
    index = {s: i for i, s in enumerate(schedules)}
    y = _far(env, last, plans(schedules, horizon), ceiling)[..., d.DINO_Y].numpy()
    return lambda prefix, step: float(
        y[index[tuple(sorted((*prefix, step)))], step - 1] - y[index[prefix], step - 1]
    )


def _presses(seed, capped, horizon, per_press, timings):
    """The arrays of a press section and its counts.

    A case may press once more at the end of ``base`` (at ``step``) and reads the dino's height there, in worlds that share
    the cactus, the background and every command. With a ceiling they are two runner states crossed with a low and a high
    ceiling (first state low, first state high, second state low, second state high); without one, a single world.
    A timing is the commands of a signed fork: the context commands, the presses before the compared step and that step.
    Strata: ``decisive`` (the press acts under the low ceiling of one runner state and the high ceiling of the other),
    then ``ignored`` and ``landed`` controls, each with a prefix of its own, where the press acts in no world or in all.
    """
    env = environment(capped)
    rng = np.random.default_rng([seed, 2 + int(capped)])
    cactus = Cactus(horizon)
    contexts = {
        state: [s for s in starts if not capped or s[3] < min(LOW)]
        for state, starts in _dino_contexts().items()
    }
    contexts = {state: starts for state, starts in contexts.items() if starts}
    caps = LOW + HIGH if capped else (1.0,)
    schedules = _prefixes(FORK_LAST, (MAX_PREFIX if capped else 1) + 1)
    lasts = {state: starts_last(env, starts[0]) for state, starts in contexts.items()}
    effect = {
        (state, c): _effect(env, lasts[state], c, schedules, horizon)
        for state in contexts
        for c in caps
    }
    rows_of = {c: same_frame_heights(env, c) for c in caps} if capped else {}
    top = {state: max(s[3] for s in starts) for state, starts in contexts.items()}
    steady_cache = {}

    def steady(state, c, prefix, step):
        """Whether the press has one effect at every bar height that draws the same frame as ``c``."""
        if not capped:
            return True
        key = (state, c, prefix, step)
        if key not in steady_cache:
            heights = rows_of[c][rows_of[c] > top[state]]
            both = plans([prefix, tuple(sorted((*prefix, step)))], horizon)
            seen = []
            for h in heights[:: max(1, len(heights) // 12)]:
                y = _far(env, lasts[state], both, float(h))[:, step - 1, d.DINO_Y]
                seen.append(y[1] - y[0])
            steady_cache[key] = bool((torch.stack(seen) - seen[0]).abs().max() < 1e-6)
        return steady_cache[key]

    def acts(worlds, prefix, step):
        """1 if the press acts in every world, 0 if in none (the dino being in the air), else None."""
        e = [effect[w](prefix, step) for w in worlds]
        if all(v > ACTS / 2 for v in e):
            return 1
        return 0 if all(abs(v) < 1e-6 for v in e) else None

    def control(worlds, wanted, last, bases):
        """The earliest ``(prefix, step)`` at which a press has effect ``wanted`` in every world, or None."""
        for step in range(1, last + 1):
            for prefix in bases(step):
                if step not in prefix and acts(worlds, prefix, step) == wanted:
                    return prefix, step

    counts, items, family = Counter(), [], 2 * 10**6 + 10**6 * int(capped)
    keys = {}
    if capped:
        for first, second in itertools.combinations(contexts, 2):
            shared = sorted({s[2] for s in contexts[first]} & {s[2] for s in contexts[second]})
            for step in range(2, FORK_LAST + 1):
                for prefix in _prefixes(step - 1, MAX_PREFIX):
                    for low, high in itertools.product(LOW, HIGH):
                        gap = [
                            effect[state, low](prefix, step) - effect[state, high](prefix, step)
                            for state in (first, second)
                        ]
                        if gap[0] * gap[1] < 0 and min(map(abs, gap)) > ACTS / 2:
                            for own in shared:
                                keys.setdefault((own, prefix, step), []).append(
                                    ([(first, low), (first, high)], [(second, low), (second, high)])
                                )
    else:
        keys = {
            (state, (p,) if p else ()): [([(state, 1.0)],)] for state in contexts for p in range(6)
        }
    counts["candidate_timings"] = len(keys)
    canonical = ((0, 0), (1, 2, 8), 9)
    order = sorted(keys)
    order = [order[i] for i in rng.permutation(len(order))]
    if canonical in keys:
        order.remove(canonical)
        order.insert(0, canonical)
    for key in order:
        if capped and counts["timings"] == timings:
            break
        usable = []
        for groups in keys[key]:
            worlds = [w for group in groups for w in group]
            strata = [("decisive", key[1], key[2])] if capped else []
            last = key[2] if capped else FORK_LAST
            bases = (lambda j: _prefixes(j - 1, 2)) if capped else (lambda j, p=key[1]: [p])
            for name, wanted in (("ignored", 0), ("landed", 1)):
                found = control(worlds, wanted, last, bases)
                if found is None:
                    break
                strata.append((name, *found))
            else:
                usable.append((groups, worlds, strata))
        if not usable:
            counts["timing_without_controls"] += 1
            continue
        made = 0
        for _ in range(per_press):
            groups, worlds, strata = usable[rng.integers(len(usable))]
            reach = cactus.bits[: max(step for _, _, step in strata)].sum()
            free = np.flatnonzero([not (m & reach).any() for m in cactus.masks])
            if not len(free):
                counts["timing_without_free_cactus"] += 1
                break
            own = key[0] if capped else None
            dinos = []
            for group in groups:
                starts = [s for s in contexts[group[0][0]] if own is None or s[2] == own]
                dinos.append(starts[rng.integers(len(starts))])
            k = rng.choice(free)
            offset, speed = rng.choice(cactus.points[cactus.shape[k]])
            at = cactus.column[k] + CACTUS_PX / 2 + offset
            background = _background(env, rng)
            rows = torch.cat([
                _starts(background, dino, np.full(len(g), at), np.full(len(g), speed), np.array([c for _, c in g], np.float32))
                for dino, g in zip(dinos, groups, strict=True)
            ])  # fmt: skip
            commands = torch.tensor([dinos[0][2]], dtype=torch.uint8)
            ctx = context(env, rows, commands.expand(len(rows), -1))
            cols = {name: [] for name in ("base", "step", "height", "fresh", "fresh_actions")}
            for _, prefix, step in strata:
                base = plans([prefix], horizon)
                second = base.clone()
                second[0, step - 1] = 1
                whole = torch.cat([ctx, simulate(env, ctx[:, -1], base.expand(len(rows), -1))], 1)
                jump = simulate(env, ctx[:, -1], second.expand(len(rows), -1))
                assert (hearts_of(jump)[:, :step] == hearts_of(ctx)[0, 0]).all()
                cols["base"].append(base[0])
                cols["step"].append(step)
                cols["height"].append(
                    torch.stack([jump[:, step - 1, d.DINO_Y], whole[:, step + 2, d.DINO_Y]], -1)
                )
                cols["fresh"].append(whole[:, step - 1 : step + 2])
                cols["fresh_actions"].append(torch.cat([commands, base], 1)[0, step - 1 : step + 1])
            observable = all(steady(s, c, p, j) for s, c in worlds for _, p, j in strata)
            template = ("fork" if capped else "free", *key)
            items.append({
                "family": family, "template": repr(template), "split": _split(template), "observable": observable,
                "ceilings": np.array([c for _, c in worlds], np.float32), "ctx": ctx.numpy(), "ctx_actions": commands[0].numpy(),
                "base": torch.stack(cols["base"]).numpy(), "stratum": np.array([STRATA.index(n) for n, _, _ in strata], np.int8),
                "step": np.array(cols["step"]), "height": torch.stack(cols["height"], 1).numpy(),
                "fresh": torch.stack(cols["fresh"], 1).numpy(), "fresh_actions": torch.stack(cols["fresh_actions"]).numpy(),
                "donor": donor(seed, family, horizon),
            })  # fmt: skip
            family, made = family + 1, made + 1
        counts["timings"] += bool(made)
    return _stack(items), dict(counts)


def donor(seed, family, horizon):
    """Commands the replayed lamp shows: the family's own stream at the ordinary jump rate."""
    return (np.random.default_rng([seed, family, 1]).random(2 + horizon) < 0.5).astype(np.uint8)


def _stack(items):
    return {k: np.stack([np.asarray(item[k]) for item in items]) for k in items[0]}


def build(
    seed, horizon=16, per_template=8, per_press=4, timings=96, stress=100, capped=(False, True)
):
    """The bank as ``{"<section>.<array>": array}`` with its settings and counts in ``meta``."""
    bank, counts = {}, {}
    for c in capped:
        name = "capped" if c else "free"
        for section, (arrays, count) in {
            f"decision_{name}": _decisions(seed, c, horizon, per_template, stress),
            f"press_{name}": _presses(seed, c, horizon, per_press, timings),
        }.items():
            bank |= {f"{section}.{k}": v for k, v in arrays.items()}
            counts[section] = count
    spec = {"seed": seed, "horizon": horizon, "per_template": per_template, "per_press": per_press, "timings": timings, "stress": stress, "size": SIZE}  # fmt: skip
    bank["meta"] = np.frombuffer(json.dumps({"spec": spec, "counts": counts}, sort_keys=True).encode(), np.uint8)  # fmt: skip
    return bank


def section(bank, name):
    """The arrays of one section."""
    part = {k.split(".", 1)[1]: v for k, v in bank.items() if k.startswith(f"{name}.")}
    if not part:
        raise ValueError(f"the bank has no section {name}")
    return part


def effective(template):
    """Effective number of templates of a set of items, ``(sum n)^2 / sum n^2`` over their counts."""
    n = np.unique(template, return_counts=True)[1]
    return float(n.sum() ** 2 / (n**2).sum()) if len(n) else 0.0


def meta(bank):
    return json.loads(bytes(bank["meta"]).decode())


def digest(bank):
    """SHA-256 of every array's name, dtype, shape and bytes, in name order."""
    h = hashlib.sha256()
    for name in sorted(bank):
        x = np.ascontiguousarray(bank[name])
        h.update(f"{name}|{x.dtype}|{x.shape}".encode())
        h.update(x.tobytes())
    return h.hexdigest()


def load(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def lamp_rows(rows, own, donor, mode):
    """Set the lamp column of ``(..., T, 14)`` rows: action ``t`` of the history (``coupled``) or of its donor
    (``replay``) lights frame ``t + 1``. ``off`` is dark, which a frame spec with a lamp draws as an unlit disc."""
    rows = rows.clone()
    rows[..., d.LAMP] = 0.0
    if mode != "off":
        rows[..., 1:, d.LAMP] = (
            torch.as_tensor({"coupled": own, "replay": donor}[mode]) >= 0.5
        ).to(rows.dtype)
    return rows


def swap_nuisance(rows, which):
    """Rows with the sky tint (``tint``) or the cloud scrolls (``clouds``) moved half a period; the physics
    never reads them."""
    rows = rows.clone()
    columns = {"tint": [d.TINT], "clouds": [d.CLOUD0, d.CLOUD1, d.CLOUD2]}[which]
    rows[..., columns] = (rows[..., columns] + 0.5) % 1.0
    return rows
