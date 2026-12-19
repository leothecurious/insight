"""A deterministic bank of matched Dino histories with candidate jump schedules and their simulated outcomes.

Each item holds two worlds that share every state field except the one under test (the cactus phase or the
ceiling height) over a three-frame context, and two candidate schedules of 0/1 actions that follow the last
context frame. Families, per factor:

Safe means no heart lost within the horizon (8 steps by default). A schedule that is safe there can still hit
soon after: for most ceiling cases the cactus has not passed the dino at the horizon, so the outcome is not
settled (the stored end rows show where it is).

- ``reversal``: schedule A is safe and B loses a heart in world 0, and the opposite in world 1 (before the order
  of the two slots is randomized).
- ``effect`` (ceiling only): one schedule loses a heart in one world and not in the other, and no reversal
  exists for the start. It is never a reversal.
- ``stable``: A is safe and B loses a heart in both worlds, so the best choice does not change.
- ``both_safe`` and ``both_unsafe``: two schedules that never or always lose a heart in both worlds.

Schedules are enumerated as the trajectories the dino can actually take. A press only acts while the dino is
grounded in at least one world, so every other press is the same trajectory and is left out; the enumeration
branches only at those steps. Among the schedules that qualify, the simplest are kept: fewest presses, then
earliest, with a seeded tie-break. The order of the two candidates is randomized per item.

Each history (a start, however many kinds draw on it) has one donor command sequence for the replayed lamp:
another history's commands with the same number of jumps, the same for both worlds and both schedules and
independent of any batch.

The simulator is called through ``Dino._advance`` on ``(n, 14)`` rows, the step the environment itself runs,
so that every schedule of every start is stepped as one batch.
"""

import hashlib
import json

import numpy as np
import stable_envs as snv
import torch

from insight.envs import dino as d

FACTORS = ("phase", "ceiling")
FAMILIES = ("reversal", "effect", "stable", "both_safe", "both_unsafe")
KINDS = tuple(
    f"{factor}_{family}"
    for family in FAMILIES
    for factor in FACTORS
    if (factor, family) != ("phase", "effect")
)
CONTEXT = 3  # frames; two executed actions lie between them
EFFECT_STEPS = 5  # steps of the jump-now and wait schedules
# Half the cactus sprite's width as a frame fraction; the collision half width is 0.45 of the sprite.
SPRITE_HALF_W = d.CACTUS_HALF_W / 0.9
SIZE = d.PHYSICS_SIZE


def environments():
    """One environment per factor: the knobs-off one for phase worlds, whose physics has no cap at all, and one
    with the ceiling knob for ceiling worlds. Only their step and renderer are used."""
    return {
        "phase": snv.make("Dino", num_envs=1, device="cpu"),
        "ceiling": snv.make("Dino", num_envs=1, device="cpu", ceiling=(d.CLEAR_Y + 0.01, 1.0)),
    }


def grounded(rows):
    """Where a press makes the dino jump: on the ground, with no upward speed, and alive."""
    y = rows[:, d.DINO_Y] * d.APEX
    vy = (rows[:, d.DINO_VY] - 0.5) * 2.0 * d.JUMP_SPEED
    return (y <= 1e-6) & (vy <= 1e-6) & (d._heart_count(rows[:, d.HEARTS]) > 0)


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


def changed_pixels(env, a, b, batch=128):
    """Pixels of ``(n, 14)`` rows that differ between worlds in the 112 px frames, as the models see them."""
    out = []
    for i in range(0, len(a), batch):
        fa, fb = (
            env._draw(x[i : i + batch][:, env._drawn], SIZE).mul(255).round().to(torch.uint8)
            for x in (a, b)
        )
        out.append((fa != fb).any(1).flatten(1).sum(1))
    return torch.cat(out) if out else torch.zeros(0, dtype=torch.long)


def distinct_heights(env, low, high, points=401):
    """One ceiling height per distinct drawn bar row in ``[low, high]``: the first height of each row."""
    base = env._start(1, np.random.default_rng(0)).expand(points, -1).clone()
    heights = torch.linspace(low, high, points)
    base[:, d.CEILING] = heights
    frames = env._draw(base[:, env._drawn], SIZE).mul(255).round().to(torch.uint8).flatten(1)
    keep, seen = [], set()
    for i in range(points):
        key = frames[i].numpy().tobytes()
        if key not in seen:
            seen.add(key)
            keep.append(float(heights[i]))
    return np.array(keep, dtype=np.float32)


def enumerate_schedules(env, a, b, horizon):
    """Every distinct trajectory pair of ``(n, 14)`` last-context rows ``a`` and ``b`` over ``horizon`` steps.

    Returns ``start`` (m,) and ``actions`` (m, H) with a press only where the dino is grounded in either
    world, and per world and step the rows ``(m, H, 2, 14)``.
    """
    n = len(a)
    start = torch.arange(n)
    actions = torch.zeros(n, 0, dtype=torch.uint8)
    rows = torch.stack([a, b], 1)  # (m, 2, 14)
    traj = torch.zeros(n, 0, 2, a.shape[1])
    for _ in range(horizon):
        branch = grounded(rows[:, 0]) | grounded(rows[:, 1])
        copies = 1 + branch.long()
        src = torch.repeat_interleave(torch.arange(len(start)), copies)
        first = torch.cumsum(copies, 0) - copies
        press = (torch.arange(len(src)) - first[src]).to(torch.uint8)
        rows = torch.stack([env._advance(rows[src, w], press.float()) for w in range(2)], 1)
        start, actions, traj = start[src], torch.cat([actions[src], press[:, None]], 1), traj[src]
        traj = torch.cat([traj, rows[:, None]], 1)
    return start, actions, traj


def _key(actions, h, noise):
    """Simplicity of the first ``h`` actions: presses, then the sum of their steps, then a seeded tie-break."""
    head = actions[:, :h].long()
    return head.sum(1) * 1000.0 + (head * torch.arange(1, h + 1)).sum(1) + noise


def _best(mask, key, start, n):
    """Per start, the candidate of lowest key among ``mask``, -1 where there is none."""
    low = torch.full((n,), float("inf")).scatter_reduce(
        0, start, torch.where(mask, key, torch.tensor(float("inf"))), "amin"
    )
    chosen = mask & (key == low[start])
    out = torch.full((n,), -1)
    out[start[chosen]] = chosen.nonzero()[:, 0]
    return out


def _second(mask, key, start, n, first, actions, h):
    """The best candidate of ``mask`` whose first ``h`` actions differ from those of ``first`` for its start."""
    head = actions[:, :h]
    same = (head == head[first.clamp(min=0)][start]).all(1)
    return _best(mask & ~same, key, start, n)


def pick(family, hits, key, start, actions, n, h):
    """Candidates ``(A, B)`` per start for a family at horizon ``h``, -1 where the start has none.

    ``hits`` is ``(m, 2)`` bool: whether each world loses a heart within ``h`` steps. The effect family takes
    the same schedule twice and is empty where a reversal exists.
    """
    h0, h1 = hits[:, 0], hits[:, 1]
    if family == "reversal":
        return _best(~h0 & h1, key, start, n), _best(h0 & ~h1, key, start, n)
    if family == "effect":
        one = _best(h0 != h1, key, start, n)
        a, b = pick("reversal", hits, key, start, actions, n, h)
        none = (a >= 0) & (b >= 0)
        one = torch.where(none, torch.full_like(one, -1), one)
        return one, one
    if family == "stable":
        return _best(~h0 & ~h1, key, start, n), _best(h0 & h1, key, start, n)
    mask = ~h0 & ~h1 if family == "both_safe" else h0 & h1
    first = _best(mask, key, start, n)
    return first, _second(mask, key, start, n, first, actions, h)


def _valid_context(ctx_a, ctx_b, column):
    """Starts whose two worlds differ in ``column`` only, over the context, with no hit, wrap or reset and
    two hearts or more at the first frame."""
    other = [c for c in range(ctx_a.shape[-1]) if c != column]
    same = (ctx_a[..., other] == ctx_b[..., other]).flatten(1).all(1)
    ok = same & (hearts_of(ctx_a[:, 0]) >= 2)
    for ctx in (ctx_a, ctx_b):
        ok &= (hearts_of(ctx) == hearts_of(ctx[:, :1])).all(1)
        ok &= (ctx[:, 1:, d.CACTUS_X] < ctx[:, :-1, d.CACTUS_X]).all(1)
    return ok


def _visible(ctx):
    x = ctx[..., d.CACTUS_X]
    return ((x >= SPRITE_HALF_W) & (x <= 1.0 - SPRITE_HALF_W)).all(1)


def build(
    seed,
    horizon=8,
    target=200,
    cap=60000,
    chunk=2000,
    count_horizons=(6, 7, 8, 9, 10, 11, 12),
    low=(0.68, 0.72),
    high=(0.95, 1.0),
    kinds=KINDS,
):
    """Screen natural starts in chunks until every kind has ``target`` items or ``cap`` starts are screened.

    Chunk ``c`` draws from ``default_rng([seed, c])``, so the bank depends on ``chunk`` but not on how the
    chunks are scheduled. Returns the arrays of the bank, with the counts in ``meta``.
    """
    if horizon < EFFECT_STEPS:
        raise ValueError(
            f"the jump effect is scored over {EFFECT_STEPS} steps, so horizon must be at least that"
        )
    envs = environments()
    reps = {
        "low": distinct_heights(envs["ceiling"], *low),
        "high": distinct_heights(envs["ceiling"], *high),
    }
    top = max(horizon, *count_horizons)
    items = {k: [] for k in kinds}
    counts = {
        "screened": 0,
        "valid": {f: 0 for f in FACTORS},
        "eligible": {k: {h: 0 for h in count_horizons} for k in KINDS if k in kinds},
    }
    c = 0
    size = {k: 0 for k in kinds}
    while counts["screened"] < cap and any(size[k] < target for k in kinds):
        rng = np.random.default_rng([seed, c])
        rows = envs["phase"]._start(chunk, rng)
        ctx_actions = torch.from_numpy((rng.random((chunk, 2)) < 0.5).astype(np.int64))
        future = torch.from_numpy((rng.random((chunk, horizon)) < 0.5).astype(np.uint8))
        partner = torch.from_numpy(rng.permutation(chunk))
        caps = [torch.from_numpy(rng.choice(reps[k], chunk)) for k in ("low", "high")]
        selector = torch.Generator().manual_seed(int(rng.integers(2**62)))
        counts["screened"] += chunk
        for factor in FACTORS:
            env = envs[factor]
            wa, wb = rows.clone(), rows.clone()
            if factor == "phase":
                column = d.CACTUS_X
                wb[:, column] = rows[partner, column]
            else:
                column = d.CEILING
                wa[:, column], wb[:, column] = caps
            ctx_a, ctx_b = context(env, wa, ctx_actions), context(env, wb, ctx_actions)
            ok = _valid_context(ctx_a, ctx_b, column)
            if factor == "phase":
                ok &= _visible(ctx_a) & _visible(ctx_b)
            else:
                ok &= (ctx_a[..., d.DINO_Y] < caps[0][:, None]).all(1)
            idx = ok.nonzero()[:, 0]
            changed = torch.stack(
                [changed_pixels(env, ctx_a[idx, t], ctx_b[idx, t]) for t in range(CONTEXT)], 1
            ).amin(1)
            idx = idx[changed > 0]
            counts["valid"][factor] += len(idx)
            if not len(idx):
                continue
            changed = changed[changed > 0]
            last = (ctx_a[idx, -1], ctx_b[idx, -1])
            start, actions, traj = enumerate_schedules(env, *last, top)
            h0 = hearts_of(torch.stack(last, 1))  # (n, 2)
            lost = hearts_of(traj) < h0[start][:, None]  # (m, top, 2)
            noise = torch.rand(len(start), generator=selector)
            for h in count_horizons:
                hits = lost[:, :h].any(1)
                key = _key(actions, h, noise)
                for family in FAMILIES:
                    kind = f"{factor}_{family}"
                    if kind in counts["eligible"]:
                        first, second = pick(family, hits, key, start, actions, len(idx), h)
                        counts["eligible"][kind][h] += int(((first >= 0) & (second >= 0)).sum())
            hits = lost[:, :horizon].any(1)
            key = _key(actions, horizon, noise)
            for family in FAMILIES:
                kind = f"{factor}_{family}"
                if kind not in items or size[kind] >= target:
                    continue
                first, second = pick(family, hits, key, start, actions, len(idx), horizon)
                found = ((first >= 0) & (second >= 0)).nonzero()[:, 0]
                found = found[: target - size[kind]]
                size[kind] += len(found)
                swap = torch.rand(len(found), generator=selector) < 0.5
                a_idx, b_idx = (
                    torch.where(swap, second[found], first[found]),
                    torch.where(swap, first[found], second[found]),
                )
                starts = idx[found]
                items[kind].append(
                    _items(
                        env, KINDS.index(kind), c, starts, ctx_a, ctx_b, ctx_actions, future,
                        changed[found], (actions[a_idx, :horizon], actions[b_idx, :horizon]), (traj[a_idx], traj[b_idx]),
                        h0[found], horizon,
                    )
                )  # fmt: skip
        c += 1
    return finish(items, counts, seed, horizon, target, cap, chunk)


def _first_hit(lost):
    """1-based step of the first ``True`` along the last axis, 0 where there is none."""
    return torch.where(
        lost.any(-1), lost.float().argmax(-1) + 1, torch.zeros_like(lost[..., 0], dtype=torch.long)
    )


def _items(
    env, kind, chunk, starts, ctx_a, ctx_b, ctx_actions, future, changed, schedules, trajs, h0, h
):
    """The arrays of a batch of items; ``trajs`` hold the rows after each step, per schedule slot."""
    n = len(starts)
    ctx = torch.stack([ctx_a[starts], ctx_b[starts]], 1)  # (n, 2, 3, 14)
    rows = torch.stack([t[:, :h].transpose(1, 2) for t in trajs], 2)  # (n, world, slot, h, 14)
    lost = hearts_of(rows) < h0[:, :, None, None]
    hit = _first_hit(lost)
    last = ctx[:, :, -1].reshape(-1, ctx.shape[-1])
    jump = torch.zeros(EFFECT_STEPS, dtype=torch.long)
    jump[0] = 1
    effect = torch.stack(
        [
            simulate(env, last, jump.expand(len(last), -1)),
            simulate(env, last, torch.zeros(len(last), EFFECT_STEPS, dtype=torch.long)),
        ],
        1,
    )  # (2n, 2 schedules, steps, 14)
    effect_hit = _first_hit(hearts_of(effect) < hearts_of(last)[:, None, None])
    commands = torch.cat([ctx_actions[starts].to(torch.uint8), future[starts]], 1)
    return {
        "kind": torch.full((n,), kind, dtype=torch.int8),
        "history": chunk * 10**6 + starts,
        "ctx": ctx,
        "ctx_actions": ctx_actions[starts].to(torch.uint8),
        "commands": commands,
        "schedules": torch.stack(schedules, 1),
        "first_hit": hit.to(torch.int8),
        "hearts": hearts_of(rows).to(torch.int8),
        "dino_y": rows[..., d.DINO_Y],
        "end": rows[..., -1, :],
        "changed": changed.to(torch.int32),
        "effect_y": effect[..., d.DINO_Y].reshape(n, 2, 2, EFFECT_STEPS),
        "effect_hit": effect_hit.reshape(n, 2, 2).to(torch.int8),
    }


def assign_donors(commands, history):
    """Per item the history and the commands of its donor: another history's commands with the same number of
    jumps.

    A history has one donor, shared by all its items. Histories are ordered by jump count and key, which does
    not depend on where an item sits in the arrays; a count held by one history joins its neighbour's group, and
    each group is shifted by one.
    """
    keys, first = np.unique(history, return_index=True)
    if len(keys) < 2:
        raise ValueError("donors need at least two histories")
    sequences = commands[first]
    count = sequences.sum(1)
    order = np.argsort(count, kind="stable")
    groups = []
    for group in np.split(order, np.flatnonzero(np.diff(count[order])) + 1):
        if groups and (len(group) < 2 or len(groups[-1]) < 2):
            groups[-1] = np.concatenate([groups[-1], group])
        else:
            groups.append(group)
    donor = np.empty(len(keys), dtype=np.int64)
    for group in groups:
        donor[group] = np.roll(group, -1)
    item = np.searchsorted(keys, history)
    return keys[donor][item], sequences[donor][item]


def finish(items, counts, seed, horizon, target, cap, chunk):
    """Join the chunks, assign donors and record the counts and shortfalls."""
    parts = [p for kind in items for p in items[kind]]
    keys = parts[0].keys()
    bank = {k: torch.cat([p[k] for p in parts]).numpy() for k in keys}
    bank["donor_history"], bank["donor"] = assign_donors(bank["commands"], bank["history"])
    meta = {
        "seed": seed,
        "horizon": horizon,
        "target": target,
        "cap": cap,
        "chunk": chunk,
        "kinds": list(KINDS),
        "counts": counts,
        "items": {k: int((bank["kind"] == KINDS.index(k)).sum()) for k in items},
    }
    meta["shortfall"] = {k: target - n for k, n in meta["items"].items() if n < target}
    bank["meta"] = np.frombuffer(json.dumps(meta, sort_keys=True).encode(), dtype=np.uint8)
    return bank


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


def save(bank, path):
    np.savez(path, **bank)


def load(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def shown_lamp(own, donor, mode):
    """The lamp of each frame after the first: action ``t`` of the episode (``coupled``) or of its recorded
    donor (``replay``) lights frame ``t + 1``. ``off`` is dark; a frame spec without the lamp does not draw it."""
    if mode == "off":
        return torch.zeros_like(torch.as_tensor(own), dtype=torch.float32)
    return (torch.as_tensor({"coupled": own, "replay": donor}[mode]) >= 0.5).float()


def lamp_rows(rows, own, donor, mode):
    """Set the lamp column of ``(..., T, 14)`` rows, the same physical history under any rendering; the first
    row's lamp is off. ``own`` and ``donor`` are ``(..., T - 1)`` actions."""
    rows = rows.clone()
    rows[..., d.LAMP] = 0.0
    rows[..., 1:, d.LAMP] = shown_lamp(own, donor, mode).to(rows.dtype)
    return rows


def swap_nuisance(rows, which):
    """Rows with the sky tint (``tint``) or the cloud scrolls (``clouds``) moved half a period; the physics
    never reads them."""
    rows = rows.clone()
    columns = {"tint": [d.TINT], "clouds": [d.CLOUD0, d.CLOUD1, d.CLOUD2]}[which]
    rows[..., columns] = (rows[..., columns] + 0.5) % 1.0
    return rows
