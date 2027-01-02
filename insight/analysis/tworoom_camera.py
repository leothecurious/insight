"""Registered TwoRoom camera harm, recovery and specificity rules."""

import json
from pathlib import Path

MOTION = {arm: f"motion_tworoom_camera_{arm}" for arm in ("still", "bob", "steady")}
ACTION = {arm: f"action_tworoom_camera_{arm}" for arm in ("still", "bob")}


def analyze(*, records):
    if set(records) != set(MOTION.values()) | set(ACTION.values()):
        raise ValueError("camera cells do not match")
    rates, rows, starts = {}, [], {}
    for model, cells, seeds in (("motion", MOTION, (3072, 1, 2)), ("action", ACTION, (3072,))):
        for arm, cell in cells.items():
            if set(records[cell]) != set(seeds):
                raise ValueError("camera seeds do not match")
            for seed in seeds:
                if set(records[cell][seed]) != {"final"}:
                    raise ValueError("expected final checkpoint")
                path = records[cell][seed]["final"]["artifacts"]["planning"]
                entries = [json.loads(line) for line in Path(path).read_text().splitlines()]
                if len(entries) != 2:
                    raise ValueError("expected both offsets")
                for entry, (offset, budget) in zip(entries, ((25, 50), (50, 100)), strict=True):
                    tasks = entry["tasks"]
                    successes = entry["episode_successes"]
                    cfg = entry["config"]
                    keys = [(t["episode"], t["start"], t["goal"]) for t in tasks]
                    if (
                        len(tasks) != 250
                        or len(successes) != 250
                        or cfg["goal_offset_steps"] != offset
                        or cfg["eval_budget"] != budget
                        or any(g - s != offset for _, s, g in keys)
                        or any(
                            t["success"] != bool(v) for t, v in zip(tasks, successes, strict=True)
                        )
                        or any(v not in (0, 1) for v in successes)
                    ):
                        raise ValueError("invalid planning record")
                    if offset in starts and starts[offset] != keys:
                        raise ValueError("unaligned planning starts")
                    starts[offset] = keys
                    value = 100 * sum(successes) / len(successes)
                    if abs(value - entry["success_rate"]) > 1e-6:
                        raise ValueError("success rate disagrees with outcomes")
                    rates[model, arm, seed, offset] = value
                    rows.append(
                        {
                            "model": model,
                            "arm": arm,
                            "seed": seed,
                            "offset": offset,
                            "successes": sum(successes),
                            "starts": 250,
                            "success_percent": value,
                        }
                    )
    rules = []
    for seed in (3072, 1, 2):
        still, bob, steady = (rates["motion", a, seed, 25] for a in ("still", "bob", "steady"))
        harm = None if still < 85 else still - bob >= 20
        recovery = None if not harm else abs(still - steady) <= 10
        rules.append(
            {
                "seed": seed,
                "still": still,
                "bob": bob,
                "steady": steady,
                "harm": harm,
                "recovery": recovery,
            }
        )
    still, bob = (rates["action", a, 3072, 25] for a in ("still", "bob"))
    specificity = None if still < 85 else still - bob < 10
    harms = [r["harm"] for r in rules]
    replicated = False if False in harms else None if None in harms else True
    recovered = [r["recovery"] for r in rules if r["harm"] is True]
    recovery_supported = all(recovered) if recovered else None
    return {
        "rows": rows,
        "motion": rules,
        "harm_replicated": replicated,
        "recovery_supported": recovery_supported,
        "action": {"still": still, "bob": bob, "specificity": specificity},
        "exclusions": [],
    }


def write_tables(name, analysis, output):
    from insight.analysis.tables import write

    rows = analysis["rows"]
    write(output / "planning.csv", list(rows[0]), rows)
