"""Paired indicator-display gains for randomized TwoRoom."""

import json
from pathlib import Path

CELLS = {
    f"{kind}_{display}": f"lewm_{'idm_' if kind == 'idm' else ''}tworoom_indicator_{display}"
    for kind in ("plain", "idm")
    for display in ("replay", "coupled")
}
LAYERS = ("projector", "backbone_cls")
TARGETS = ("agent_x", "agent_y", "door_center")


def analyze(*, records):
    if set(records) != set(CELLS.values()):
        raise ValueError("expected four indicator cells")
    seeds = set(records[next(iter(CELLS.values()))])
    if len(seeds) != 1 or not seeds <= {1, 3072}:
        raise ValueError("expected one supported seed")
    seed = next(iter(seeds))
    scores = {}
    for arm, cell in CELLS.items():
        if set(records[cell]) != {seed} or set(records[cell][seed]) != {"final"}:
            raise ValueError("expected matching seed final checkpoints")
        item = json.loads(Path(records[cell][seed]["final"]["artifacts"]["score"]).read_text())
        if item["native"] != arm.split("_")[-1] or set(item["displays"]) != {"native", "blank"}:
            raise ValueError("incorrect indicator display")
        scores[arm] = item
    ref = scores["plain_replay"]
    for arm, item in scores.items():
        if item["rows_sha256"] != ref["rows_sha256"]:
            raise ValueError("indicator rows differ")
        for layer in LAYERS:
            if (
                item["displays"]["blank"][layer]["pixels_sha256"]
                != item["displays"]["blank"][LAYERS[0]]["pixels_sha256"]
            ):
                raise ValueError("blank layer frames differ")
            native_ref = scores[f"plain_{arm.split('_')[-1]}"]
            if (
                item["displays"]["native"][layer]["pixels_sha256"]
                != native_ref["displays"]["native"][layer]["pixels_sha256"]
            ):
                raise ValueError("native frames differ")
            if (
                item["displays"]["blank"][layer]["pixels_sha256"]
                != ref["displays"]["blank"][layer]["pixels_sha256"]
            ):
                raise ValueError("blank frames differ")
            if (
                item["displays"]["native"][layer]["pixels_sha256"]
                != item["displays"]["native"][LAYERS[0]]["pixels_sha256"]
            ):
                raise ValueError("layer frames differ")
    physical, commands, interactions = [], [], []
    for arm, item in scores.items():
        for display in ("native", "blank"):
            for layer in LAYERS:
                data = item["displays"][display][layer]
                for target in TARGETS:
                    physical.append(
                        {
                            "arm": arm,
                            "display": display,
                            "layer": layer,
                            "target": target,
                            **data["physical"][target],
                        }
                    )
                if [(c["steps_back"], c["axis"]) for c in data["commands"]] != [
                    (5 - j // 2, "xy"[j % 2]) for j in range(10)
                ]:
                    raise ValueError("command coordinates differ")
                commands.extend(
                    {"arm": arm, "display": display, "layer": layer, **c} for c in data["commands"]
                )
    for layer in LAYERS:
        for target in TARGETS:
            values = {
                arm: item["displays"]["blank"][layer]["physical"][target]["linear"]
                for arm, item in scores.items()
            }
            replay = values["idm_replay"] - values["plain_replay"]
            coupled = values["idm_coupled"] - values["plain_coupled"]
            interactions.append(
                {
                    "layer": layer,
                    "target": target,
                    **values,
                    "replay_gain": replay,
                    "coupled_gain": coupled,
                    "interaction": replay - coupled,
                }
            )
    return {"physical": physical, "commands": commands, "interactions": interactions}


def write_tables(name, analysis, output):
    from insight.analysis.tables import write

    for key in ("physical", "commands", "interactions"):
        rows = analysis[key]
        write(output / f"indicator-{key}.csv", list(rows[0]), rows)
