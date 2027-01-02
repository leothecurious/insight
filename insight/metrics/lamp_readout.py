"""Read physical variables from lamp-off frames with a linear and a residual reader."""

import json

from omegaconf import OmegaConf

from insight.envs import dino
from insight.metrics.dino_idm_gain import preflight
from insight.metrics.dino_readout import extract_windows
from insight.metrics.representation_probe import representation_probe

TARGETS = [
    {"name": name, "column": "state", "index": index}
    for name, index in (
        ("height", dino.DINO_Y),
        ("cactus_position", dino.CACTUS_X),
        ("hearts", dino.HEARTS),
        ("ceiling_height", dino.CEILING),
        ("cloud_height", dino.CLOUD_H),
    )
]


def measure(
    *,
    run_dir,
    checkpoint,
    data_root,
    output_dir,
    inputs,
    windows_sha256,
    input_lamp=None,
    device="cuda",
):
    """Score both embedding layers with real and shuffled labels.

    ``inputs`` maps each training lamp to the SHA-256 of its fit and held files. The reader fits on
    4,000 episodes, selects each target's pass on 1,000 and is scored on 1,000 others.
    """
    cfg = OmegaConf.load(run_dir / "config.yaml")
    lamp = input_lamp or cfg.data.frames.kwargs.lamp
    if lamp not in inputs:
        raise ValueError(f"unsupported training lamp: {lamp}")
    preflight(data_root, inputs={lamp: inputs[lamp]})
    cfg.data.dataset.cache_dir = str(data_root)
    cfg.data.measure.targets = TARGETS
    readouts = []
    for layer in ("backbone_cls", "projector"):
        lat, _, _ = extract_windows(
            cfg,
            run_dir,
            checkpoint,
            [data_root / "datasets" / f"{side}_{lamp}.h5" for side in ("fit", "held")],
            device=device,
            batch_size=64,
            roller_batch=32,
            embedding=layer,
            windows_sha256=windows_sha256,
            input_lamp=lamp,
        )
        lat.provenance = {"split_files": [inputs[lamp]["fit"], inputs[lamp]["held"]]}
        readouts += [
            representation_probe(lat, passes=500, device=device, shuffled=shuffled)
            for shuffled in (False, True)
        ]
    (output_dir / "readouts.json").write_text(json.dumps(readouts, allow_nan=False) + "\n")
    return {"artifacts": {"readouts": "readouts.json"}, "display": "off"}
