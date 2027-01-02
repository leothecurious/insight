"""Frozen TwoRoom motion-head swaps on disjoint pairs of validation episodes."""

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from stable_worldmodel.wm.utils import load_pretrained

from insight.data.build import build
from insight.losses.motionjepa import _difference_embeddings
from insight.provenance import dataset_hashes, digest, revision, source_digest


def load(run, cfg):
    models, hashes = {}, {"config.yaml": digest(run / "config.yaml")}
    for name in ("model", "diff_encoder", "diff_projector", "diff_predictor"):
        path = (run / ("" if name == "model" else name) / f"{cfg.series}_epoch_10.pt").resolve()
        models[name] = load_pretrained(str(path), cache_dir=str(run.parent.parent)).eval()
        assert all(not module.training for module in models[name].modules())
        hashes[name] = digest(path)
        hashes[name + "_config"] = digest(path.parent / "config.json")
    return models, hashes


def sample(cfg, n):
    _, val = build(cfg.data, cfg.seed)
    dataset = val.dataset
    rng = np.random.default_rng(20270101)
    selected = {}
    for index in rng.permutation(val.indices):
        ep, _ = dataset.clip_indices[index]
        selected.setdefault(ep, index)
        if len(selected) == n:
            break
    rows = torch.utils.data.default_collate([dataset[i] for i in selected.values()])
    assert len(selected) == n and rows["ep_idx"][:, 0].unique().numel() == n
    assert (rows["step_idx"].diff(dim=1) == 5).all()
    return rows, dataset.gpu_transform


def partner(x):
    return x.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)


def views(batch, transform, check):
    frames = transform.transforms[0]
    wood, bob = frames.nuisance
    _, steady = frames.steady
    main_norm, steady_norm = transform.transforms[1:3]

    def pixels(rgb, key, norm):
        x = rgb.permute(0, 1, 4, 2, 3).float().div_(255)
        return norm({key: x})[key]

    scene = frames.draw(batch, overlays=[])
    ep, step = batch["ep_idx"], batch["step_idx"]
    for name, wood_ep, camera_ep, camera_step in (
        ("native", ep, ep, step),
        ("wood", partner(ep), ep, step),
        ("phase", ep, partner(ep), partner(step)),
        ("both_nuisances", partner(ep), partner(ep), partner(step)),
    ):
        base = wood(scene, wood_ep, step)
        main = pixels(bob(base, camera_ep, camera_step), "pixels", main_norm)
        stable = pixels(steady(base, camera_ep, camera_step), "difference_pixels", steady_norm)
        if check and name in ("native", "both_nuisances"):
            ref = dict(batch)
            if name == "both_nuisances":
                ref.update(ep_idx=partner(ep), step_idx=partner(step))
            rendered = transform(ref)
            assert torch.equal(main, rendered["pixels"])
            assert torch.equal(stable, rendered["difference_pixels"])
        yield name, main, stable


def record(arm, models, x, stable):
    z = models["model"].encode({"pixels": x})["emb"]
    h = models["diff_predictor"](z[:, :-1], z[:, 1:])
    d = _difference_embeddings(
        models["diff_encoder"], models["diff_projector"], x if arm == "bob" else stable
    )
    assert torch.isfinite(d).all() and torch.isfinite(h).all()
    return torch.stack([h, d], dim=1).double()


def summarize(all_views):
    # Each pair contains both directed swaps. The partner of (P, N') is (P', N).
    all_views["path"] = partner(all_views["both_nuisances"])
    all_views["all"] = partner(all_views["native"])
    h, d = all_views["native"].unbind(1)
    centered = d - d.mean(0, keepdim=True)
    v = centered.square().mean()
    sv = torch.linalg.svdvals(centered.flatten(0, 1))
    p = sv.square() / sv.square().sum()
    p = p[p > 0]
    out = {
        "target_variance": v.item(),
        "target_effective_rank": float((-(p * p.log()).sum()).exp()),
        "target_sd_by_dimension": centered.square().mean((0, 1)).sqrt().tolist(),
        "swaps": {},
    }
    for name, values in all_views.items():
        hs, ds = values.unbind(1)
        error = (hs - d).square().mean()
        out["swaps"][name] = {
            "frozen_target_mse": error.item(),
            "skill": (1 - error / v).item(),
            "head_shift_mse": (hs - h).square().mean().item(),
            "target_shift_mse": (ds - d).square().mean().item(),
            "rematched_mse": (hs - ds).square().mean().item(),
        }
    return out


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    for k in ("bob", "steady", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--windows", type=int, choices=(8, 128), required=True)
    parser.add_argument("--seed", type=int, choices=(3072, 1, 2), required=True)
    args = parser.parse_args()
    if args.output.with_suffix(".npz").exists() or args.output.with_suffix(".json").exists():
        raise FileExistsError("measurement output already exists")
    t0 = time.monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20270101)
    runs = {"bob": args.bob.resolve(), "steady": args.steady.resolve()}
    receipt = json.loads(args.receipt.read_text())
    if receipt["seed"] != args.seed:
        raise ValueError("receipt seed mismatch")
    cfg = {k: OmegaConf.load(v / "config.yaml") for k, v in runs.items()}
    assert cfg["bob"].seed == cfg["steady"].seed == args.seed
    for arm, c in cfg.items():
        suffix = "" if arm == "bob" and args.seed == 3072 else "x"
        assert c.series == f"motionjepa_tworoom_wood_{arm}10{suffix}"
        assert c.run == runs[arm].name == f"{c.series}_{args.seed}"
        assert c.data.frames.nuisance.camera.seed == c.data.frames.nuisance.wood.seed == args.seed
        assert c.data.frames.nuisance.camera.rate == 2 / 30
        assert c.data.frames.nuisance.camera.amplitude == 4
    assert cfg["bob"].loss == cfg["steady"].loss and cfg["bob"].model == cfg["steady"].model
    data = OmegaConf.to_container(cfg["steady"].data)
    assert data["frames"].pop("steady_difference") == {"camera": {"rate": 0}}
    assert data == OmegaConf.to_container(cfg["bob"].data)
    inputs = dataset_hashes(cfg["steady"].data, cfg["steady"].paths.data)
    if set(inputs.values()) != {"94ad698c6c550c6ad4426da5bb8da66798c223b24cab83a3b3a8bd908b7ae726"}:
        raise ValueError("TwoRoom dataset hash mismatch")
    rows, transform = sample(cfg["steady"], args.windows)
    info = {
        "torch": str(torch.__version__),
        "windows": args.windows,
        "script_sha256": digest(Path(__file__)),
        "source_sha256": source_digest(),
        "revision": revision(),
        "lock_sha256": digest(Path(__file__).resolve().parents[1] / "uv.lock"),
        "torch_threads": torch.get_num_threads(),
        "dataset_sha256": inputs,
        "runs": {},
        "seed": args.seed,
        "epoch": 10,
    }
    nets = {}
    for arm, path in runs.items():
        if args.seed in (1, 2):
            expected = f"{cfg[arm].series}_epoch_10.pt"
            if (path / "final_checkpoint.txt").read_text().strip() != expected:
                raise ValueError("final checkpoint mismatch")
            if not all((path / marker).is_file() for marker in ("plan_25.ok", "plan_50.ok")):
                raise ValueError("missing completion markers")
            entries = [
                line.split(maxsplit=1)
                for line in (path / "weights.sha256").read_text().splitlines()
            ]
            names = {
                expected,
                *(
                    f"{module}/{expected}"
                    for module in ("diff_encoder", "diff_projector", "diff_predictor")
                ),
            }
            if (
                len(entries) != 4
                or {Path(name.lstrip("*")).as_posix() for _, name in entries} != names
            ):
                raise ValueError("checkpoint manifest mismatch")
            for expected_hash, name in entries:
                if digest(path / name.lstrip("*")) != expected_hash:
                    raise ValueError("checkpoint hash mismatch")
        nets[arm], hashes = load(path, cfg[arm])
        if receipt["runs"][arm]["sha256"] != hashes:
            raise ValueError("historical receipt mismatch")
        info["runs"][arm] = {"name": path.name, "sha256": hashes}
    print("ready", round(time.monotonic() - t0, 2), flush=True)
    results = {k: {} for k in runs}
    for i in range(0, args.windows, 4):
        batch = {k: v[i : i + 4] for k, v in rows.items()}
        for name, x, stable in views(batch, transform, i == 0):
            for arm in runs:
                results[arm].setdefault(name, []).append(record(arm, nets[arm], x, stable))
        if i == 0 or (i + 4) % 32 == 0:
            print(
                i + 4,
                round(time.monotonic() - t0, 2),
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                flush=True,
            )
    raw = {k: rows[k].numpy() for k in ("ep_idx", "step_idx", "pos_agent")}
    for arm in runs:
        values = {k: torch.cat(v) for k, v in results[arm].items()}
        info["runs"][arm].update(summarize(values))
        raw.update({f"{arm}_{k}": v.numpy() for k, v in values.items()})
    np.savez_compressed(args.output.with_suffix(".npz"), **raw)
    info.update(
        wall_seconds=time.monotonic() - t0,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        raw_sha256=digest(args.output.with_suffix(".npz")),
    )
    args.output.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
