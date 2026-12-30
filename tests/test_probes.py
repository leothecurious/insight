from types import SimpleNamespace

import numpy as np
import pytest
import torch
from stable_worldmodel.wm.lewm import LeWM

from insight.metrics import probes, suite
from insight.metrics.latents import Latents, extract


def test_circular_mae_wraps():
    err = probes.circular_mae(np.deg2rad([359.0]), np.deg2rad([1.0]))
    np.testing.assert_allclose(np.rad2deg(err), 2.0)


def test_eps_spans_exact_to_chance():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 8))
    tr, te = slice(0, 1600), slice(1600, None)
    for y, lo, hi in ((X @ rng.normal(size=8), 0, 1), (rng.normal(size=2000), 85, 115)):
        state = y[:, None]
        control = probes.control_mae(state[tr], y[tr], state[te], y[te], angle=False)
        res = probes.probe_errors("linear", X[tr], y[tr], X[te], y[te], False, control)
        assert lo <= res["eps"] <= hi, res


def test_linear_probe_reads_weak_directions_of_float32_embeddings():
    """A float32 least squares drops this direction, which scores a readable target as lost."""
    strong, weak = np.random.default_rng(0).normal(size=(2, 4000))
    X = np.stack([strong, strong + 1e-4 * weak], 1).astype(np.float32)
    tr, te = slice(0, 3000), slice(3000, None)
    res = probes.probe_errors("linear", X[tr], weak[tr], X[te], weak[te], False, control=1.0)
    assert res["r2"] > 0.99, res


class PixelEncoder(torch.nn.Module):
    """Reads a position stored in a frame's channels."""

    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def forward(self, pixels, interpolate_pos_encoding):
        return SimpleNamespace(last_hidden_state=pixels[:, None, :, 0, 0])


class Translate(torch.nn.Module):
    num_frames = 1

    def forward(self, emb, act_emb):
        return emb + act_emb


class Passthrough(torch.nn.Module):
    def forward(self, batch):
        return batch


def translation_model():
    return LeWM(PixelEncoder(), Translate(), torch.nn.Identity())


def test_first_frame_rollout_joint_position_rmse():
    # Train trajectories span two coordinates. Their time-dependent target
    # scales average to one, so only a shared probe learns the identity map.
    start = torch.tensor([[0.2, 0.2], [0.6, 0.2], [0.2, 0.6], [0.25, 0.25], [0.75, 0.75]])
    pixels = torch.full((5, 3, 2, 1, 1), 99.0)
    pixels[:, 0, :, 0, 0] = start
    action = torch.zeros(5, 3, 2)
    action[3:, 0] = torch.tensor([0.1, 0.0])
    action[3:, 1] = torch.tensor([0.0, 0.2])
    action[:, 2] = 1000.0  # The action after the last frame has no target.
    valid = torch.ones(5, 3, dtype=torch.bool)
    valid[4, 2] = False
    batch = {"pixels": pixels, "action": action, "valid": valid}
    extracted = extract(translation_model(), [batch], Passthrough(), rollout=True)
    future_changed = {**batch, "pixels": batch["pixels"].clone()}
    future_changed["pixels"][:, 1:] = -7.0
    torch.testing.assert_close(
        extract(translation_model(), [future_changed], Passthrough(), rollout=True)["predicted_z"],
        extracted["predicted_z"],
    )
    expected = start[:, None].repeat(1, 3, 1)
    expected[3:, 1] += torch.tensor([0.1, 0.0])
    expected[3:, 2] += torch.tensor([0.1, 0.2])
    torch.testing.assert_close(extracted["predicted_z"], expected)
    # A shuffle that does nothing would read as a rollout that ignores its first frame.
    torch.testing.assert_close(
        extracted["shuffled_z"], expected + (start.roll(1, 0) - start)[:, None]
    )
    assert torch.all(extracted["z"][:, 1:] == 99.0)

    target = expected.clone()
    target[:3] *= torch.tensor([0.5, 1.0, 1.5])[None, :, None]
    target[3:, 1] += torch.tensor([0.03, 0.04])
    target[3:, 2] += torch.tensor([0.06, 0.08])
    target[4, 2] = 1000.0  # Padded labels must not affect scores.
    lat = Latents(
        **extracted,
        target=target.flip(-1),
        episode=torch.arange(5),
        train=torch.tensor([True, True, True, False, False]),
        target_names=["dot_y", "dot_x"],
        target_angle=[False, False],
        target_group=["state", "state"],
    )
    result = suite.run(lat, [{"name": "rollout_probe"}])["rollout_probe"]
    assert result["n_train"] == 9
    assert result["n_test"] == 5
    assert result["n_test_per_step"] == [2, 2, 1]
    np.testing.assert_allclose(result["rmse_per_step"], [0.0, 0.05, 0.1], atol=1e-6)
    np.testing.assert_allclose(result["mean_rmse"], 0.05, atol=1e-6)
    np.testing.assert_allclose(result["pooled_rmse"], np.sqrt(0.003), atol=1e-6)
    center_steps = np.sqrt([0.125, 0.1435, 0.009])
    np.testing.assert_allclose(result["center_control"]["rmse_per_step"], center_steps, atol=1e-6)
    np.testing.assert_allclose(result["r_pooled"], np.sqrt(0.003 / 0.1092), atol=1e-6)
    np.testing.assert_allclose(result["r"], 0.05 / center_steps.mean(), atol=1e-6)


def test_rollout_readouts_score_each_step_against_the_state_after_the_last_context_frame():
    """Pairing the context's last frame with the previous action, or cutting the predictions and the
    targets at different frames, would still give plausible rollouts and readouts."""

    history = 3

    class TranslateHistory(Translate):
        num_frames = history

    gen = torch.Generator().manual_seed(0)
    n, steps = 40, history + 2
    positions = torch.rand(n, steps, 2, generator=gen)
    action = 0.1 * torch.rand(n, steps, 2, generator=gen)
    batch = {
        "pixels": positions[..., None, None],
        "action": action,
        "valid": torch.ones(n, steps, dtype=torch.bool),
    }
    model = LeWM(PixelEncoder(), TranslateHistory(), torch.nn.Identity())
    extracted = extract(model, [batch], Passthrough(), rollout=True)
    expected = positions.clone()
    for t in range(history, steps):
        expected[:, t] = expected[:, t - 1] + action[:, t - 1]
    torch.testing.assert_close(extracted["predicted_z"], expected)

    lat = Latents(
        **extracted,
        target=expected.flip(-1),
        episode=torch.arange(n),
        train=torch.arange(n) < 30,
        target_names=["dot_y", "dot_x"],
        target_angle=[False, False],
        target_group=["state", "state"],
    )
    result = suite.run(
        lat, [{"name": "rollout_probe"}, {"name": "rollout_state_probe", "kinds": ["linear"]}]
    )
    assert result["rollout_probe"]["n_test_per_step"] == [10, 10, 10]
    # The predictions equal the true positions, so a readout aligned with the targets is exact.
    assert result["rollout_probe"]["mean_rmse"] < 1e-6
    for name in ("dot_x", "dot_y"):
        scores = result["rollout_state_probe"][name]["linear_w1"]
        assert scores["mae"] < 1e-5
        # One entry per step from the last context frame on; context frames are not rollout steps.
        assert len(scores["per_step"]) == 3
        assert scores["per_step"][0] is None
        assert all(step["mae"] < 1e-5 for step in scores["per_step"][1:])


@pytest.mark.parametrize(("lag", "readable"), [(1, True), (0, False)])
def test_action_probe_reads_only_the_actions_already_taken(lag, readable):
    """An off-by-one would drop the action that reached a frame, or add the one that leaves it."""
    # Two frames, so the sum of the actions taken holds one action at most.
    action = torch.from_numpy(np.random.default_rng(0).uniform(-0.1, 0.1, (200, 2, 2))).float()
    # Frame t is at the centre plus action t - lag.
    target = torch.full((200, 2, 2), 0.5)
    target[:, lag:] += action[:, : 2 - lag]
    lat = Latents(
        z=torch.zeros(200, 2, 1),
        action=action,
        valid=torch.ones(200, 2, dtype=torch.bool),
        target=target,
        episode=torch.arange(200),
        train=torch.arange(200) < 150,
        target_names=["dot_x", "dot_y"],
        target_angle=[False] * 2,
        target_group=["state"] * 2,
    )
    r = suite.run(lat, [{"name": "action_probe"}])["action_probe"]["r"]
    assert r < 1e-3 if readable else r > 0.9


def test_rollout_probe_per_step_and_observed_fits():
    """A per-step readout scored on another step's frames reads exact steps as wrong, and an
    ``observed`` fit that reads the rollout embeddings repeats the shared fit.

    Step s predicts the position shifted by 0.25 s in y and the observed embeddings hold it unshifted,
    so each step's own readout is exact and the observed one errs by the shift.
    """
    grid = torch.tensor([0.125, 0.375, 0.625, 0.875])
    target = torch.cartesian_prod(grid, grid)[:, None].repeat(1, 2, 1)
    n = len(target)
    lat = Latents(
        z=target,
        action=torch.zeros(n, 2, 2),
        valid=torch.ones(n, 2, dtype=torch.bool),
        target=target,
        episode=torch.arange(n),
        train=torch.arange(n) < 12,
        target_names=["dot_x", "dot_y"],
        target_angle=[False, False],
        target_group=["state", "state"],
        predicted_z=target + torch.tensor([[0.0, 0.0], [0.0, 0.25]]),
    )
    metric = {"name": "rollout_probe", "fits": ["per_step", "observed"]}
    fits = suite.run(lat, [metric])["rollout_probe"]["fits"]
    np.testing.assert_allclose(fits["per_step"]["rmse_per_step"], [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(fits["observed"]["rmse_per_step"], [0.0, 0.25], atol=1e-6)


def test_rollout_probe_reads_each_dot_from_its_own_targets():
    """A dot read through another dot's target columns, or averaged over the wrong dots, scores the
    readable dot as unreadable. The predictions hold the action dot's position and nothing of the fixed
    dot, whose targets come first and out of order; the full factorial training windows make the fixed
    dot's prediction exactly its training mean, 0.5."""
    rng = np.random.default_rng(0)
    steps = 2
    grid = np.array(np.meshgrid(*[[0.3, 0.7]] * 4)).reshape(4, -1).T  # 16 training windows
    test_action = rng.uniform(0.1, 0.9, (6, 2))
    test_fixed = rng.uniform(0.1, 0.9, (6, 2))
    action = np.concatenate([grid[:, :2], test_action])
    fixed = np.concatenate([grid[:, 2:], test_fixed])
    windows = len(action)
    action, fixed = (np.repeat(x[:, None], steps, 1) for x in (action, fixed))
    predicted = np.concatenate([action, np.zeros_like(fixed)], -1)
    target = np.stack([fixed[..., 0], action[..., 1], fixed[..., 1], action[..., 0]], -1)
    lat = Latents(
        z=torch.zeros(windows, steps, 1),
        action=torch.zeros(windows, steps, 2),
        valid=torch.ones(windows, steps, dtype=torch.bool),
        target=torch.tensor(target, dtype=torch.float32),
        episode=torch.arange(windows),
        train=torch.arange(windows) < 16,
        target_names=["fixed_x", "action_y", "fixed_y", "action_x"],
        target_angle=[False] * 4,
        target_group=["state"] * 4,
        predicted_z=torch.tensor(predicted, dtype=torch.float32),
    )
    dots = {"action": ["action_x", "action_y"], "stationary": ["fixed_x", "fixed_y"]}
    result = suite.run(lat, [{"name": "rollout_probe", "targets": dots}])["rollout_probe"]

    centre_fixed = np.sqrt(((test_fixed - 0.5) ** 2).sum(-1).mean())
    centre_action = np.sqrt(((test_action - 0.5) ** 2).sum(-1).mean())
    np.testing.assert_allclose(result["action"]["mean_rmse"], 0.0, atol=1e-5)
    np.testing.assert_allclose(
        result["action"]["center_control"]["mean_rmse"], centre_action, rtol=1e-5
    )
    np.testing.assert_allclose(result["stationary"]["mean_rmse"], centre_fixed, rtol=1e-4)
    np.testing.assert_allclose(result["stationary"]["r"], 1.0, rtol=1e-4)
    np.testing.assert_allclose(
        result["average"]["r"], centre_fixed / (centre_action + centre_fixed), rtol=1e-4
    )


def test_reference_probe_uses_full_windows_and_pooled_groups(monkeypatch):
    # One incomplete train window must be dropped; a constant group has undefined NMSE.
    from insight.metrics import reference_probe as reference

    def zero_head(kind, dim, outputs):
        head = torch.nn.Linear(dim, outputs)
        torch.nn.init.zeros_(head.weight)
        torch.nn.init.zeros_(head.bias)
        return head

    monkeypatch.setattr(reference, "_head", zero_head)
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda self: None)

    z = torch.arange(6 * 3, dtype=torch.float32).reshape(6, 3, 1)
    target = torch.cat((z, torch.ones_like(z)), dim=2)
    valid = torch.ones(6, 3, dtype=torch.bool)
    valid[2, -1] = False
    lat = Latents(
        z=z,
        action=z,
        valid=valid,
        target=target,
        episode=torch.arange(6),
        train=torch.tensor([True, True, True, True, False, False]),
        target_names=["varying", "constant"],
        target_angle=[False, False],
        target_group=["state", "state"],
        predicted_z=z,
        history=1,
    )
    result = reference.reference_probe(
        lat,
        {"varying": ["varying"], "constant": ["constant"], "overlap": ["varying"]},
        2,
        kinds=["linear"],
        batch_size=2,
        device="cpu",
        precision="fp32",
    )
    assert result["counts"]["train"] == {"usable": 3, "selected": 3, "used": 2, "dropped": 1}
    assert np.isnan(result["scores"]["rollout"]["linear"]["constant"])
    scores = result["scores"]["rollout"]["linear"]
    assert scores["varying"] == pytest.approx(91.0)
    assert scores["avg"] == pytest.approx(91.4)
    assert result["seed"] == 0
    with pytest.raises(ValueError, match="requires history 3"):
        reference.reference_probe(lat, {"varying": ["varying"]}, 2, required_history=3)


def test_cached_latents_reject_unverified_identity(tmp_path):
    from omegaconf import OmegaConf

    from scripts.measure import get_latents

    z = torch.zeros(1, 1, 1)
    lat = Latents(
        z=z,
        action=z,
        valid=torch.ones(1, 1, dtype=torch.bool),
        target=z,
        episode=torch.zeros(1),
        train=torch.ones(1, dtype=torch.bool),
        target_names=["one"],
        target_angle=[False],
        target_group=["state"],
    )
    path = tmp_path / "latents.pt"
    lat.save(path)
    cfg = OmegaConf.create({"latents_path": str(path), "embedding": "projector"})
    with pytest.raises(ValueError, match="legacy or does not match"):
        get_latents(cfg, None, None, None, None, None, {"version": 1})
    lat.provenance = {"identity": {"version": 1, "seed": 7}}
    lat.save(path)
    assert torch.equal(
        get_latents(cfg, None, None, None, None, None, {"version": 1, "seed": 7}).z, z
    )
    with pytest.raises(ValueError, match="legacy or does not match"):
        get_latents(cfg, None, None, None, None, None, {"version": 1, "seed": 8})


def test_shuffled_rollouts_use_each_split_once_with_paired_randomness():
    """A split boundary or final singleton must not leak or reuse donor windows."""
    from insight.metrics.data import windows_loader

    class RandomTranslate(Translate):
        def forward(self, emb, act_emb):
            return emb + act_emb + torch.rand_like(emb)

    class Dataset:
        frameskip = 1

        def __init__(self, count, base):
            self.lengths = np.full(count, 3)
            self.offsets = np.arange(count) * 3
            self.clip_indices = [(i, 0) for i in range(count)]
            self.base = base

        def get_col_data(self, name):
            return np.repeat(np.arange(len(self.lengths)) + self.base, 3)

        def load_chunk(self, episodes, starts, ends):
            value = float(episodes[0] + self.base)
            return [{"pixels": torch.full((3, 1, 1, 1), value), "action": torch.zeros(3, 1)}]

    spec = SimpleNamespace(column="value", name="value", get=lambda key, default: default)
    measure = SimpleNamespace(columns=[], targets=[spec])
    w = SimpleNamespace(
        n_train=4,
        n_val=3,
        frames=3,
        min_frames=3,
        start="episode_start",
        batch_size=3,
        num_workers=0,
        rollout=True,
        shuffled=True,
    )
    loader, targets, _, split = windows_loader(
        Dataset(4, 0), Dataset(3, 10), ["pixels"], measure, w, 0
    )
    starts = torch.tensor(targets[:, 0, 0], dtype=torch.float32)
    assert split.tolist() == [True] * 4 + [False] * 3
    model = LeWM(PixelEncoder(), RandomTranslate(), torch.nn.Identity())
    result = extract(model, loader, Passthrough(), rollout=True)
    delta = result["shuffled_z"] - result["predicted_z"]
    torch.testing.assert_close(delta, delta[:, :1].expand_as(delta), atol=3e-6, rtol=0)
    donor = starts + delta[:, 0, 0]
    torch.testing.assert_close(donor[:4].sort().values, starts[:4].sort().values)
    torch.testing.assert_close(donor[4:].sort().values, starts[4:].sort().values)
    assert (delta[:, 0] != 0).all()
    with pytest.raises(ValueError, match="at least two train windows"):
        windows_loader(Dataset(0, 0), Dataset(3, 10), ["pixels"], measure, w, 0)


def test_transfer_probe_excludes_history_padding_and_uses_matched_successors():
    """Mixing frames, labels or split sides can silently misstate readout transfer."""
    values = torch.arange(10, dtype=torch.float64)[:, None, None].expand(-1, 4, -1).clone()
    real = values.clone()
    predicted = values + 10
    target = values.clone()
    real[:, :2] = -1000
    predicted[:, :2] = -2000
    target[:, :2] = 3000
    valid = torch.ones(10, 4, dtype=torch.bool)
    valid[1, 3] = valid[8, 3] = False
    lat = Latents(
        z=real,
        predicted_z=predicted,
        action=values,
        target=target,
        valid=valid,
        episode=torch.arange(10),
        train=torch.arange(10) < 6,
        target_names=["height"],
        target_angle=[False],
        target_group=["state"],
        history=2,
        provenance={"split_files": ["train", "held"]},
    )
    score = suite.run(lat, [{"name": "transfer_probe", "target": "height", "horizon": 2}])[
        "transfer_probe"
    ]
    assert (score["n_train"], score["n_test"]) == (5, 3)
    assert score["train_windows"] == [0, 2, 3, 4, 5]
    assert score["test_windows"] == [6, 7, 9]
    assert score["scores"]["real_on_real"]["mae"] < 1e-10
    assert score["scores"]["real_on_forecast"]["mae"] == pytest.approx(10)
    assert score["scores"]["forecast_on_forecast"]["mae"] < 1e-10


def test_transfer_split_checks_episodes_within_the_same_file(tmp_path):
    from insight.metrics.data import split_identity

    first = tmp_path / "first.h5"
    second = tmp_path / "second.h5"
    first.touch()
    second.touch()

    def loader(a, b):
        return SimpleNamespace(
            dataset=SimpleNamespace(
                datasets=[
                    SimpleNamespace(ds=SimpleNamespace(h5_path=a), windows=[(0, 0, 3)]),
                    SimpleNamespace(ds=SimpleNamespace(h5_path=b), windows=[(0, 0, 3)]),
                ]
            )
        )

    with pytest.raises(ValueError, match="disjoint fit and held episodes"):
        split_identity(loader(first, first))
    assert split_identity(loader(first, second)) == [str(first), str(second)]
