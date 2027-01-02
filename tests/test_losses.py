from functools import partial
from pathlib import Path
from types import SimpleNamespace

import h5py
import pytest
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from stable_pretraining.data import dataset_stats, gpu_transforms
from stable_worldmodel.wm.lewm import LeWM
from stable_worldmodel.wm.lewm.module import MLP
from stable_worldmodel.wm.loss import SIGReg
from torch.utils.data import DataLoader, default_collate
from toy import build_toy_tworoom

from insight.data.build import build
from insight.data.collect import collect
from insight.data.frames import Frames
from insight.envs.dino import LAMP
from insight.losses.reconstruction import reconstruction
from insight.policies.bernoulli import Bernoulli

B, T, D = 6, 5, 4
CONFIGS = Path(__file__).parents[1] / "configs"


class SumPredictor(torch.nn.Module):
    """A predictor stand-in: its prediction adds the action conditioning to the embedding."""

    num_frames = 1

    def __init__(self, dim):
        super().__init__()
        self.linear = torch.nn.Linear(dim, dim)

    def forward(self, emb, act_emb):
        return self.linear(emb + act_emb)


def recon_module():
    """A LeWM stand-in whose encoder returns fixed embeddings and whose decoder reads them linearly."""
    first = torch.randn(B, 1, D, requires_grad=True)
    rest = torch.randn(B, T - 1, D, requires_grad=True)
    predictor = SumPredictor(D)
    pred_proj = MLP(
        input_dim=D, hidden_dim=2 * D, output_dim=D, norm_fn=partial(torch.nn.BatchNorm1d)
    )
    action_encoder = torch.nn.Linear(D, D)
    model = SimpleNamespace(
        encode=lambda info: {
            **info,
            "emb": first if info["pixels"].shape[1] == 1 else torch.cat([first, rest], 1),
            "act_emb": action_encoder(info["action"]) if "action" in info else None,
        },
        predict=lambda emb, act_emb: LeWM.predict(model, emb, act_emb),
        predictor=predictor,
        pred_proj=pred_proj,
        action_encoder=action_encoder,
    )
    model.rollout = lambda info, actions: LeWM.rollout(model, info, actions)
    module = SimpleNamespace(
        model=model,
        decoder=torch.nn.Sequential(torch.nn.Linear(D, 12), torch.nn.Unflatten(1, (3, 2, 2))),
        sigreg=SIGReg(knots=5, num_proj=8),
        log_dict=lambda *a, **k: None,
    )
    batch = {"pixels": torch.randn(B, T, 3, 2, 2), "action": torch.randn(B, T, D)}
    return module, batch, first, rest


def test_reconstruction_trains_the_encoder_through_the_rollout_of_the_first_frame():
    """Only the first frame's embedding enters the rollout, and it stays in the graph. LeWM's rollout
    detaches an embedding it encodes itself, which would leave the encoder untrained, and a rollout fed
    later embeddings would be teacher-forced; both would train without error."""
    module, batch, first, rest = recon_module()
    output = reconstruction(module, batch, "fit")

    grad_first, grad_rest = torch.autograd.grad(output["loss"], [first, rest], allow_unused=True)
    assert grad_first.abs().sum() > 0
    assert grad_rest is None


def test_reconstruction_own_weight_adds_every_frames_own_pixel_error():
    """The own-frame term must enter the loss at its weight and train the encoder through each frame's
    own embedding. One left out of the loss or decoded from a detached embedding would train and log
    exactly like the working one, as would one over fewer than all frames of the window."""
    module, batch, first, rest = recon_module()
    output = reconstruction(module, batch, "fit", own_weight=2.0)

    emb = torch.cat([first, rest], 1)
    own_pixels = module.decoder(emb.flatten(0, 1)).float()
    expected_own = (own_pixels - batch["pixels"].flatten(0, 1).float()).pow(2).mean()
    torch.testing.assert_close(output["own_pixel_loss"], expected_own)
    torch.testing.assert_close(output["loss"], output["pixel_loss"] + 2.0 * expected_own)
    grad_first, grad_rest = torch.autograd.grad(output["loss"], [first, rest])
    assert grad_first.abs().sum() > 0
    assert grad_rest.abs().sum() > 0


def test_reconstruction_step_weight_scores_t_against_t_plus_one_and_trains_only_the_encoder():
    """The one-step term decodes the prediction made from frame t and scores it against frame t + 1,
    and its gradient reaches the embedding of every frame but the last and every decoder parameter,
    but none of the predictor, the prediction head or the action encoder. A wrong pairing, detached
    source embeddings, or a gradient that let the term reshape the map it runs on would all train
    without error; the frames are constants naming their index, so a wrong pairing changes the loss."""
    module, batch, first, rest = recon_module()
    batch["pixels"] = torch.arange(T).reshape(1, T, 1, 1, 1).expand(B, T, 3, 2, 2).float()
    output = reconstruction(module, batch, "fit", step_weight=2.0)

    emb = torch.cat([first, rest], 1)
    act_emb = module.model.action_encoder(batch["action"])
    pred = module.model.predict(emb[:, :-1], act_emb[:, :-1])
    expected_step = torch.stack(
        [
            (module.decoder(pred[:, t]) - batch["pixels"][:, t + 1]).pow(2).mean()
            for t in range(T - 1)
        ]
    ).mean()
    torch.testing.assert_close(output["step_pixel_loss"], expected_step)
    torch.testing.assert_close(output["loss"], output["pixel_loss"] + 2.0 * expected_step)

    step = output["step_pixel_loss"]
    grad_first, grad_rest = torch.autograd.grad(step, [first, rest], retain_graph=True)
    assert grad_first.abs().sum() > 0
    assert (grad_rest[:, :-1].flatten(2).abs().sum(-1) > 0).all()
    assert grad_rest[:, -1].abs().sum() == 0
    decoder_grads = torch.autograd.grad(step, module.decoder.parameters(), retain_graph=True)
    assert all(g.abs().sum() > 0 for g in decoder_grads)
    path = [
        *module.model.predictor.parameters(),
        *module.model.pred_proj.parameters(),
        *module.model.action_encoder.parameters(),
    ]
    assert all(g is None or not g.any() for g in torch.autograd.grad(step, path, allow_unused=True))


def rssm_module(zero_init_z=False):
    from stable_worldmodel.wm.lewm.module import Embedder, Predictor

    from insight.models.rssm import RSSMLeWM

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(12, D)

        def forward(self, pixels, interpolate_pos_encoding=True):
            return SimpleNamespace(last_hidden_state=self.linear(pixels.flatten(1))[:, None])

    model = RSSMLeWM(
        embed_dim=D,
        min_var=0.1,
        zero_init_z=zero_init_z,
        encoder=Encoder(),
        predictor=Predictor(
            num_frames=1, depth=1, heads=1, mlp_dim=8, input_dim=D, hidden_dim=D, dim_head=D
        ),
        action_encoder=Embedder(input_dim=2, emb_dim=D),
    )
    # The predictor's modulation layers start at zero, which blocks any gradient through its conditioning.
    for p in model.predictor.parameters():
        if not p.any():
            torch.nn.init.normal_(p, std=0.1)
    decoder = torch.nn.Sequential(torch.nn.Linear(2 * D, 12), torch.nn.Unflatten(1, (3, 2, 2)))
    return SimpleNamespace(
        model=model,
        decoder=decoder,
        sigreg=SIGReg(knots=5, num_proj=8),
        global_step=0,
        log=lambda *a, **k: None,
        log_dict=lambda *a, **k: None,
    )


def rssm_posterior_grad(free_nats, kl_floor_over="dims_mean", reparameterize=True):
    from insight.losses.reconstruction_rssm import reconstruction_rssm

    torch.manual_seed(0)
    module = rssm_module()
    batch = {"pixels": torch.randn(B, 4, 3, 2, 2), "action": torch.randn(B, 4, 2)}
    output = reconstruction_rssm(
        module,
        batch,
        "fit",
        free_nats=free_nats,
        kl_floor_over=kl_floor_over,
        reparameterize=reparameterize,
    )
    output["loss"].backward()
    params = module.model.posterior_mu.parameters()
    grads = [torch.zeros_like(p) if p.grad is None else p.grad for p in params]
    return torch.cat([g.flatten() for g in grads]), output["kl_loss"]


def test_rssm_reconstruction_reaches_the_posterior_heads():
    """A floor above the KL removes its gradient, so the posterior learns only through reparameterized
    samples; with ``.sample()``, as in Sobal et al.'s code, it gets no gradient and keeps its initialization."""
    grad, _ = rssm_posterior_grad(free_nats=1e6)
    assert grad.abs().sum() > 0
    grad, _ = rssm_posterior_grad(free_nats=1e6, reparameterize=False)
    assert grad.abs().sum() == 0


def test_rssm_floor_over_dims_sum_leaves_the_floor_below_the_summed_kl():
    """The KL's own gradient is the change in the heads' gradient when the floor moves from above it to
    ``free_nats``. A floor between the per-dimension mean and the sum over dimensions must pass the sum's
    gradient and block the mean's; reading the mean for ``dims_sum`` would keep the heads untrained."""
    baseline, _ = rssm_posterior_grad(free_nats=1e6)
    _, kl_mean = rssm_posterior_grad(free_nats=0.0)
    floor = 2 * kl_mean.item()

    def kl_grad(kl_floor_over):
        grad, _ = rssm_posterior_grad(free_nats=floor, kl_floor_over=kl_floor_over)
        return (grad - baseline).abs().sum()

    assert kl_grad("dims_mean") == 0
    assert kl_grad("dims_sum") > 0


def test_rssm_zero_init_z_adds_nothing_to_the_conditioning():
    """``zero_init_z`` must reach ``z_proj``; otherwise ``z`` enters the predictor as untrained noise."""
    module = rssm_module(zero_init_z=True)
    assert module.model.z_proj(torch.randn(B, D)).abs().sum() == 0


def sequence_module(first, rest, actions, step=0):
    """A LeWM stand-in whose encoder returns fixed embeddings and whose predictor mixes in the action."""
    # The same predictor weights on every call, so two calls differ only by their inputs.
    predictor = torch.nn.Linear(D, D)
    with torch.no_grad():
        predictor.weight.copy_(torch.eye(D) * 0.9)
        predictor.bias.zero_()
    model = SimpleNamespace(
        encode=lambda info: {**info, "emb": torch.cat([first, rest], 1), "act_emb": info["action"]},
        predict=lambda emb, act_emb: predictor(emb + act_emb),
        action_encoder=torch.nn.Identity(),
    )
    model.rollout = lambda info, actions, history_size: LeWM.rollout(
        model, info, actions, history_size
    )
    module = SimpleNamespace(
        model=model,
        sigreg=SIGReg(knots=5, num_proj=8),
        log_dict=lambda *a, **k: None,
        log=lambda *a, **k: None,
        trainer=SimpleNamespace(global_step=step, estimated_stepping_batches=10),
    )
    batch = {"pixels": torch.randn(B, T, 3, 2, 2), "action": actions}
    return module, batch


def test_multistep_lewm_trains_through_the_rollout_of_the_first_frame():
    """The last step's error must reach the first frame's embedding through every earlier prediction. A
    rollout that detached the first embedding or fed observed embeddings would train without error."""
    from insight.losses.lewm import lewm_sequence

    torch.manual_seed(0)
    first = torch.randn(B, 1, D, requires_grad=True)
    rest = torch.randn(B, T - 1, D, requires_grad=True)
    module, batch = sequence_module(first, rest, torch.randn(B, T, D))
    rollout, captured = module.model.rollout, {}

    def capture(info, actions, history_size):
        captured.update(rollout(info, actions, history_size))
        return captured

    module.model.rollout = capture
    lewm_sequence(
        module, batch, "fit", history_size=1, num_preds=T - 1, sigreg_weight=0.0, rollout=True
    )
    pred = captured["predicted_emb"][:, 0, 1:]
    last_error = (pred[:, -1] - rest[:, -1]).pow(2).sum()
    grad_first, grad_rest = torch.autograd.grad(last_error, [first, rest])
    assert grad_first.abs().sum() > 0
    # Only the target of the last step, not the inputs of earlier steps, comes from the later frames.
    assert grad_rest[:, :-1].abs().sum() == 0


def test_grounded_scores_each_prediction_and_trains_only_reset_frames():
    """The pixel term decodes prediction t and scores it against frame t. A prediction scored against
    another frame, or a target window off by one, would train without error."""
    from insight.losses.lewm import lewm_grounded

    torch.manual_seed(0)
    first = torch.randn(B, 1, D, requires_grad=True)
    rest = torch.randn(B, T - 1, D, requires_grad=True)
    actions = torch.randn(B, T, D)
    module, batch = sequence_module(first, rest, actions)
    module.decoder = torch.nn.Sequential(torch.nn.Linear(D, 12), torch.nn.Unflatten(1, (3, 2, 2)))
    output = lewm_grounded(
        module,
        batch,
        "fit",
        history_size=1,
        num_preds=T - 1,
        sigreg_weight=0.0,
        beta=2.0,
        latent_weight=0.4,
        reset_schedule=[[0, 2]],
    )
    emb = torch.cat([first, rest], 1)
    starts = module.model.predict(emb[:, ::2][:, :2], actions[:, ::2][:, :2])
    next_steps = module.model.predict(starts, actions[:, 1::2])
    pred = torch.stack([starts, next_steps], dim=2).flatten(1, 2)
    expected = (
        (module.decoder(pred.flatten(0, 1)) - batch["pixels"][:, 1:].flatten(0, 1)).pow(2).mean()
    )
    torch.testing.assert_close(output["pixel_loss"], expected, rtol=1e-5, atol=1e-7)
    expected_latent = (pred - emb[:, 1:]).pow(2).mean()
    torch.testing.assert_close(output["loss"], 0.4 * expected_latent + 2.0 * expected)
    grad_first, grad_rest = torch.autograd.grad(output["pixel_loss"], [first, rest])
    assert grad_first.abs().sum() > 0
    # With four predictions k = 2 restarts at frames 0 and 2 only; frame 4 ends the window and never
    # restarts a rollout, so its embedding stays out of the graph.
    assert grad_rest[:, 1].abs().sum() > 0  # frame 2
    assert grad_rest[:, [0, 2, 3]].abs().sum() == 0  # frames 1, 3 and 4


def test_future_pixels_scores_each_prediction_against_the_frame_num_preds_later():
    """Prediction t, made from the context up to frame t, is decoded and scored against frame
    t + num_preds, and the pixel term's gradient reaches only the context frames, never the frames that
    are only targets. Targets off by one would train without error, as would a decoder fed the target
    frames' embeddings."""
    from insight.losses.lewm import lewm_future_pixels

    history, num_preds = 3, 2
    frames = history + num_preds
    first = torch.randn(B, 1, D, requires_grad=True)
    rest = torch.randn(B, frames - 1, D, requires_grad=True)
    module, batch = sequence_module(first, rest, torch.randn(B, frames, D))
    batch["pixels"] = torch.randn(B, frames, 3, 2, 2)
    module.decoder = torch.nn.Sequential(torch.nn.Linear(D, 12), torch.nn.Unflatten(1, (3, 2, 2)))
    options = {"history_size": history, "num_preds": num_preds, "sigreg_weight": 0.0, "beta": 2.0}
    output = lewm_future_pixels(module, batch, "fit", latent_weight=0.0, **options)
    emb = torch.cat([first, rest], 1)
    pred = module.model.predict(emb[:, :history], batch["action"][:, :history])
    expected = torch.stack(
        [
            (module.decoder(pred[:, t]) - batch["pixels"][:, t + num_preds]).pow(2).mean()
            for t in range(history)
        ]
    ).mean()
    torch.testing.assert_close(output["pixel_loss"], expected, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(output["loss"], 2.0 * expected, rtol=1e-5, atol=1e-7)

    grad_first, grad_rest = torch.autograd.grad(output["loss"], [first, rest])
    assert grad_first.abs().sum() > 0
    assert (grad_rest[:, : history - 1].flatten(2).abs().sum(-1) > 0).all()
    assert grad_rest[:, history - 1 :].abs().sum() == 0

    batch["target_pixels"] = batch["pixels"] + 1
    independent = lewm_future_pixels(module, batch, "fit", latent_weight=0.4, **options)
    independent_expected = torch.stack(
        [
            (module.decoder(pred[:, t]) - batch["target_pixels"][:, t + num_preds]).pow(2).mean()
            for t in range(history)
        ]
    ).mean()
    torch.testing.assert_close(independent["pixel_loss"], independent_expected)
    torch.testing.assert_close(independent["observed_pixel_loss"], expected)
    torch.testing.assert_close(independent["pred_loss"], (pred - emb[:, num_preds:]).pow(2).mean())
    del batch["target_pixels"]

    hybrid = lewm_future_pixels(module, batch, "fit", latent_weight=0.4, **options)
    expected_latent = (pred - emb[:, num_preds:]).pow(2).mean()
    torch.testing.assert_close(hybrid["loss"], 0.4 * expected_latent + 2.0 * expected)

    # A missing stop-gradient leaves every loss unchanged. Overlapping frames must still
    # receive the predictor gradient even when their target contribution is removed.
    detached = lewm_future_pixels(
        module, batch, "fit", latent_weight=0.4, detach_target=True, **options
    )
    torch.testing.assert_close(detached["loss"], hybrid["loss"])
    coupled_grad = torch.autograd.grad(hybrid["loss"], rest)[0]
    detached_grad = torch.autograd.grad(detached["loss"], rest)[0]
    target_only = (pred.detach() - emb[:, num_preds:]).square().mean()
    target_grad = torch.autograd.grad(0.4 * target_only, rest)[0]
    torch.testing.assert_close(coupled_grad - detached_grad, target_grad)


def test_observed_lewm_predicts_each_frame_from_the_one_before_only():
    """The observed-frame control must see one frame per prediction; a predictor given the whole window
    would attend to earlier frames and change the context as well as the horizon."""
    from insight.losses.lewm import lewm_sequence

    emb = torch.arange(T, dtype=torch.float32).view(1, T, 1).expand(B, T, D)
    module, batch = sequence_module(emb[:, :1], emb[:, 1:], torch.zeros(B, T, D))
    module.model.predict = lambda emb, act_emb: emb.cumsum(dim=1)
    result = lewm_sequence(
        module, batch, "fit", history_size=1, num_preds=T - 1, sigreg_weight=0.0, rollout=False
    )
    torch.testing.assert_close(result["pred_loss"], torch.tensor(1.0))


def test_reset_schedule_restarts_the_rollout_from_observed_frames_on_its_steps():
    """With k = 2 the rollout restarts at frames 0, 2, ... and each other prediction continues from the one
    before; a schedule that restarted off by one, or ignored the step, would score other predictions."""
    from insight.losses.lewm import lewm_sequence

    torch.manual_seed(0)
    emb, actions = torch.randn(B, T, D), torch.randn(B, T, D)
    schedule = [[0, 1], [0.5, 2], [0.8, 4]]

    def pred_loss(step):
        module, batch = sequence_module(emb[:, :1], emb[:, 1:], actions, step)
        return lewm_sequence(
            module,
            batch,
            "fit",
            history_size=1,
            num_preds=T - 1,
            sigreg_weight=0.0,
            rollout=True,
            reset_schedule=schedule,
        )["pred_loss"], module.model.predict

    def expected(predict, k):
        pred = []
        for t in range(T - 1):
            previous = emb[:, t] if t % k == 0 else pred[-1]
            pred.append(predict(previous[:, None], actions[:, t, None])[:, 0])
        return (torch.stack(pred, 1) - emb[:, 1:]).pow(2).mean()

    with torch.no_grad():
        for step, k in ((0, 1), (5, 2), (9, 4)):
            loss, predict = pred_loss(step)
            assert torch.allclose(loss, expected(predict, k)), step


def loss_module(*overrides):
    """The model, loss modules and forward a loss config wires, as scripts/train.py builds them."""
    torch.manual_seed(0)
    with initialize_config_dir(str(CONFIGS), version_base=None):
        cfg = compose(
            "train", overrides=["model.action_encoder.input_dim=2", "img_size=28", *overrides]
        )
    models = {"model": instantiate(cfg.model)}
    models |= {name: instantiate(c) for name, c in cfg.loss.modules.items()}
    models |= {name: instantiate(c) for name, c in cfg.loss.regularizers.items()}
    module = SimpleNamespace(**models, log=lambda *a, **k: None, log_dict=lambda *a, **k: None)
    batch = {"pixels": torch.randn(2, 4, 3, 28, 28), "action": torch.randn(2, 4, 2)}
    return module, batch, cfg, instantiate(cfg.loss.forward)


def test_motionjepa_trains_both_branches_on_signed_differences_of_consecutive_frames():
    """The difference terms must score the encoded signed difference of frames t and t + 1 against the
    prediction from that pair's two embeddings, with gradient on both sides of every pair. An auxiliary
    term left out of the loss, a detached target or source embedding, or a pairing off by one would train
    and log without error."""
    module, batch, cfg, forward = loss_module("loss=motionjepa")
    output = forward(module, batch, "fit")

    emb = output["emb"]
    # The differences as the method defines them: frame t + 1 minus frame t, resized to the difference
    # encoder's input size, embedded at its CLS token and projected.
    diffs = torch.stack(
        [
            batch["pixels"][:, t + 1] - batch["pixels"][:, t]
            for t in range(batch["pixels"].shape[1] - 1)
        ],
        1,
    )
    size = module.diff_encoder.config.image_size
    frames = F.interpolate(diffs.flatten(0, 1), (size, size), mode="bilinear", align_corners=False)
    cls = module.diff_encoder(frames, interpolate_pos_encoding=True).last_hidden_state[:, 0]
    expected_diff = module.diff_projector(cls).unflatten(0, diffs.shape[:2])
    pairs = torch.stack(
        [
            module.diff_predictor(emb[:, t : t + 1], emb[:, t + 1 : t + 2])[:, 0]
            for t in range(diffs.shape[1])
        ],
        1,
    )
    expected_diff_pred = (pairs - expected_diff).pow(2).mean()
    torch.testing.assert_close(output["diff_pred_loss"], expected_diff_pred)
    weights = cfg.loss.forward
    torch.testing.assert_close(
        output["loss"],
        output["pred_loss"]
        + weights.sigreg_weight * output["sigreg_loss"]
        + weights.diff_pred_weight * expected_diff_pred
        + weights.diff_sigreg_weight * output["diff_sigreg_loss"],
    )

    grad = torch.autograd.grad(output["diff_pred_loss"], emb, retain_graph=True)[0]
    assert (grad.abs().sum((0, 2)) > 0).all()  # every frame enters through one side of its pair
    assert all(
        g.abs().sum() > 0
        for g in torch.autograd.grad(
            output["diff_pred_loss"], module.diff_projector.parameters(), retain_graph=True
        )
    )
    assert any(
        g.abs().sum() > 0
        for g in torch.autograd.grad(
            output["diff_pred_loss"], module.diff_encoder.parameters(), retain_graph=True
        )
    )
    grad = torch.autograd.grad(output["pred_loss"], emb)[0]
    assert grad[:, 0].abs().sum() > 0  # the main prediction reads the first frame's embedding
    assert grad[:, -1].abs().sum() > 0  # and its target stays in the graph


def test_inverse_dynamics_scores_action_t_on_the_pair_t_t_plus_one_and_trains_every_frame():
    """The head must read frames t and t + 1 and be scored against action t, with the window's last action
    unused, and the term must reach the embedding of every frame, both as the start and as the end of a
    pair. A pairing off by one or a detached end would train and log without error."""
    module, batch, cfg, forward = loss_module(
        "+experiment=inverse_dynamics/lewm_idm", "loss.forward.inverse_weight=0.4"
    )
    action = batch["action"].clone()
    output = forward(module, batch, "fit")

    emb = output["emb"]
    expected = torch.stack(
        [
            (module.inverse_head(emb[:, t], emb[:, t + 1]) - action[:, t]).pow(2).mean()
            for t in range(emb.shape[1] - 1)
        ]
    ).mean()
    torch.testing.assert_close(output["inverse_loss"], expected)
    torch.testing.assert_close(
        output["loss"],
        output["pred_loss"]
        + cfg.loss.forward.sigreg_weight * output["sigreg_loss"]
        + 0.4 * expected,
    )
    grad = torch.autograd.grad(output["inverse_loss"], emb)[0]
    assert (grad.abs().sum((0, 2)) > 0).all()


def test_inverse_view_shows_the_paired_lamp_to_the_inverse_head_alone(tmp_path):
    """A lamp read from another row or split, swapped views or a detached second pass would train without
    error. Training and validation reuse episode ids here, so a lookup across splits reads other rows."""
    module, _, cfg, forward = loss_module(
        "+experiment=dino/lewm_idm_view",
        f"paths.data={tmp_path}",
        "img_size=112",  # the hearts display does not fit a 28 px frame
        "model.action_encoder.input_dim=1",
        "data.frames.kwargs.lamp=coupled",
        "data.dataset.name=train_coupled.h5",
        "data.split.val.name=val_coupled.h5",
    )
    spec = OmegaConf.to_container(cfg.data.frames, resolve=True)
    ids = OmegaConf.to_container(cfg.data.ids, resolve=True)
    frames = {}
    for mode in ("coupled", "replay"):
        frames[mode] = Frames({**spec, "kwargs": {**spec["kwargs"], "lamp": mode}}, ids)
        for seed, split in enumerate(("train", "val")):
            path = tmp_path / "datasets" / f"{split}_{mode}.h5"
            collect(path, frames[mode], Bernoulli(), 4, 8, seed, 0, 4)
    normalize = gpu_transforms.GPUNormalize(
        **dataset_stats.ImageNet, source="pixels", target="pixels"
    )

    batches = []
    for split, ds in zip(("val", "train"), reversed(build(cfg.data, seed=0)), strict=True):
        states = {}
        for mode in frames:
            with h5py.File(tmp_path / "datasets" / f"{split}_{mode}.h5") as f:
                states[mode] = torch.from_numpy(f["state"][:])
        # Interior clips whose first frame already shows another lamp.
        first = {
            i: ds.offsets[ep] + start for i, (ep, start) in enumerate(ds.clip_indices) if start
        }
        picks = [
            i
            for i, row in first.items()
            if states["coupled"][row, LAMP] != states["replay"][row, LAMP]
        ][:2]
        batch = ds.gpu_transform(default_collate([ds[i] for i in picks]))
        for key, mode in (("pixels", "coupled"), ("inverse_pixels", "replay")):
            rows = torch.stack([states[mode][first[i] : first[i] + 4] for i in picks])
            expected = normalize(frames[mode]({"state": rows}))["pixels"]
            torch.testing.assert_close(batch[key], expected)
        assert not torch.equal(batch["pixels"][:, 0], batch["inverse_pixels"][:, 0])
        batches.append(batch)

    batch = batches[-1]
    pixels, view = (batch[key].requires_grad_() for key in ("pixels", "inverse_pixels"))
    action = batch["action"].clone()
    embeddings = []
    hook = module.model.projector.register_forward_hook(
        lambda _, __, out: embeddings.append(out.unflatten(0, action.shape[:2]))
    )
    output = forward(module, batch, "fit")
    hook.remove()
    _, paired = embeddings
    expected = torch.stack(
        [
            (module.inverse_head(paired[:, t], paired[:, t + 1]) - action[:, t]).pow(2).mean()
            for t in range(3)
        ]
    ).mean()
    torch.testing.assert_close(output["inverse_loss"], expected)

    def grads(loss, inputs):
        return torch.autograd.grad(loss, inputs, retain_graph=True, allow_unused=True)

    to_pixels, to_view = grads(output["inverse_loss"], [pixels, view])
    assert to_pixels is None
    assert (to_view.abs().sum((0, 2, 3, 4)) > 0).all()
    rest = output["pred_loss"] + cfg.loss.forward.sigreg_weight * output["sigreg_loss"]
    torch.testing.assert_close(
        output["loss"], rest + cfg.loss.forward.inverse_weight * output["inverse_loss"]
    )
    to_pixels, to_view = grads(rest, [pixels, view])
    assert to_view is None
    assert (to_pixels.abs().sum((0, 2, 3, 4)) > 0).all()
    for part in (module.model.encoder, module.model.projector, module.inverse_head):
        shared = grads(output["inverse_loss"], list(part.parameters()))
        assert any(g is not None and g.abs().sum() > 0 for g in shared)

    with h5py.File(tmp_path / "datasets" / "val_replay.h5", "r+") as f:
        f["action"][1] = 1 - f["action"][1]
    with pytest.raises(ValueError, match="'action' beyond the lamp"):
        build(cfg.data, seed=0)


def test_displacement_inverse_dynamics_uses_next_minus_current_and_aligned_action():
    """Reversed displacement or an off-by-one target silently trains a different objective."""
    module, batch, _, forward = loss_module("+experiment=inverse_dynamics/lewm_displacement")
    dim = module.inverse_head.net[0].in_features
    module.inverse_head.net = torch.nn.Linear(dim, 2, bias=False)
    with torch.no_grad():
        module.inverse_head.net.weight.zero_()
        module.inverse_head.net.weight[0, 0] = 1
        module.inverse_head.net.weight[1, 1] = 1
    output = forward(module, batch, "fit")
    emb = output["emb"]
    expected = sum(
        (emb[b, t + 1, k] - emb[b, t, k] - batch["action"][b, t, k]) ** 2
        for b in range(emb.shape[0])
        for t in range(emb.shape[1] - 1)
        for k in range(2)
    ) / (emb.shape[0] * (emb.shape[1] - 1) * 2)
    torch.testing.assert_close(output["inverse_loss"], expected)
    grad = torch.autograd.grad(output["inverse_loss"], emb)[0]
    assert (grad.abs().sum((0, 2)) > 0).all()


def test_pldm_temporal_covariance_ignores_offsets_that_do_not_vary_over_time():
    """The temporal terms read each sample's embeddings across time, so frames repeated over time have
    zero temporal covariance. Terms left with the time mean in them, as stable-worldmodel's ``PLDMLoss``
    computes them, would penalize each sample's offset and still train and log without error."""
    module, batch, _, forward = loss_module("+experiment=pldm/dino_optimized")
    batch["pixels"] = batch["pixels"][:, :1].expand_as(batch["pixels"])
    output = forward(module, batch, "fit")

    assert output["cov_t_loss"].abs() < 1e-6


def test_flat_sigreg_pools_all_frames_for_plain_and_inverse_lewm():
    """Per-time grouping would silently change the regularizer while both objectives still train."""
    for overrides in ([], ["+experiment=inverse_dynamics/lewm_idm"]):
        for flat in (False, True):
            options = ["loss.forward.sigreg_flat=true"] if flat else []
            module, batch, _, forward = loss_module(*overrides, *options)
            module.model.eval()
            torch.manual_seed(42)
            output = forward(module, batch, "fit")
            emb = output["emb"]
            if flat:
                expected_grouping = emb.flatten(0, 1).unsqueeze(0)
            else:
                expected_grouping = emb.transpose(0, 1)
            torch.manual_seed(42)
            expected = module.sigreg(expected_grouping)
            torch.testing.assert_close(output["sigreg_loss"], expected)


def test_motionjepa_tag_ablation_masks_only_difference_encoder_input():
    """Moving tag differences must not reach the difference encoder in the ablated arm."""
    module, _, cfg, forward = loss_module(
        "+experiment=dino/base",
        "img_size=112",
        "loss=motionjepa",
        "+nuisance=tag_dynamic",
        "loss.forward.mask_tag_diff=true",
    )
    spec = OmegaConf.to_container(cfg.data.frames, resolve=True)
    ids = OmegaConf.to_container(cfg.data.ids, resolve=True)
    clean_spec = {**spec, "nuisance": {}}
    rows = {
        "state": torch.zeros(2, 4, 14),
        "episode_idx": torch.tensor([[4] * 4, [9] * 4]),
        "step_idx": torch.arange(4).expand(2, -1),
        "action": torch.randn(2, 4, 2),
    }
    normalize = gpu_transforms.GPUNormalize(
        **dataset_stats.ImageNet, source="pixels", target="pixels"
    )
    clean = normalize(Frames(clean_spec, ids)({**rows}))["pixels"]
    batch = normalize(Frames(spec, ids)({**rows}))
    clean_diff = (clean[:, 1:] - clean[:, :-1]).flatten(0, 1)
    tagged_diff = (batch["pixels"][:, 1:] - batch["pixels"][:, :-1]).flatten(0, 1)
    assert (tagged_diff != clean_diff).any()
    original = batch["pixels"].clone()
    inputs = []
    hook = module.diff_encoder.register_forward_pre_hook(
        lambda _, args: inputs.append(args[0].clone())
    )
    forward(module, batch, "fit")
    hook.remove()
    torch.testing.assert_close(inputs[0], clean_diff, rtol=0, atol=0)
    torch.testing.assert_close(batch["pixels"], original)


def test_steady_difference_rejects_invalid_nuisance_selection():
    spec = {
        "nuisance": {
            "camera": {
                "_target_": "insight.data.nuisance.CameraBob",
                "amplitude": 4,
                "rate": 0.1,
                "seed": 0,
            }
        }
    }
    for selection in ("camera", ["camrea"], [1], {"camera": True}):
        with pytest.raises((TypeError, ValueError), match="steady_difference"):
            Frames({**spec, "steady_difference": selection}, {})


def test_motionjepa_camera_second_view_keeps_normalized_row_alignment(tmp_path):
    """The data transform must normalize the unshifted view and route its adjacent differences."""
    train = build_toy_tworoom(
        tmp_path,
        overrides=[
            "img_size=224",
            "+nuisance=camera_bob",
            "+data.frames.steady_difference=[camera]",
        ],
    )
    rows = next(iter(DataLoader(train, batch_size=2)))
    transform = train.dataset.gpu_transform
    frames = transform.transforms[0]
    clean = Frames({**frames.spec, "nuisance": {}, "steady_difference": []}, frames.ids)
    normalize = gpu_transforms.GPUNormalize(
        **dataset_stats.ImageNet, source="pixels", target="pixels"
    )
    expected = normalize(clean({**rows}))["pixels"]
    batch = transform({**rows})
    camera_only = Frames({**frames.spec, "steady_difference": []}, frames.ids)
    shifted = normalize(camera_only({**rows}))["pixels"]
    assert not torch.equal(shifted, expected)
    torch.testing.assert_close(batch["pixels"], shifted)

    batch["action"] = torch.zeros(2, expected.shape[1], 2)
    module, _, _, forward = loss_module(
        "img_size=224", "loss=motionjepa", "loss.modules.diff_encoder.image_size=224"
    )
    main_inputs, diff_inputs = [], []
    main_hook = module.model.encoder.register_forward_pre_hook(
        lambda _, args: main_inputs.append(args[0].clone())
    )
    diff_hook = module.diff_encoder.register_forward_pre_hook(
        lambda _, args: diff_inputs.append(args[0].clone())
    )
    forward(module, batch, "fit")
    main_hook.remove()
    diff_hook.remove()
    torch.testing.assert_close(main_inputs[0], batch["pixels"].flatten(0, 1))
    differences = torch.stack(
        [expected[:, t + 1] - expected[:, t] for t in range(expected.shape[1] - 1)], 1
    )
    torch.testing.assert_close(diff_inputs[0], differences.flatten(0, 1))
