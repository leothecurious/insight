"""The probe protocol of Gonzalez Laiz & Schneider (arXiv 2610.37588,
App. D), shared by every metric that decodes a target.

Inputs are standardized and targets stay in dataset units. Angles are fit as
(cos, sin), decoded with atan2 and scored by circular MAE. The error ratio
eps = 100 * MAE / MAE_control compares against an MLP from the true state to
shuffled targets, so 0 is exact decoding and 100 matches that baseline's error.

The ``residual_mlp`` kind is the high-capacity probe of the MotionJEPA paper
(Karmann et al., arXiv 2609.23881, supplement "Residual MLP Probe"; release
mkarmann/motion-jepa at commit 1ef29a7), written from the paper's description.
"""

import numpy as np
import torch
from scipy.stats import pearsonr
from sklearn.base import BaseEstimator
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

MLP = {
    "hidden_layer_sizes": (128, 64),
    "activation": "relu",
    "alpha": 1e-4,
    "learning_rate_init": 1e-3,
    "early_stopping": True,
    "n_iter_no_change": 20,
    "validation_fraction": 0.1,
    "max_iter": 300,
}

# 7812 = 1M windows // 128 steps; a step reads 640 frames (128 windows of 5 predicted frames).
RESIDUAL_MLP = {
    "width": 128,
    "blocks": 3,
    "lr": 3e-3,
    "weight_decay": 1e-3,
    "steps": 7812,
    "batch_frames": 640,
}


class ResidualBlock(torch.nn.Module):
    """Two pre-activation layers (batch norm, ReLU, linear) added to the input."""

    def __init__(self, width):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.BatchNorm1d(width),
            torch.nn.ReLU(),
            torch.nn.Linear(width, width),
            torch.nn.BatchNorm1d(width),
            torch.nn.ReLU(),
            torch.nn.Linear(width, width),
        )

    def forward(self, x):
        return x + self.layers(x)


class ResidualMLP(BaseEstimator):
    """Stem, residual blocks and a normalized head, fit by AdamW on squared error.

    The training length is ``steps`` batches of ``batch_frames`` rows, reshuffled
    whenever the rows run out, not a number of epochs. All outputs share one network.
    """

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, X, y):
        cfg = RESIDUAL_MLP
        X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        self.squeeze_ = y.ndim == 1
        y = torch.as_tensor(np.asarray(y), dtype=torch.float32).reshape(len(X), -1)
        batch = min(cfg["batch_frames"], len(X))
        # The seed fixes initialization and shuffling. It reseeds the CPU generator only, since
        # torch.manual_seed would also reseed the CUDA devices, and the caller's state is restored.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(self.seed)
            self.net_ = torch.nn.Sequential(
                torch.nn.Linear(X.shape[1], cfg["width"]),
                *(ResidualBlock(cfg["width"]) for _ in range(cfg["blocks"])),
                torch.nn.BatchNorm1d(cfg["width"]),
                torch.nn.ReLU(),
                torch.nn.Linear(cfg["width"], y.shape[1]),
            )
            opt = torch.optim.AdamW(
                self.net_.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
            )
            order, pos = torch.randperm(len(X)), 0
            for _ in range(cfg["steps"]):
                if pos + batch > len(X):
                    order, pos = torch.randperm(len(X)), 0
                rows = order[pos : pos + batch]
                pos += batch
                loss = (self.net_(X[rows]) - y[rows]).pow(2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return self

    def predict(self, X):
        """Predictions from the batch-norm running statistics, so a row does not depend on the others."""
        with torch.no_grad():
            p = self.net_.eval()(torch.as_tensor(np.asarray(X), dtype=torch.float32)).numpy()
        return p[:, 0] if self.squeeze_ else p


def fit_probe(kind, X, y, seed=0):
    """OLS (``linear``), ridge with leave-one-out alpha (``ridge``), the two-layer MLP (``mlp``) or the residual MLP (``residual_mlp``) on standardized X."""
    steps = [StandardScaler()]
    if kind == "linear":
        # Least squares drops singular values below max(X.shape) * eps of X's dtype, which in float32
        # loses weak directions that still carry a target. The cast runs before every fit and predict.
        steps.insert(0, FunctionTransformer(np.asarray, kw_args={"dtype": np.float64}))
        head = LinearRegression()
    elif kind == "ridge":
        head = RidgeCV(alphas=np.logspace(-2, 4, 13))
    elif kind == "mlp":
        head = MLPRegressor(**MLP, random_state=seed)
    elif kind == "residual_mlp":
        head = ResidualMLP(seed)
    else:
        raise ValueError(kind)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    return make_pipeline(*steps, head).fit(X, y)


def windowed(z, n, t, width):
    """Concatenated latents [z_{t-width+1}; ...; z_t] of frames (n, t).

    z is (N, T, D); n and t index windows and positions, with every
    t >= width - 1. Returns (len(n), width * D), oldest frame first.
    """
    return np.concatenate([z[n, t - lag] for lag in range(width - 1, -1, -1)], -1)


def encode_target(y, angle):
    """(n,) targets as probe outputs: (n, 2) cos/sin for angles, (n, 1) else."""
    return np.stack([np.cos(y), np.sin(y)], -1) if angle else y[:, None]


def decode_target(p, angle):
    p = p.reshape(len(p), -1)
    return np.arctan2(p[:, 1], p[:, 0]) if angle else p[:, 0]


def circular_mae(pred, true):
    """Mean absolute angle difference wrapped to [0, pi]."""
    d = np.mod(pred - true + np.pi, 2 * np.pi) - np.pi
    return float(np.abs(d).mean())


def mae(pred, true, angle):
    return circular_mae(pred, true) if angle else float(np.abs(pred - true).mean())


def control_mae(state_tr, y_tr, state_te, y_te, angle, seed=0):
    """MAE of the MLP probe from true state to train targets shuffled across
    samples, the reference error of an input that carries no information."""
    perm = np.random.default_rng(seed).permutation(len(y_tr))
    m = fit_probe("mlp", state_tr, encode_target(y_tr[perm], angle), seed)
    return mae(decode_target(m.predict(state_te), angle), y_te, angle)


def probe_errors(kind, X_tr, y_tr, X_te, y_te, angle, control, seed=0, steps=None, n_steps=None):
    """Fit one probe for one target; MAE, eps, R^2 and Pearson r on test.

    For angles R^2 and r are taken over the (cos, sin) outputs. With ``steps``, the step of each
    test row, the same fit is also scored on each step's rows, as a list of ``n_steps`` scores
    (None where a step has no test rows) under ``per_step``, against the same control.
    """
    m = fit_probe(kind, X_tr, encode_target(y_tr, angle), seed)
    p = m.predict(X_te).reshape(len(X_te), -1)
    out = _scores(p, y_te, angle, control)
    if steps is not None:
        out["per_step"] = [
            _scores(p[steps == k], y_te[steps == k], angle, control) if (steps == k).any() else None
            for k in range(n_steps)
        ]
    return out


def _scores(p, y_te, angle, control):
    """MAE, eps, R^2 and Pearson r of probe outputs ``p`` against the targets ``y_te``."""
    y = encode_target(y_te, angle)
    err = mae(decode_target(p, angle), y_te, angle)
    r = [
        pearsonr(p[:, i], y[:, i])[0] if np.ptp(p[:, i]) > 0 else np.nan for i in range(y.shape[1])
    ]
    return {
        "mae": err,
        "eps": 100 * err / control,
        "r2": float(r2_score(y, p, multioutput="variance_weighted")),
        "r": float(np.nanmean(r)) if not np.all(np.isnan(r)) else float("nan"),
    }
