"""Held-episode representation readouts, separate from registered probe scores."""

import copy

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from insight.metrics import probes
from insight.metrics.reference_probe import _head


def representation_probe(
    lat,
    max_train=400000,
    validation_episodes=1000,
    passes=30,
    batch_size=256,
    seed=0,
    device="cpu",
    shuffled=False,
):
    """Fit on real frames; select residual checkpoints on independent episodes.

    The held side must have verified recorded episode identities. Run once for each embedding
    layer and repeat with random model weights for the initialization control.
    """
    if not lat.provenance or not lat.provenance.get("split_files"):
        raise ValueError("representation probe requires verified episode identities")
    if not 0 < max_train <= 400000 or validation_episodes < 1 or passes < 1 or batch_size < 2:
        raise ValueError("invalid probe budget")
    rng = np.random.default_rng(seed)
    train_windows = np.flatnonzero(lat.train.numpy())
    if len(np.unique(lat.episode.numpy()[train_windows])) != len(train_windows):
        raise ValueError("expected one window per fit or validation episode")
    rng.shuffle(train_windows)
    valid_windows = train_windows[:validation_episodes]
    fit_windows = train_windows[validation_episodes:]
    test_windows = np.flatnonzero(~lat.train.numpy())
    if not len(fit_windows) or not len(test_windows):
        raise ValueError("fit, validation and evaluation episodes are required")

    def rows(windows):
        n, t = np.nonzero(lat.valid.numpy()[windows])
        return windows[n], t

    fit_n, fit_t = rows(fit_windows)
    if len(fit_n) > max_train:
        take = rng.choice(len(fit_n), max_train, replace=False)
        fit_n, fit_t = fit_n[take], fit_t[take]
    val_n, val_t = rows(valid_windows)
    test_n, test_t = rows(test_windows)
    if min(len(fit_n), len(val_n), len(test_n)) < 2:
        raise ValueError("each split needs at least two valid frames")
    z, target = lat.z.numpy(), lat.target.numpy()
    x = [z[n, t].astype(np.float64) for n, t in ((fit_n, fit_t), (val_n, val_t), (test_n, test_t))]
    y = [
        np.concatenate(
            [
                probes.encode_target(target[n, t, j], angle)
                for j, angle in enumerate(lat.target_angle)
            ],
            axis=1,
        )
        for n, t in ((fit_n, fit_t), (val_n, val_t), (test_n, test_t))
    ]
    if shuffled:
        y[0] = y[0][rng.permutation(len(y[0]))]
        y[1] = y[1][rng.permutation(len(y[1]))]
    linear = probes.fit_probe("linear", x[0], y[0])
    linear_prediction = np.asarray(linear.predict(x[2])).reshape(y[2].shape)
    scaler = StandardScaler().fit(x[0])
    scaled = [scaler.transform(part) for part in x]
    pca = PCA(whiten=True, svd_solver="full").fit(scaled[0])
    tolerance = np.finfo(np.float64).eps * max(scaled[0].shape) * pca.singular_values_[0]
    rank = int(np.sum(pca.singular_values_ > tolerance))
    if not rank:
        raise ValueError("fit features have no varying directions")
    scaled = [
        torch.from_numpy(pca.transform(part)[:, :rank].astype(np.float32)).to(device)
        for part in scaled
    ]
    ys = StandardScaler().fit(y[0])
    ys_y = [torch.from_numpy(ys.transform(part).astype(np.float32)).to(device) for part in y]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        head = _head("residual_mlp", scaled[0].shape[1], y[0].shape[1]).to(device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=0.003, weight_decay=0.001)
        generator = torch.Generator().manual_seed(seed)
        best = np.full(y[0].shape[1], np.inf)
        chosen = np.zeros(y[0].shape[1], dtype=int)
        states = [None] * y[0].shape[1]
        curve = []
        for epoch in range(1, passes + 1):
            head.train()
            order = torch.randperm(len(fit_n), generator=generator)
            for index in order.split(batch_size):
                if len(index) < 2:
                    continue
                index = index.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = (head(scaled[0][index]) - ys_y[0][index]).square().mean()
                loss.backward()
                optimizer.step()
            head.eval()
            with torch.no_grad():
                errors = (head(scaled[1]) - ys_y[1]).square().mean(0).cpu().numpy()
            curve.append({"pass": epoch, "validation_mse": errors.tolist()})
            for j in np.flatnonzero(errors < best):
                best[j], chosen[j] = errors[j], epoch
                states[j] = copy.deepcopy(head.state_dict())
        prediction = np.empty(y[2].shape)
        for j, state in enumerate(states):
            head.load_state_dict(state)
            with torch.no_grad():
                prediction[:, j] = head(scaled[2])[:, j].cpu().numpy()
    prediction = ys.inverse_transform(prediction)
    offsets = np.cumsum([0] + [2 if angle else 1 for angle in lat.target_angle])
    scores = {}
    for j, name in enumerate(lat.target_names):
        sl = slice(offsets[j], offsets[j + 1])
        if lat.target_angle[j]:

            def circular(pred, truth):
                angle = np.arctan2(pred[:, 1], pred[:, 0])
                truth = np.arctan2(truth[:, 1], truth[:, 0])
                return float(np.cos(angle - truth).mean())

            scores[name] = {
                "linear_cosine": circular(linear_prediction[:, sl], y[2][:, sl]),
                "residual_cosine": circular(prediction[:, sl], y[2][:, sl]),
            }
        else:
            scores[name] = {
                "linear_r2": float(r2_score(y[2][:, sl], linear_prediction[:, sl])),
                "residual_r2": float(r2_score(y[2][:, sl], prediction[:, sl])),
            }
        scores[name]["selected_pass"] = chosen[sl].tolist()
    return {
        "embedding": lat.embedding,
        "shuffled": shuffled,
        "seed": seed,
        "frames": {"fit": len(fit_n), "validation": len(val_n), "evaluation": len(test_n)},
        "episodes": {
            "fit": len(fit_windows),
            "validation": len(valid_windows),
            "evaluation": len(test_windows),
        },
        "curve": curve,
        "scores": scores,
    }
