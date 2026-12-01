"""Verifier and chooser training (spec read_select_refine_conf 4.1-4.2)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from retain.config import ChooserTrainConfig, SelectConfig, VerifierTrainConfig
from retain.read.verify import STD_FLOOR, Verifier, VerifierNet, pad_inputs
from retain.train.data import TableSet, fit_standardiser, group_folds, standardise


def success_labels(labels: np.ndarray, success_stiou: float) -> np.ndarray:
    """bool labels as given, or candidate stIoU values thresholded at `success_stiou`."""
    y = np.asarray(labels)
    return y.astype(bool) if y.dtype == bool else y.astype(np.float64) >= success_stiou


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """ROC AUC by the rank-sum rule; ties are ranked in input order (positives first), NaN with one class."""
    scores, labels = np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=bool)
    pos, neg = scores[labels], scores[~labels]
    if not len(pos) or not len(neg):
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _bundle_cfg(cfg: VerifierTrainConfig) -> dict[str, Any]:
    """Training settings in the key names the verifier bundle stores (h1, h2 name the hidden sizes)."""
    return {"h1": int(cfg.hidden[0]), "h2": int(cfg.hidden[1]), "dropout": cfg.dropout, "lr": cfg.lr,
            "wd": cfg.weight_decay, "batch": cfg.batch, "max_epochs": cfg.max_epochs, "inner": 1.0 / cfg.inner_folds,
            "folds": cfg.crossfit_folds, "seed": cfg.seed}


def _predict(net: VerifierNet, xs: Sequence[np.ndarray], mean: np.ndarray, std: np.ndarray, cap: int) -> np.ndarray:
    return Verifier(net, mean, std, cap, SelectConfig().verify_batch).logits(xs)


def _train(xs: Sequence[np.ndarray], y: np.ndarray, mean: np.ndarray, std: np.ndarray, cfg: VerifierTrainConfig,
           epochs: int, cap: int, val: tuple | None = None) -> tuple[VerifierNet, list[float]]:
    """(net, held-out AUC after each epoch): AdamW, positive-weighted BCE, a seeded permutation per epoch."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    net = VerifierNet(len(mean), cfg.hidden, cfg.dropout)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    npos = max(1, int(y.sum()))
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(max(1.0, (len(y) - npos) / npos)))
    aucs = []
    for _ in range(epochs):
        net.train()
        for b in np.array_split(rng.permutation(len(xs)), max(1, int(np.ceil(len(xs) / cfg.batch)))):
            x, m = pad_inputs([xs[i] for i in b], mean, std, cap)
            opt.zero_grad()
            loss_fn(net(x, m), torch.from_numpy(y[b].astype(np.float32))).backward()
            opt.step()
        if val is not None:
            aucs.append(auc(_predict(net, val[0], mean, std, cap), val[1]))
    return net, aucs


def train_verifier(inputs: Sequence[np.ndarray], labels: np.ndarray, groups: Sequence[str],
                   cfg: VerifierTrainConfig, cap: int = SelectConfig.crop_cap) -> dict[str, Any]:
    """Choose the epoch count on a video-grouped inner split, then refit on all crop-bearing rows.

    inputs: per candidate float32 [k, d] crop inputs (`read.verify.crop_inputs`); candidates without crops are
    left out. labels: bool, or the candidate stIoU (positive at `cfg.success_stiou`). Returns the verifier bundle
    read by `Verifier.from_bundle`.
    """
    if len(inputs) != len(labels) or len(inputs) != len(groups):
        raise ValueError("verifier inputs, labels and groups differ in length")
    keep = [i for i, x in enumerate(inputs) if len(x)]
    xs = [np.asarray(inputs[i], dtype=np.float32) for i in keep]
    y = success_labels(labels, cfg.success_stiou)[keep]
    g = [groups[i] for i in keep]
    if not xs or len(set(y.tolist())) < 2:
        raise ValueError("verifier training needs crop-bearing rows of both classes")
    allx = np.concatenate(xs)
    mean = allx.mean(0).astype(np.float32)
    std = allx.std(0)
    std = np.where(std > STD_FLOOR, std, 1.0).astype(np.float32)
    inner = group_folds(g, cfg.inner_folds, cfg.seed + 1) == 0
    fit_rows = np.flatnonzero(~inner)
    _, aucs = _train([xs[i] for i in fit_rows], y[fit_rows], mean, std, cfg, cfg.max_epochs, cap,
                     ([xs[i] for i in np.flatnonzero(inner)], y[inner]))
    epochs = int(np.nanargmax(aucs)) + 1 if np.isfinite(aucs).any() else cfg.max_epochs
    net, _ = _train(xs, y, mean, std, cfg, epochs, cap)
    state = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    return {"state": state, "mean": mean, "std": std, "d_in": int(len(mean)), "epochs": epochs,
            "inner_auc": [float(a) for a in aucs], "cfg": _bundle_cfg(cfg), "cap": int(cap)}


def crossfit_logits(inputs: Sequence[np.ndarray], labels: np.ndarray, groups: Sequence[str],
                    cfg: VerifierTrainConfig, cap: int = SelectConfig.crop_cap) -> np.ndarray:
    """Out-of-fold verifier logits of the training rows (video-grouped folds); 0 for rows without crops."""
    fold = group_folds(groups, cfg.crossfit_folds, cfg.seed)
    have = np.asarray([len(x) > 0 for x in inputs], dtype=bool)
    y = success_labels(labels, cfg.success_stiou)
    oof = np.zeros(len(inputs))
    for f in range(cfg.crossfit_folds):
        fit_rows = np.flatnonzero((fold != f) & have)
        test_rows = np.flatnonzero((fold == f) & have)
        if not len(test_rows):
            continue
        bundle = train_verifier([inputs[i] for i in fit_rows], y[fit_rows], [groups[i] for i in fit_rows], cfg, cap)
        oof[test_rows] = Verifier.from_bundle(bundle).logits([inputs[i] for i in test_rows])
    return oof


def train_chooser(train: TableSet, cfg: ChooserTrainConfig, margin_abs: float = SelectConfig.choose_margin
                  ) -> dict[str, Any]:
    """Fit the standardiser and the gradient-boosted classifier; returns the bundle (without the verifier).

    train.features is the design matrix (base columns then rel_ columns, `read.choose.design_matrix`), target the
    candidate stIoU (positive at `cfg.success_stiou`). Add the verifier bundle under "verifier" before saving.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier

    y = success_labels(train.target, cfg.success_stiou)
    if len(set(y.tolist())) < 2:
        raise ValueError("chooser training target has a single class")
    mean, std = fit_standardiser(train.features)
    model = HistGradientBoostingClassifier(learning_rate=cfg.learning_rate, max_depth=cfg.max_depth,
                                           max_iter=cfg.max_iter, early_stopping=False, random_state=cfg.seed)
    model.fit(standardise(train.features, mean, std), y.astype(int))
    return {"family": "gbt", "hp": {"lr": cfg.learning_rate, "depth": cfg.max_depth}, "target": "success",
            "model": model, "feature_names": list(train.feature_names), "mean": mean, "std": std,
            "margin": float(margin_abs), "margin_abs": float(margin_abs)}
