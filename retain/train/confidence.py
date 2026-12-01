"""Confidence members and their rank average (spec read_select_refine_conf 4.4)."""

from __future__ import annotations

import hashlib
import warnings
from collections import Counter
from typing import Any

import numpy as np
from scipy.special import expit

from retain.config import ConfidenceConfig, ConfidenceTrainConfig
from retain.read.confidence import LambdaTrees, member_scores
from retain.train.data import TableSet, fit_standardiser, standardise

AP_THRESHOLDS: tuple[float, ...] = (0.25, 0.5, 0.75, 0.95)
"""Official stAP thresholds; an answer's relevance level is the number of them its stIoU reaches."""


def assign_folds(data: TableSet, folds: int, seed: int) -> list[int]:
    """Video-grouped folds: largest group first into the least-filled fold (ties by sha1 of seed and group).

    Group sizes count the distinct queries of each group; every row gets its query's fold.
    """
    first = dict.fromkeys(zip(data.qids, data.groups))
    counts = Counter(g for _, g in first)
    if folds < 2 or len(counts) < folds:
        raise ValueError(f"{folds}-fold CV needs folds >= 2 and at least {folds} groups, got {len(counts)}")
    order = sorted(counts, key=lambda g: (-counts[g], hashlib.sha1(f"{seed}:{g}".encode()).hexdigest(), g))
    load, fold_of = [0] * folds, {}
    for g in order:
        f = min(range(folds), key=lambda i: (load[i], i))
        fold_of[g] = f
        load[f] += counts[g]
    return [fold_of[g] for g in data.groups]


# ----------------------------------------------------------------------------------------------------------------
# Pairwise ranking trees (lambda_gbt member)
# ----------------------------------------------------------------------------------------------------------------

def relevance(iou: np.ndarray) -> np.ndarray:
    """int64 number of AP thresholds each IoU reaches (0..4)."""
    iou = np.asarray(iou, dtype=np.float64)
    return sum((iou >= t).astype(np.int64) for t in AP_THRESHOLDS)


def sample_pairs(level: np.ndarray, rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(better, worse) rows of n uniform draws, kept when the relevance levels differ."""
    i, j = rng.integers(0, len(level), n), rng.integers(0, len(level), n)
    keep = level[i] != level[j]
    i, j = i[keep], j[keep]
    up = level[i] > level[j]
    return np.where(up, i, j), np.where(up, j, i)


def pair_gradients(s: np.ndarray, hi: np.ndarray, lo: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(gradient, diagonal Hessian) per row of sum w log(1 + exp(-(s_hi - s_lo)))."""
    n = len(s)
    rho = expit(-(s[hi] - s[lo]))
    g = np.bincount(lo, w * rho, n) - np.bincount(hi, w * rho, n)
    hh = w * rho * (1.0 - rho)
    return g, np.bincount(hi, hh, n) + np.bincount(lo, hh, n)


def fit_ranking_trees(x: np.ndarray, iou: np.ndarray, cfg: ConfidenceTrainConfig) -> LambdaTrees:
    """Boosted regression trees on the graded pairwise logistic loss (pair weight = level difference, mean 1).

    Each round grows a tree on the Newton targets -g / h (weights h) and sets its leaves to -sum g / (sum h + L2).
    """
    from sklearn.tree import DecisionTreeRegressor

    x, iou = np.asarray(x, dtype=np.float64), np.asarray(iou, dtype=np.float64)
    if iou.ndim != 1 or not np.isfinite(iou).all() or (iou < 0).any() or (iou > 1).any():
        raise ValueError("ranking trees need an IoU target in [0, 1] per row")
    level = relevance(iou)
    if len(set(level.tolist())) < 2:
        raise ValueError("the training target has a single relevance level: no pair to rank")
    rng = np.random.default_rng(cfg.seed)
    rng.permutation(len(level))  # the reference draws its tie order first; it keeps the pair draws aligned
    pairs = int(min(cfg.lambda_max_pairs, cfg.lambda_pairs_per_row * len(level)))
    s = np.zeros(len(level))
    trees, values = [], []
    for r in range(cfg.lambda_rounds):
        hi, lo = sample_pairs(level, rng, pairs)
        w = (level[hi] - level[lo]).astype(np.float64)
        w = w / w.mean() if len(w) and w.mean() > 0 else w
        g, h = pair_gradients(s, hi, lo, w)
        used = h > 0
        target = np.where(used, -g / np.where(used, h, 1.0), 0.0)
        tree = DecisionTreeRegressor(max_depth=cfg.lambda_max_depth, min_samples_leaf=cfg.lambda_min_leaf,
                                     random_state=cfg.seed + r)
        tree.fit(x, target, sample_weight=h)
        leaf = tree.apply(x)
        nodes = tree.tree_.node_count
        vals = -np.bincount(leaf, g, nodes) / (np.bincount(leaf, h, nodes) + cfg.lambda_l2)
        trees.append(tree)
        values.append(vals)
        s = s + cfg.lambda_learning_rate * vals[leaf]
    return LambdaTrees(cfg.lambda_learning_rate, trees, values)


# ----------------------------------------------------------------------------------------------------------------
# Members and the rank average
# ----------------------------------------------------------------------------------------------------------------

def _fit_member(family: str, x: np.ndarray, iou: np.ndarray, cfg: ConfidenceTrainConfig) -> tuple[dict, Any]:
    """(hyper-parameters, fitted model) of one member; classifiers predict stIoU >= classifier_stiou."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.neural_network import MLPClassifier

    y = (iou >= cfg.classifier_stiou).astype(int)
    if family in ("gbt", "mlp") and len(set(y.tolist())) < 2:
        raise ValueError(f"{family}: the training target has a single class")
    if family == "gbt":
        model = HistGradientBoostingClassifier(learning_rate=cfg.gbt_learning_rate, max_depth=cfg.gbt_max_depth,
                                               max_iter=cfg.gbt_max_iter, early_stopping=False,
                                               random_state=cfg.seed)
        return {"lr": cfg.gbt_learning_rate, "depth": cfg.gbt_max_depth}, model.fit(x, y)
    if family == "mlp":
        model = MLPClassifier(hidden_layer_sizes=tuple(cfg.mlp_hidden), alpha=cfg.mlp_alpha,
                              max_iter=cfg.mlp_max_iter, random_state=cfg.seed)
        with warnings.catch_warnings():  # stopping at max_iter unconverged is part of the recipe
            warnings.simplefilter("ignore", ConvergenceWarning)
            return {"hidden": tuple(cfg.mlp_hidden), "alpha": cfg.mlp_alpha}, model.fit(x, y)
    if family == "lambda_gbt":
        hp = {"lr": cfg.lambda_learning_rate, "depth": cfg.lambda_max_depth, "weight": "graded"}
        return hp, fit_ranking_trees(x, iou, cfg)
    raise ValueError(f"unknown confidence member {family!r}")


def quantile_map(scores: np.ndarray, quantiles: int) -> tuple[np.ndarray, np.ndarray]:
    """(increasing knots, mean quantile of each knot) of training scores."""
    p = np.linspace(0.0, 1.0, quantiles)
    knots, inv = np.unique(np.quantile(np.asarray(scores, dtype=np.float64), p), return_inverse=True)
    return knots, np.bincount(inv, p) / np.bincount(inv)


def member_map(scores: np.ndarray, quantiles: int) -> tuple[tuple[np.ndarray, np.ndarray], tuple[float, float]]:
    """(quantile map, (mean, std or 1)) of one member's training scores."""
    s = np.asarray(scores, dtype=np.float64)
    return quantile_map(s, quantiles), (float(s.mean()), float(s.std()) or 1.0)


def train_confidence(data: TableSet, cfg: ConfidenceTrainConfig, rank: ConfidenceConfig) -> dict[str, Any]:
    """Fit the members on all pooled rows and build the rank-average bundle.

    data.target is the answer stIoU. The bundle is read by `read.confidence.RankAverage.load`.
    """
    iou = np.asarray(data.target, dtype=np.float64)
    if data.features.ndim != 2 or len(iou) != len(data.features) or not len(iou):
        raise ValueError("confidence training needs one stIoU target per feature row")
    mean, std = fit_standardiser(data.features)
    x = standardise(data.features, mean, std)
    members, maps = [], []
    for family in rank.members:
        hp, model = _fit_member(family, x, iou, cfg)
        members.append((family, hp, model))
        maps.append(member_map(member_scores(model, family, x), rank.quantiles))
    return {"family": "rank_average", "hp": {"members": [[f, hp] for f, hp, _ in members]},
            "model": {"members": members, "maps": maps}, "mean": mean, "std": std,
            "feature_names": list(data.feature_names), "target": "spatio-temporal IoU"}
