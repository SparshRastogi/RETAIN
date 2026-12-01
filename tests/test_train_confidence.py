import hashlib

import joblib
import numpy as np
import pytest

from retain.config import ConfidenceConfig, ConfidenceTrainConfig
from retain.read.confidence import LambdaTrees, RankAverage, apply_quantiles, member_scores
from retain.train.confidence import (
    assign_folds,
    fit_ranking_trees,
    member_map,
    quantile_map,
    relevance,
    train_confidence,
)
from retain.train.data import TableSet, standardise

CFG = ConfidenceTrainConfig(gbt_max_iter=10, mlp_max_iter=30, lambda_rounds=5)


def _table(seed=0, n=300):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 4))
    x[:, 3] = 2.0  # constant column
    iou = np.clip(0.5 + 0.25 * x[:, 0] + 0.05 * rng.standard_normal(n), 0.0, 1.0)
    return TableSet(features=x, feature_names=("a", "b", "c", "d"), target=iou,
                    groups=tuple(f"v{i % 17}" for i in range(n)), qids=tuple(f"q{i}" for i in range(n)))


def test_assign_folds_largest_group_first_into_the_least_filled_fold():
    groups = ("a", "a", "a", "b", "b", "c", "c", "d")
    data = TableSet(np.zeros((8, 1)), ("x",), np.zeros(8), groups, tuple(f"q{i}" for i in range(8)))
    folds = assign_folds(data, 2, seed=0)
    # a (3) -> fold 0; b, c (2 each, order by sha1) -> fold 1 then fold 1/0; d fills the lighter fold
    tie = sorted(("b", "c"), key=lambda g: hashlib.sha1(f"0:{g}".encode()).hexdigest())
    want = {"a": 0, tie[0]: 1, tie[1]: 1, "d": 0}
    assert folds == [want[g] for g in groups]
    with pytest.raises(ValueError):
        assign_folds(data, 5, 0)


def test_assign_folds_counts_queries_not_rows():
    data = TableSet(np.zeros((4, 1)), ("x",), np.zeros(4), ("a", "a", "a", "b"), ("q0", "q0", "q0", "q1"))
    tie = sorted(("a", "b"), key=lambda g: hashlib.sha1(f"0:{g}".encode()).hexdigest())
    assert assign_folds(data, 2, 0)[0] == (0 if tie[0] == "a" else 1)


def test_relevance_levels_are_official_thresholds_reached():
    assert relevance(np.array([0.0, 0.25, 0.6, 0.75, 0.96])).tolist() == [0, 1, 2, 3, 4]


def test_ranking_trees_learn_the_order_and_are_deterministic():
    data = _table()
    trees = fit_ranking_trees(data.features, data.target, CFG)
    assert isinstance(trees, LambdaTrees) and len(trees.trees) == CFG.lambda_rounds
    s = trees.predict(data.features)
    assert np.corrcoef(s, data.target)[0, 1] > 0.8
    again = fit_ranking_trees(data.features, data.target, CFG)
    assert np.array_equal(s, again.predict(data.features))
    with pytest.raises(ValueError, match="single relevance"):
        fit_ranking_trees(data.features, np.full(len(data.target), 0.3), CFG)


def test_quantile_map_and_member_map():
    knots, probs = quantile_map(np.array([0.0, 1.0, 1.0, 3.0]), 5)
    assert np.all(np.diff(knots) > 0) and probs[0] == 0.0 and probs[-1] == 1.0
    _, (mu, sd) = member_map(np.ones(4), 5)
    assert mu == 1.0 and sd == 1.0  # zero std falls back to 1


def test_train_confidence_bundle_loads_and_scores(tmp_path):
    data = _table()
    rank = ConfidenceConfig()
    bundle = train_confidence(data, CFG, rank)
    assert [f for f, _ in bundle["hp"]["members"]] == list(rank.members)
    assert bundle["mean"].dtype == np.float32 and np.isinf(bundle["std"][3])
    path = tmp_path / "confidence.joblib"
    joblib.dump(bundle, path)
    model = RankAverage.load(path, rank)
    got = model.score(data.features)
    x = standardise(data.features, bundle["mean"], bundle["std"])
    members = bundle["model"]["members"]
    scores = [member_scores(m, f, x) for f, _, m in members]
    maps = bundle["model"]["maps"]
    q = np.mean([apply_quantiles(k, p, s) for ((k, p), _), s in zip(maps, scores)], axis=0)
    z = np.mean([(s - mu) / sd for (_, (mu, sd)), s in zip(maps, scores)], axis=0)
    assert np.array_equal(got, q + rank.tie_weight * z)
    assert np.corrcoef(got, data.target)[0, 1] > 0.7
    assert all(len(k) <= rank.quantiles for (k, _), _ in maps)


def test_train_confidence_rejects_bad_targets():
    data = _table()
    with pytest.raises(ValueError, match="single class"):
        train_confidence(TableSet(data.features, data.feature_names, np.full(300, 0.1), data.groups, data.qids),
                         CFG, ConfidenceConfig(members=("gbt",)))
    with pytest.raises(ValueError):
        train_confidence(TableSet(data.features, data.feature_names, np.zeros(3), data.groups, data.qids),
                         CFG, ConfidenceConfig())
