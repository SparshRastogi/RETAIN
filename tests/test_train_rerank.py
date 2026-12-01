import dataclasses
import math

import numpy as np
import pytest
import torch

from retain.config import RerankTrainConfig
from retain.read.features import FEATURE_NAMES
from retain.read.rerank import Reranker
from retain.train.data import NO_GT, RerankSet
from retain.train.rerank import (
    candidate_costs,
    candidate_hits,
    expected_cost,
    segment_tiou,
    selection_metrics,
    train_reranker,
)

F = len(FEATURE_NAMES)


def _set(features, mask, frames, windows, gt, query_frame, h, prefix="q"):
    q = len(mask)
    return RerankSet(features=np.asarray(features, np.float32), mask=np.asarray(mask, bool),
                     frames=np.asarray(frames, np.int64), windows=np.asarray(windows, np.int64),
                     gt=np.asarray(gt, np.int64), query_frame=np.asarray(query_frame, np.int64),
                     h=np.asarray(h, np.int64), qids=tuple(f"{prefix}{i}" for i in range(q)),
                     clip_uids=tuple(f"{prefix}clip{i}" for i in range(q)))


def test_segment_tiou_is_inclusive():
    assert segment_tiou((0, 9), (0, 9)) == 1.0
    assert segment_tiou((0, 4), (5, 9)) == 0.0
    assert segment_tiou((0, 4), (4, 9)) == pytest.approx(1 / 10)


def test_candidate_costs_on_real_candidates_with_ground_truth():
    windows = [[[0, 9], [20, 29], [-1, -1]], [[0, 9], [-1, -1], [-1, -1]]]
    data = _set(np.zeros((2, 3, F)), [[1, 1, 0], [1, 0, 0]], [[9, 29, -1], [9, -1, -1]], windows,
                [[5, 14], [NO_GT, NO_GT]], [40, 40], [1, 0])
    c = candidate_costs(data)
    assert c.dtype == np.float32
    assert c[0, 0] == np.float32(1.0) - np.float32(5 / 15) and c[0, 1] == 1.0
    assert c[0, 2] == 0.0 and (c[1] == 0).all()  # padding and no-GT queries cost nothing


def test_expected_cost_is_the_softmax_weighted_cost_over_real_candidates():
    scores = torch.tensor([[1.0, 2.0, 50.0], [0.0, 0.0, 0.0]], requires_grad=True)
    costs = torch.tensor([[1.0, 0.0, 0.0], [0.5, 0.25, 9.0]])
    mask = torch.tensor([[True, True, False], [True, True, False]])
    got = expected_cost(scores, costs, mask)
    p0 = math.exp(1) / (math.exp(1) + math.exp(2))
    assert float(got) == pytest.approx((p0 * 1.0 + (0.5 * 0.5 + 0.5 * 0.25)) / 2, rel=1e-6)
    got.backward()
    assert scores.grad[0, 2] == 0 and scores.grad[0, 1] < 0  # padding gets no gradient; cheaper gains mass


def test_selection_metrics_hit_rule_stable_ties_and_h_filter():
    frames = [[50, 12, 13], [12, 50, -1], [12, -1, -1]]
    data = _set(np.zeros((3, 3, F)), [[1, 1, 1], [1, 1, 0], [1, 0, 0]], frames, np.zeros((3, 3, 2)),
                [[10, 10], [10, 10], [10, 10]], [40, 40, 40], [2, 1, 0])
    hits = candidate_hits(data, tolerance=5)
    assert hits.tolist() == [[False, True, True], [True, False, False], [True, False, False]]
    scores = torch.tensor([[1.0, 1.0, 1.0], [0.0, 3.0, 9.0], [0.0, 0.0, 0.0]])
    # q0: all tie, stable order keeps index 0 (miss) first -> rank 2; q1: index 1 first (padding 2 ignored) ->
    # rank 2; q2 has h = 0 and is not counted
    assert selection_metrics(scores, data, hits) == (0.0, 0.5)
    scores = torch.tensor([[0.0, 2.0, 1.0], [5.0, 3.0, 9.0], [0.0, 0.0, 0.0]])
    assert selection_metrics(scores, data, hits) == (1.0, 1.0)


def _synthetic(rng, q, prefix):
    """Queries whose good candidate (cost 0) has feature 0 = 1; every other candidate has feature 0 = 0."""
    n = 4
    x = rng.standard_normal((q, n, F)).astype(np.float32)
    x[:, :, 1] = 3.0  # a constant column: dropped by the standardiser
    good = rng.integers(0, n, q)
    x[:, :, 0] = 0.0
    x[np.arange(q), good, 0] = 1.0
    frames = np.tile(np.arange(n) * 100 + 50, (q, 1))
    windows = np.stack([frames - 10, frames], -1)
    gt = np.stack([frames[np.arange(q), good] - 10, frames[np.arange(q), good]], 1)
    return _set(x, np.ones((q, n), bool), frames, windows, gt, np.full(q, 1000), np.ones(q), prefix)


def test_train_reranker_learns_and_writes_a_loadable_checkpoint(tmp_path):
    rng = np.random.default_rng(0)
    train, hold = _synthetic(rng, 200, "t"), _synthetic(rng, 40, "h")
    cfg = RerankTrainConfig(hidden=16, epochs=30, patience=5, batch=32)
    ckpt = train_reranker(train, hold, cfg)
    assert ckpt["tune"]["R@1"] > 0.9 and ckpt["train_questions"] == 200
    assert ckpt["dropped_features"] == ["rank"] and math.isinf(float(ckpt["std"][1]))
    best = max(range(len(ckpt["history"])),
               key=lambda e: (ckpt["history"][e]["tune_R@1"], ckpt["history"][e]["tune_MRR"], -e))
    assert ckpt["epoch"] == best
    path = tmp_path / "rerank.pt"
    torch.save(ckpt, path)
    model = Reranker.load(path)
    scores = model.scores(hold.features[0], hold.mask[0])
    assert int(np.argmax(scores)) == int(np.argmax(hold.features[0, :, 0]))


def test_train_reranker_is_deterministic_and_stops_early():
    rng = np.random.default_rng(1)
    train, hold = _synthetic(rng, 64, "t"), _synthetic(rng, 16, "h")
    cfg = RerankTrainConfig(hidden=8, epochs=50, patience=2, batch=16)
    a, b = train_reranker(train, hold, cfg), train_reranker(train, hold, cfg)
    assert a["epoch"] == b["epoch"] and all(torch.equal(a["state"][k], b["state"][k]) for k in a["state"])
    assert len(a["history"]) <= a["epoch"] + 1 + cfg.patience


def test_train_pool_needs_h_and_candidates():
    rng = np.random.default_rng(2)
    train, hold = _synthetic(rng, 8, "t"), _synthetic(rng, 4, "h")
    no_h = dataclasses.replace(train, h=np.zeros(8, np.int64))
    with pytest.raises(ValueError, match="h > 0"):
        train_reranker(no_h, hold, RerankTrainConfig(hidden=4, epochs=1))
    with pytest.raises(ValueError, match="share"):
        train_reranker(train, dataclasses.replace(hold, qids=train.qids[:4]), RerankTrainConfig(epochs=1))
