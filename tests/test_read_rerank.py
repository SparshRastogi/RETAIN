import math

import numpy as np
import pytest
import torch

from retain.read.features import FEATURE_NAMES
from retain.read.rerank import RerankMLP, Reranker, rerank_order, top_choices

F = len(FEATURE_NAMES)


def paper_checkpoint(seed: int = 0, **config) -> dict:
    """A checkpoint in the layout of the paper's re-ranker file."""
    torch.manual_seed(seed)
    model = RerankMLP(F, 64, 2, 0.1)
    std = torch.rand(F) + 0.5
    std[[11, 12, 13, 14, 23]] = math.inf
    cfg = {"kind": "mlp", "target": "graded", "hidden": 64, "layers": 2, "context": True, "dropout": 0.1,
           "lr": 0.001, "loss": "ecost", "cost": "tiou", **config}
    return {"config": cfg, "state": model.state_dict(), "mean": torch.randn(F), "std": std,
            "feature_names": list(FEATURE_NAMES), "dropped_features": [], "epoch": 1, "tune": {},
            "train_questions": 1}


def test_mlp_state_keys_match_checkpoint():
    keys = set(RerankMLP(F, 64, 2, 0.1).state_dict())
    assert keys == {"body.0.weight", "body.0.bias", "body.3.weight", "body.3.bias", "head.weight", "head.bias"}


def test_context_is_mean_over_real_candidates_only():
    torch.manual_seed(0)
    model = RerankMLP(5, 8, 2, 0.0).eval()
    x = torch.randn(1, 4, 5)
    mask = torch.tensor([[True, True, False, False]])
    noisy = x.clone()
    noisy[0, 2:] = 100.0
    with torch.no_grad():
        got = model(x, mask)[0, :2]
        assert torch.equal(got, model(noisy, mask)[0, :2])
        h = model.body(x[0, :2])
        want = model.head(torch.cat([h, h.mean(0, keepdim=True).expand_as(h)], dim=-1)).squeeze(-1)
    assert torch.allclose(got, want, atol=1e-6)


def test_load_and_score(tmp_path):
    ck = paper_checkpoint()
    path = tmp_path / "rerank.pt"
    torch.save(ck, path)
    rr = Reranker.load(path)
    rng = np.random.default_rng(0)
    x = np.zeros((10, F), np.float32)
    x[:4] = rng.standard_normal((4, F))
    mask = np.arange(10) < 4
    s = rr.scores(x, mask)
    assert s.dtype == np.float64 and s.shape == (10,)
    model = RerankMLP(F, 64, 2, 0.1)
    model.load_state_dict(ck["state"])
    model.eval()
    z = (torch.from_numpy(x) - ck["mean"]) / ck["std"] * torch.from_numpy(mask)[:, None]
    with torch.no_grad():
        want = model(z[None], torch.from_numpy(mask)[None])[0].double().numpy()
    assert np.array_equal(s, want)
    assert not rr.model.training


def test_standardise_zeroes_infinite_std_and_padding(tmp_path):
    rr = Reranker(RerankMLP(F, 4, 1, 0.0), np.full(F, 0.5, np.float32), np.where(np.arange(F) == 23, np.inf, 2.0))
    x = np.ones((3, F), np.float32)
    z = rr.standardise(x, np.array([True, True, False]))
    assert z.dtype == np.float32
    assert (z[:2, 23] == 0).all() and not z[2].any()
    assert (z[:2, 0] == np.float32(0.25)).all()


def test_load_refuses_other_models(tmp_path):
    for bad in (paper_checkpoint(kind="logreg"), paper_checkpoint(context=False)):
        torch.save(bad, tmp_path / "bad.pt")
        with pytest.raises(ValueError):
            Reranker.load(tmp_path / "bad.pt")
    names = paper_checkpoint()
    names["feature_names"] = list(reversed(FEATURE_NAMES))
    torch.save(names, tmp_path / "names.pt")
    with pytest.raises(ValueError):
        Reranker.load(tmp_path / "names.pt")


def test_reranker_rejects_bad_standardiser():
    with pytest.raises(ValueError):
        Reranker(RerankMLP(F, 4, 1, 0.0), np.zeros(F - 1), np.ones(F - 1))
    with pytest.raises(ValueError):
        Reranker(RerankMLP(F, 4, 1, 0.0), np.zeros(F), np.zeros(F))


def test_order_is_stable_and_skips_padding():
    scores = np.array([0.2, 0.5, 0.5, 0.9, 7.0])
    mask = np.array([True, True, True, True, False])
    assert rerank_order(scores, mask) == [3, 1, 2, 0]
    # equals "pick first, then the others by (-score, index)"
    pick = 3
    rest = sorted((k for k in range(4) if k != pick), key=lambda k: (-scores[k], k))
    assert rerank_order(scores, mask) == [pick, *rest]
    with pytest.raises(ValueError):
        rerank_order(scores, mask[:3])


def test_top_choices():
    assert top_choices([3, 1, 2, 0], 3) == [3, 1, 2]
    assert top_choices([4, 0], 3) == [4, 0]
    with pytest.raises(ValueError):
        top_choices([1], 0)
