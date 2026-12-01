"""Re-ranker training with the expected-cost objective (spec read_rerank 4)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from retain.config import ReadConfig, RerankTrainConfig
from retain.read.features import FEATURE_NAMES
from retain.read.rerank import RerankMLP
from retain.train.data import NO_GT, RerankSet, fit_standardiser

def segment_tiou(a: tuple[int, int], b: tuple[int, int]) -> float:
    """Temporal IoU of two inclusive native-frame segments."""
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)
    return inter / ((a[1] - a[0] + 1) + (b[1] - b[0] + 1) - inter)


def candidate_costs(data: RerankSet) -> np.ndarray:
    """float32 [Q, N] cost 1 - tIoU(window, GT) of each real candidate (inclusive frames), 0 on padding."""
    q, n = data.mask.shape
    tiou = np.zeros((q, n), dtype=np.float64)
    for i in range(q):
        gt = (int(data.gt[i, 0]), int(data.gt[i, 1]))
        if gt[0] == NO_GT:
            continue
        for j in np.flatnonzero(data.mask[i]):
            tiou[i, j] = segment_tiou((int(data.windows[i, j, 0]), int(data.windows[i, j, 1])), gt)
    # The tIoU is stored as float32 before the cost is taken, as in the reference.
    t = tiou.astype(np.float32)
    keep = data.mask & (data.gt[:, :1] != NO_GT)
    return np.where(keep, np.float32(1.0) - t, np.float32(0.0)).astype(np.float32)


def expected_cost(scores: torch.Tensor, costs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """mean over queries of sum_j softmax(u)_j c_j over the real candidates."""
    p = F.log_softmax(scores.masked_fill(~mask, -math.inf), dim=1).exp()
    return (p * costs.to(p.dtype)).sum(1).mean()


def candidate_hits(data: RerankSet, tolerance: int) -> np.ndarray:
    """bool [Q, N]: a real candidate frame within `tolerance` frames of the GT track and before the query."""
    has = data.gt[:, :1] != NO_GT
    f = data.frames
    near = (f >= data.gt[:, :1] - tolerance) & (f <= data.gt[:, 1:2] + tolerance) & (f < data.query_frame[:, None])
    return data.mask & has & near


def selection_metrics(scores: torch.Tensor, data: RerankSet, hits: np.ndarray) -> tuple[float, float]:
    """(R@1, MRR) of the re-ranked order over the queries with h > 0 (stable order, padding last)."""
    mask = torch.as_tensor(data.mask)
    order = torch.argsort(scores.detach().double().cpu().masked_fill(~mask, -math.inf), dim=1, descending=True,
                          stable=True)
    ranked = torch.as_tensor(hits).gather(1, order)
    first = torch.where(ranked.any(1), ranked.to(torch.uint8).argmax(1) + 1, torch.zeros(len(order), dtype=torch.long))
    ranks = first[torch.as_tensor(data.h > 0)].tolist()
    if not ranks:
        return 0.0, 0.0
    return float(np.mean([r == 1 for r in ranks])), float(np.mean([1.0 / r if r else 0.0 for r in ranks]))


def _standardise(x: torch.Tensor, mask: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    z = (x - mean) / std
    return z * mask[..., None].to(z.dtype)


def _check_sets(train: RerankSet, holdout: RerankSet) -> None:
    if train.features.shape[-1] != len(FEATURE_NAMES) or holdout.features.shape[-1] != len(FEATURE_NAMES):
        raise ValueError(f"re-ranker sets need {len(FEATURE_NAMES)} feature columns")
    if set(train.qids) & set(holdout.qids) or set(train.clip_uids) & set(holdout.clip_uids):
        raise ValueError("train and held-out sets share queries or clips")


def _epoch(model: RerankMLP, opt: torch.optim.Optimizer, x: torch.Tensor, mask: torch.Tensor, costs: torch.Tensor,
           pool: torch.Tensor, gen: torch.Generator, batch: int) -> float:
    """One pass over the training pool in a seeded random order (last partial batch kept)."""
    model.train()
    perm = pool[torch.randperm(len(pool), generator=gen)].to(x.device)
    total, count = torch.zeros((), dtype=torch.float64, device=x.device), 0
    for s in range(0, len(perm), batch):
        idx = perm[s:s + batch]
        loss = expected_cost(model(x[idx], mask[idx]), costs[idx], mask[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        total, count = total + loss.detach().double() * len(idx), count + len(idx)
    return float(total / count) if count else 0.0


def _checkpoint(best: dict, mean: np.ndarray, std: np.ndarray, cfg: RerankTrainConfig, pool: int,
                history: list) -> dict[str, Any]:
    config = {"kind": "mlp", "context": True, "hidden": cfg.hidden, "layers": cfg.layers, "dropout": cfg.dropout,
              "lr": cfg.lr, "weight_decay": cfg.weight_decay, "epochs": cfg.epochs, "batch": cfg.batch,
              "patience": cfg.patience, "seed": cfg.seed, "loss": "ecost", "cost": "tiou",
              "tiou_gap": cfg.cost_gap_sec, "tiou_end_pad": cfg.cost_end_pad_frames}
    return {"config": config, "state": best["state"], "mean": torch.from_numpy(mean), "std": torch.from_numpy(std),
            "feature_names": list(FEATURE_NAMES),
            "dropped_features": [n for n, s in zip(FEATURE_NAMES, std.tolist()) if math.isinf(s)],
            "epoch": best["epoch"], "tune": best["tune"], "train_questions": pool, "history": history}


def train_reranker(train: RerankSet, holdout: RerankSet, cfg: RerankTrainConfig, device: str = "cpu",
                   std_floor: float = ReadConfig.std_floor) -> dict[str, Any]:
    """Train with Adam and early stopping on held-out (R@1, MRR); returns the checkpoint dict.

    Training queries: h > 0 with at least one real candidate. The best epoch is the first one with the
    lexicographically largest held-out (R@1, MRR); training stops after `patience` epochs without improvement.
    """
    _check_sets(train, holdout)
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    costs = torch.from_numpy(candidate_costs(train)).to(device)
    mean, std = fit_standardiser(train.features[train.mask], std_floor)
    mean_t, std_t = torch.from_numpy(mean).to(device), torch.from_numpy(std).to(device)
    mask = torch.from_numpy(train.mask).to(device)
    x = _standardise(torch.from_numpy(train.features).to(device), mask, mean_t, std_t)
    pool = torch.from_numpy(np.flatnonzero(train.mask.any(1) & (train.h > 0)))
    if not len(pool):
        raise ValueError("no training query with h > 0 and a candidate")
    hold_mask = torch.from_numpy(holdout.mask).to(device)
    x_hold = _standardise(torch.from_numpy(holdout.features).to(device), hold_mask, mean_t, std_t)
    hits = candidate_hits(holdout, cfg.hit_tolerance_frames)
    model = RerankMLP(len(FEATURE_NAMES), cfg.hidden, cfg.layers, cfg.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best: dict | None = None
    history, stale = [], 0
    for epoch in range(cfg.epochs):
        loss = _epoch(model, opt, x, mask, costs, pool, gen, cfg.batch)
        model.eval()
        with torch.no_grad():
            r1, mrr = selection_metrics(model(x_hold, hold_mask).cpu(), holdout, hits)
        history.append({"epoch": epoch, "loss": loss, "tune_R@1": r1, "tune_MRR": mrr})
        if best is None or (r1, mrr) > (best["tune"]["R@1"], best["tune"]["MRR"]):
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best, stale = {"state": state, "epoch": epoch, "tune": {"R@1": r1, "MRR": mrr}}, 0
        else:
            stale += 1
            if stale >= cfg.patience:
                break
    return _checkpoint(best, mean, std, cfg, int(len(pool)), history)
