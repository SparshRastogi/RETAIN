"""Box refinement head training (spec read_select_refine_conf 4.3)."""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from retain.config import RefineConfig, RefineTrainConfig
from retain.read.refine import RefineHead

INPUT_KEYS: tuple[str, ...] = ("ctx_cls", "grid", "sims", "q_cls", "q_mean", "box", "ctx", "wh", "extra", "gt")
"""Per-sample arrays of a refinement training set; `gt` [S, 4] is NaN where the frame has no ground-truth box."""


def _check(data: Mapping[str, np.ndarray], what: str) -> int:
    missing = [k for k in INPUT_KEYS if k not in data]
    if missing:
        raise ValueError(f"{what} set lacks {missing}")
    n = len(data["box"])
    if n < 1 or any(len(data[k]) != n for k in INPUT_KEYS):
        raise ValueError(f"{what} set is empty or its arrays differ in length")
    return n


def _batch(data: Mapping[str, np.ndarray], idx: torch.Tensor, device: str) -> dict[str, torch.Tensor]:
    rows = idx.numpy()
    return {k: torch.from_numpy(np.asarray(data[k][rows], dtype=np.float32)).to(device) for k in INPUT_KEYS}


def _proper(box: torch.Tensor, min_side: float) -> torch.Tensor:
    return ((box[:, 2] - box[:, 0]) >= min_side) & ((box[:, 3] - box[:, 1]) >= min_side)


def box_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Element-wise IoU of [B, 4] boxes; 0 for an empty union."""
    iw = (torch.minimum(a[:, 2], b[:, 2]) - torch.maximum(a[:, 0], b[:, 0])).clamp(min=0)
    ih = (torch.minimum(a[:, 3], b[:, 3]) - torch.maximum(a[:, 1], b[:, 1])).clamp(min=0)
    inter = iw * ih
    union = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    return torch.where(union > 0, inter / union.clamp(min=1e-12), torch.zeros_like(inter))


def encode_deltas(box: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """R-CNN deltas (dx, dy, log dw, log dh) moving `box` onto `gt`."""
    w, h = box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]
    gw, gh = gt[:, 2] - gt[:, 0], gt[:, 3] - gt[:, 1]
    return torch.stack([(gt[:, 0] + gw / 2 - box[:, 0] - w / 2) / w, (gt[:, 1] + gh / 2 - box[:, 1] - h / 2) / h,
                        torch.log(gw / w), torch.log(gh / h)], 1)


def decode_deltas(box: torch.Tensor, d: torch.Tensor, wh: torch.Tensor | None, max_log: float) -> torch.Tensor:
    """Apply unscaled deltas with the log-size clamp, clipped to the image unless `wh` is None."""
    w, h = box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]
    cx, cy = box[:, 0] + w / 2 + d[:, 0] * w, box[:, 1] + h / 2 + d[:, 1] * h
    nw, nh = w * torch.exp(d[:, 2].clamp(-max_log, max_log)), h * torch.exp(d[:, 3].clamp(-max_log, max_log))
    out = torch.stack([cx - nw / 2, cy - nh / 2, cx + nw / 2, cy + nh / 2], 1)
    if wh is None:
        return out
    return torch.minimum(out.clamp(min=0.0), torch.cat([wh, wh], 1))


def jitter(box: torch.Tensor, wh: torch.Tensor, cfg: RefineTrainConfig, refine: RefineConfig,
           gen: torch.Generator) -> torch.Tensor:
    """With probability jitter_p move a box by deltas ~ N(0, jitter_sigma); kept only if both boxes are proper."""
    d = torch.randn(box.shape, generator=gen, device=box.device) * cfg.jitter_sigma
    on = (torch.rand(box.shape[0], generator=gen, device=box.device) < cfg.jitter_p)[:, None]
    moved = decode_deltas(box, d, wh, refine.max_log_size)
    ok = on & _proper(moved, refine.min_side)[:, None] & _proper(box, refine.min_side)[:, None]
    return torch.where(ok, moved, box)


def head_loss(head: RefineHead, batch: Mapping[str, torch.Tensor], box_in: torch.Tensor, cfg: RefineTrainConfig,
              refine: RefineConfig) -> torch.Tensor:
    """BCE on the accept logit (GT box with IoU >= accept_iou) + smooth-L1 on the scaled deltas of proper boxes
    with a GT box and IoU > reg_min_iou (+ giou_weight x GIoU loss)."""
    has = ~torch.isnan(batch["gt"][:, 0])
    gt = torch.where(has[:, None], batch["gt"], box_in)
    overlap = torch.where(has, box_iou(box_in, gt), torch.zeros_like(has, dtype=box_in.dtype))
    reg = has & _proper(box_in, refine.min_side) & _proper(gt, refine.min_side) & (overlap > cfg.reg_min_iou)
    out = head({**batch, "box": box_in})
    loss = F.binary_cross_entropy_with_logits(out[:, 4], (has & (overlap >= cfg.accept_iou)).float())
    if not reg.any():
        return loss
    dstd = head.dstd
    deltas = out[reg, :4] * dstd
    target = encode_deltas(box_in[reg], gt[reg])
    # (deltas / dstd), not the raw output: the reference loss is taken on the rescaled deltas.
    loss = loss + F.smooth_l1_loss(deltas / dstd, target / dstd, beta=1.0)
    if cfg.giou_weight > 0:
        from torchvision.ops import generalized_box_iou_loss

        moved = decode_deltas(box_in[reg], deltas, None, refine.max_log_size)
        loss = loss + cfg.giou_weight * generalized_box_iou_loss(moved, gt[reg], reduction="mean")
    return loss


@torch.no_grad()
def eval_loss(head: RefineHead, data: Mapping[str, np.ndarray], cfg: RefineTrainConfig, refine: RefineConfig,
              device: str) -> float:
    """Mean loss at the tracked boxes (no jitter), batches of 4 x the training batch."""
    head.eval()
    total, count = 0.0, 0
    for idx in torch.arange(len(data["box"])).split(cfg.batch * 4):
        b = _batch(data, idx, device)
        total, count = total + float(head_loss(head, b, b["box"], cfg, refine)) * len(idx), count + len(idx)
    return total / max(count, 1)


def _epoch(head: RefineHead, opt: torch.optim.Optimizer, sched: Any, data: Mapping[str, np.ndarray],
           cfg: RefineTrainConfig, refine: RefineConfig, gen: torch.Generator, seed: int, device: str) -> float:
    head.train()
    total, count = 0.0, 0
    perm = torch.randperm(len(data["box"]), generator=torch.Generator().manual_seed(seed))
    for idx in perm.split(cfg.batch):
        b = _batch(data, idx, device)
        loss = head_loss(head, b, jitter(b["box"], b["wh"], cfg, refine, gen), cfg, refine)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        total, count = total + float(loss) * len(idx), count + len(idx)
    return total / max(count, 1)


def train_refine_head(train: Mapping[str, np.ndarray], holdout: Mapping[str, np.ndarray],
                      cfg: RefineTrainConfig, device: str = "cpu", refine: RefineConfig | None = None
                      ) -> dict[str, Any]:
    """AdamW + one-cycle schedule, box jitter, accept BCE + smooth-L1 deltas; best epoch by held-out loss.

    Returns {state, cfg, selection, history}, loadable by `RefineHead.load`.
    """
    refine = refine or RefineConfig()
    n = _check(train, "training")
    _check(holdout, "held-out")
    torch.manual_seed(cfg.seed)
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    head = RefineHead(hidden=cfg.hidden, dim=int(train["ctx_cls"].shape[1]), pool_cells=int(train["grid"].shape[1]),
                      grid=int(train["sims"].shape[-1]), delta_std=refine.delta_std).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * math.ceil(n / cfg.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=max(steps, 1))
    best_loss, best_state, best_epoch, history = math.inf, None, -1, []
    for epoch in range(cfg.epochs):
        loss = _epoch(head, opt, sched, train, cfg, refine, gen, cfg.seed + epoch, device)
        held = eval_loss(head, holdout, cfg, refine, device)
        history.append({"epoch": epoch, "train": loss, "holdout": held})
        if held < best_loss:
            best_loss, best_epoch = held, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    return {"state": best_state, "cfg": dataclasses.asdict(cfg),
            "selection": {"epoch": best_epoch, "holdout_loss": best_loss}, "history": history}
