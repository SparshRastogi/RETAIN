"""Learned verifier of a candidate's stored crops against the query (spec read_select_refine_conf 2.2).

Per stored crop of a tracked candidate: the product of its unit CLS with the query's unit CLS, the product of its unit
box token (mean of the pooled grid cells inside the tracked box) with the query's unit mean token, and 11 scalars.
A crop MLP, mean and max pooled over the candidate's crops, gives one logit per candidate.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
from torch import nn

from retain.config import SelectConfig
from retain.read.refine import kept_positions
from retain.types import Box, CropFeatures, QueryCropFeatures, TrackRecord

VERIFIER_COLUMNS: tuple[str, ...] = ("ver_logit", "ver_gap", "ver_n")
CROP_SCALARS: tuple[str, ...] = ("s_cls", "s_tok", "sim0_mean", "sim0_max", "sim1_mean", "sim1_max", "sim2_mean",
                                 "sim2_max", "box_frac", "score", "is_bwd")
"""The 11 scalar inputs per crop, after the two D-dimensional products."""
STD_FLOOR = 1e-6
"""Input columns with a training std at or below this are divided by 1."""


# ----------------------------------------------------------------------------------------------------------------
# Stored frames of a track
# ----------------------------------------------------------------------------------------------------------------

def visited_steps(record: TrackRecord) -> dict[int, tuple[Optional[Box], float, bool]]:
    """{frame: (box, tracker score, is_backward)} of every frame the track visited (backward pass last)."""
    out: dict[int, tuple[Optional[Box], float, bool]] = {}
    for steps, backward in ((record.forward, False), (record.backward, True)):
        for step in steps:
            out[int(step.frame)] = (step.box, float(step.score), backward)
    return out


def stored_frames(record: TrackRecord, query_frame: int, crop_cap: int) -> list[int]:
    """Frames of the stored crops: kept positions (stride doubling, cap C) over the sorted boxed frames < query."""
    run = sorted(f for f, (box, _, _) in visited_steps(record).items() if box is not None and f < int(query_frame))
    return [run[p] for p in kept_positions(len(run), crop_cap)] if run else []


# ----------------------------------------------------------------------------------------------------------------
# Per-crop inputs
# ----------------------------------------------------------------------------------------------------------------

def box_cells(box: Box, ctx: Box, g: int) -> np.ndarray:
    """bool [g, g]: cells of a context crop (ctx, image px, split into g x g cells) whose centres lie in the box;
    the cell nearest the box centre when none does."""
    x0, y0, x1, y1 = (float(v) for v in ctx)
    cx = x0 + (np.arange(g) + 0.5) * (x1 - x0) / g
    cy = y0 + (np.arange(g) + 0.5) * (y1 - y0) / g
    inx = (cx >= float(box[0])) & (cx <= float(box[2]))
    iny = (cy >= float(box[1])) & (cy <= float(box[3]))
    mask = iny[:, None] & inx[None, :]
    if mask.any():
        return mask
    bx, by = (float(box[0]) + float(box[2])) / 2, (float(box[1]) + float(box[3])) / 2
    out = np.zeros((g, g), dtype=bool)
    out[int(np.argmin(np.abs(cy - by))), int(np.argmin(np.abs(cx - bx)))] = True
    return out


def _unit(a: np.ndarray, what: str) -> np.ndarray:
    norm = np.linalg.norm(a, axis=-1, keepdims=True)
    if (norm <= 0).any() or not np.isfinite(norm).all():
        raise FloatingPointError(f"zero-norm or non-finite {what}")
    return a / norm


def _crop_scalars(crops: CropFeatures, i: int, g: int, sims: np.ndarray) -> list[float]:
    box, ctx = crops.box[i], crops.ctx[i]
    cells = box_cells(box, ctx, g)
    x0, y0, x1, y1 = (float(v) for v in ctx)
    bx = np.asarray(box, dtype=np.float64)
    frac = max(0.0, bx[2] - bx[0]) * max(0.0, bx[3] - bx[1]) / max(1e-9, (x1 - x0) * (y1 - y0))
    return [v for k in range(3) for v in (sims[i, k][cells].mean(), sims[i, k][cells].max())] + [frac]


def crop_inputs(crops: CropFeatures, query: QueryCropFeatures) -> np.ndarray:
    """float32 [n, 2 D + 11] per-crop inputs (CLS and box-token products with the query, plus 11 scalars)."""
    n = len(crops.frames)
    d = int(np.asarray(crops.ctx_cls).shape[-1]) if n else int(np.asarray(query.cls).shape[-1])
    if not n:
        return np.zeros((0, 2 * d + len(CROP_SCALARS)), dtype=np.float32)
    c = _unit(np.asarray(crops.ctx_cls, dtype=np.float64), "crop CLS")
    q = _unit(np.asarray(query.cls, dtype=np.float64)[None], "query CLS")
    qm = _unit(np.asarray(query.mean, dtype=np.float64)[None], "query mean token")
    grid = np.asarray(crops.grid, dtype=np.float64)
    gs = int(round(np.sqrt(grid.shape[1])))
    if gs * gs != grid.shape[1]:
        raise ValueError(f"grid of {grid.shape[1]} tokens is not square")
    sims = np.asarray(crops.sims, dtype=np.float64)
    g = sims.shape[-1]
    tok = [grid[i][box_cells(crops.box[i], crops.ctx[i], gs).reshape(-1)].mean(0) for i in range(n)]
    scal = np.asarray([_crop_scalars(crops, i, g, sims) for i in range(n)], dtype=np.float64)
    b = _unit(np.asarray(tok), "box token")
    cq, bq = c * q, b * qm
    score = np.nan_to_num(np.asarray(crops.score, dtype=np.float64), nan=0.0)
    columns = np.column_stack([cq.sum(1), bq.sum(1), scal, score, np.asarray(crops.is_backward, dtype=np.float64)])
    out = np.hstack([cq, bq, columns]).astype(np.float32)
    if not np.isfinite(out).all():
        raise FloatingPointError("non-finite verifier input")
    return out


# ----------------------------------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------------------------------

class VerifierNet(nn.Module):
    """Crop MLP, masked mean and max over crops, linear logit."""

    def __init__(self, d_in: int, hidden: Sequence[int], dropout: float) -> None:
        super().__init__()
        if len(hidden) != 2:
            raise ValueError(f"the verifier has two hidden layers, got {tuple(hidden)}")
        h1, h2 = (int(h) for h in hidden)
        self.crop = nn.Sequential(nn.Linear(d_in, h1), nn.GELU(), nn.Dropout(dropout), nn.Linear(h1, h2), nn.GELU())
        self.head = nn.Linear(2 * h2, 1)

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """inputs [B, k, d_in], mask bool [B, k] -> logits [B]."""
        h = self.crop(inputs)
        w = mask.unsqueeze(-1).to(h.dtype)
        mean = (h * w).sum(1) / w.sum(1).clamp(min=1.0)
        top = h.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(1).values
        return self.head(torch.cat([mean, top], -1)).squeeze(-1)


def pad_inputs(inputs: Sequence[np.ndarray], mean: np.ndarray, std: np.ndarray,
               cap: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Standardised float32 [B, k, d] inputs and bool [B, k] mask, k = min(cap, most crops) (at least 1)."""
    k = max(1, min(cap, max(len(x) for x in inputs)))
    x = np.zeros((len(inputs), k, len(mean)), dtype=np.float32)
    m = np.zeros((len(inputs), k), dtype=bool)
    for i, a in enumerate(inputs):
        a = a[:k]
        x[i, :len(a)] = (a - mean) / std
        m[i, :len(a)] = True
    return torch.from_numpy(x), torch.from_numpy(m)


class Verifier:
    """A verifier with its standardiser and crop cap."""

    def __init__(self, net: VerifierNet, mean: np.ndarray, std: np.ndarray, cap: int, batch: int) -> None:
        self.net = net.eval()
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.cap = int(cap)
        self.batch = int(batch)

    @classmethod
    def from_bundle(cls, bundle: Mapping[str, Any], cfg: SelectConfig | None = None) -> "Verifier":
        """Build from the `verifier` entry of the chooser bundle (state, mean, std, d_in, cfg, cap)."""
        cfg = cfg or SelectConfig()
        missing = [k for k in ("state", "mean", "std", "d_in", "cfg", "cap") if k not in bundle]
        if missing:
            raise ValueError(f"verifier bundle lacks {missing}")
        # the stored training settings name the hidden sizes h1, h2
        hp = bundle["cfg"]
        net = VerifierNet(int(bundle["d_in"]), (hp["h1"], hp["h2"]), float(hp["dropout"]))
        net.load_state_dict({k: torch.from_numpy(np.asarray(v)) for k, v in bundle["state"].items()})
        std = np.asarray(bundle["std"], dtype=np.float32)
        if (std <= STD_FLOOR).any():
            raise ValueError("verifier std must be floored at 1 for constant inputs")
        return cls(net, bundle["mean"], std, int(bundle["cap"]), cfg.verify_batch)

    @torch.no_grad()
    def logits(self, inputs: Sequence[np.ndarray]) -> np.ndarray:
        """float64 [M] logits of the M candidates' crop inputs; 0 for a candidate with no crops."""
        out = np.zeros(len(inputs))
        have = [i for i, x in enumerate(inputs) if len(x)]
        if not have:
            return out
        for part in np.array_split(np.asarray(have), max(1, int(np.ceil(len(have) / self.batch)))):
            if len(part):
                x, m = pad_inputs([inputs[i] for i in part], self.mean, self.std, self.cap)
                out[part] = self.net(x, m).numpy()
        return out


def verifier_columns(logits: np.ndarray, num_crops: np.ndarray) -> np.ndarray:
    """[M, 3] (ver_logit, ver_gap, ver_n); the gap ignores candidates with no crops."""
    logits = np.asarray(logits, dtype=np.float64)
    counts = np.asarray(num_crops).astype(np.int64)
    if logits.shape != counts.shape:
        raise ValueError(f"logits {logits.shape} and crop counts {counts.shape} differ")
    out = np.zeros((len(logits), 3), dtype=np.float64)
    for r, (s, k) in enumerate(zip(logits.tolist(), counts.tolist())):
        others = [logits[o] for o in range(len(logits)) if o != r and counts[o] > 0]
        gap = float(s) - max(others) if k > 0 and others else 0.0
        out[r] = (float(s) if k > 0 else 0.0, gap, float(k))
    return out
