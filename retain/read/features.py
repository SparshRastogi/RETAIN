"""Re-ranker features phi_j of the N candidates (spec read_rerank 2.2)."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from retain.config import ReadConfig
from retain.types import Candidate, Query, SlotBank, VisualCrop

FEATURE_NAMES: tuple[str, ...] = (
    "cos", "rank", "gap_top1", "gap_next", "log_sec_before", "log_sec_since_add", "log_life", "log_n_upd",
    "cx", "cy", "centre_dist",
    "frame_max_cos", "frame_log_n_above", "frame_frac_above", "frame_minus_slot",
    "time_rank", "is_latest", "sim_max_other", "sim_mean_other", "n_later_similar", "later_best_gap",
    "crop_log_area", "crop_log_aspect", "has_crop", "log_frames_before", "log_query_sec", "n_valid_frac",
    "log_slots_used",
)
"""Column order of the 28 re-ranker features (the order of the released re-ranker weights)."""

FRAME_FEATURES: tuple[str, ...] = ("frame_max_cos", "frame_log_n_above", "frame_frac_above", "frame_minus_slot")
"""Columns that would re-read stored video tokens; they are not computed and always zero."""

NO_CROP: tuple[float, float, float] = (0.0, 0.0, 0.0)
"""(crop_log_area, crop_log_aspect, has_crop) of a query without a usable crop box."""


def _slot_rows(candidates: Sequence[Candidate], query_frame: int, fps: float) -> list[list[float]]:
    scores = [c.score for c in candidates]
    now = query_frame / fps
    rows = []
    for i, c in enumerate(candidates):
        gap_next = c.score - scores[i + 1] if i + 1 < len(candidates) else 0.0
        cx, cy = c.center
        rows.append([c.score, float(i), scores[0] - c.score, gap_next,
                     math.log1p(max(0.0, (query_frame - c.frame) / fps)),
                     math.log1p(max(0.0, now - c.t_add)), math.log1p(max(0.0, c.t_last - c.t_add)),
                     math.log1p(max(0.0, c.n_upd)), cx, cy, math.hypot(cx - 0.5, cy - 0.5)])
    return rows


def _cross_rows(candidates: Sequence[Candidate], bank: SlotBank, same_similarity: float) -> list[list[float]]:
    slots = [c.slot for c in candidates]
    a = bank.a[slots].detach().double()
    sim = (a @ a.T).cpu().tolist()
    times = [c.t_last for c in candidates]
    scores = [c.score for c in candidates]
    n = len(candidates)
    rows = []
    for i in range(n):
        others = [j for j in range(n) if j != i]
        later = [j for j in others if times[j] > times[i]]
        rows.append([len(later) / max(1, n - 1), float(not later),
                     max((sim[i][j] for j in others), default=0.0),
                     sum(sim[i][j] for j in others) / len(others) if others else 0.0,
                     float(sum(1 for j in later if sim[i][j] >= same_similarity)),
                     max((scores[j] - scores[i] for j in later), default=0.0)])
    return rows


def crop_features(crop: VisualCrop | None) -> tuple[float, float, float]:
    """(log of the crop's area fraction, log of its aspect w / h, 1.0); NO_CROP without a positive finite box."""
    if crop is None:
        return NO_CROP
    values = (crop.width, crop.height, crop.original_width, crop.original_height)
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0
               for v in values):
        return NO_CROP
    w, h, ow, oh = (float(v) for v in values)
    return math.log(w * h / (ow * oh)), math.log(w / h), 1.0


def _zeroed_columns(cfg: ReadConfig) -> list[int]:
    unknown = sorted(set(cfg.dropped_features) - set(FEATURE_NAMES))
    if unknown:
        raise ValueError(f"unknown re-ranker features in read.dropped_features: {unknown}")
    names = set(cfg.dropped_features) | set(FRAME_FEATURES)
    return [k for k, name in enumerate(FEATURE_NAMES) if name in names]


def candidate_features(candidates: Sequence[Candidate], bank: SlotBank, query: Query, frames_before: int,
                       slots_used: int, cfg: ReadConfig, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """float32 [N, 28] features (built in float64) and bool [N] mask of real candidates; padding rows are zero.

    Columns in `cfg.dropped_features` are zero.
    """
    n_max, n = cfg.num_candidates, len(candidates)
    if n > n_max:
        raise ValueError(f"{query.qid}: {n} candidates for N = {n_max}")
    if fps <= 0 or frames_before < 0 or slots_used < 0:
        raise ValueError(f"need fps > 0 and non-negative counts, got {fps}, {frames_before}, {slots_used}")
    zeroed = _zeroed_columns(cfg)
    out = np.zeros((n_max, len(FEATURE_NAMES)), dtype=np.float64)
    mask = np.arange(n_max) < n
    if n == 0:
        return out.astype(np.float32), mask
    frame_zeros = [0.0] * len(FRAME_FEATURES)
    query_row = [*crop_features(query.visual_crop), math.log1p(frames_before), math.log1p(query.query_frame / fps),
                 n / n_max, math.log1p(slots_used)]
    rows = [s + frame_zeros + c + query_row for s, c in zip(_slot_rows(candidates, query.query_frame, fps),
                                                          _cross_rows(candidates, bank, cfg.same_object_similarity))]
    out[:n] = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(out).all():
        raise ValueError(f"{query.qid}: non-finite re-ranker features")
    out[:, zeroed] = 0.0
    return out.astype(np.float32), mask
