"""Query encoding from the visual crop (spec regions 2.6, data_eval 2d)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from retain.config import RegionsConfig
from retain.data.frames import frame_batch
from retain.regions.ren import grid_points
from retain.regions.tokens import FeatureEncoder, point_cells, pool_tokens
from retain.types import Box, Query, QueryCue, VisualCrop


def crop_box(crop: VisualCrop, size: int) -> Box:
    """Crop box in the `size` x `size` squash: x scaled by size / original_width, y by size / original_height."""
    ow, oh = float(crop.original_width), float(crop.original_height)
    if ow <= 0 or oh <= 0:
        raise ValueError(f"bad original size {ow} x {oh}")
    sx, sy = size / ow, size / oh
    x, y = float(crop.x), float(crop.y)
    return x * sx, y * sy, (x + float(crop.width)) * sx, (y + float(crop.height)) * sy


def crop_cells(box: Box, cfg: RegionsConfig) -> tuple[np.ndarray, bool]:
    """Sorted unique feature cells of the query-grid points inside `box` (inclusive), and the fallback flag.

    If no point is inside, the single point nearest the box centre is used (first on ties).
    """
    pts = grid_points(cfg.region_input, cfg.query_grid).astype(np.float64)
    ys, xs = pts[:, 0], pts[:, 1]
    x0, y0, x1, y1 = box
    inside = (xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)
    fallback = not inside.any()
    if fallback:
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        idx = np.array([int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))])
    else:
        idx = np.flatnonzero(inside)
    return np.unique(point_cells(pts[idx], cfg.patch_grid, cfg.region_input)), fallback


def cue_order(queries: Sequence[Query]) -> list[str]:
    """Query ids grouped by (clip_uid, crop frame) in first-appearance order, annotation order within a group."""
    groups: dict[tuple[str, int], list[str]] = {}
    for q in queries:
        groups.setdefault((q.clip_uid, int(q.visual_crop.frame_number)), []).append(q.qid)
    return [qid for group in groups.values() for qid in group]


def query_cue(features: torch.Tensor, query: Query, cfg: RegionsConfig) -> QueryCue:
    """Query cue from the crop frame's patch features fp32 [37 * 37, D] (one encode can serve several queries)."""
    cells, fallback = crop_cells(crop_box(query.visual_crop, cfg.region_input), cfg)
    pairs = np.stack([np.zeros_like(cells), cells], axis=1)
    cue = F.normalize(pool_tokens(features, pairs, 1)[0], dim=0)
    return QueryCue(qid=query.qid, cue=cue.float().cpu().numpy(), n_cells=len(cells), fallback=fallback)


def encode_query(frame: np.ndarray | torch.Tensor, query: Query, encoder: FeatureEncoder,
                 cfg: RegionsConfig) -> QueryCue:
    """Unit float32 [D] mean of the crop-frame features over the crop cells (frame: uint8 [H, W, 3])."""
    return query_cue(encoder(frame_batch(frame))[0], query, cfg)
