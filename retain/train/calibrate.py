"""Calibration of theta by matching the slot creation (ADD) rate of a reference (spec memory_write 4).

theta lies on the grid i / grid. Every evaluated theta is a full, fresh write of every sample clip at that theta (the
ADD rate depends on theta through the whole write history). The search evaluates the reference index first, then
bisects the bracket on the far side of it for the first grid point whose rate reaches the target, and picks the
evaluated point with the closest rate (ties: closer to the reference index, then the smaller theta).
"""

from __future__ import annotations

import random
from dataclasses import replace
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

import numpy as np
import torch

from retain.config import CalibrateConfig, MemoryConfig, RetainConfig
from retain.memory.slots import DTYPES, SlotMemory, prepare_tokens, token_centers
from retain.regions.cache import read_clip_regions
from retain.types import ADD


def calibration_clips(candidates: Sequence[str], holdout: Sequence[str], is_complete: Callable[[str], bool],
                      cfg: CalibrateConfig) -> list[str]:
    """`cfg.num_clips` training clips (sorted): the sorted candidates minus the held-out clips, shuffled with
    `random.Random(seed)`, taking the first complete ones."""
    hold = set(holdout)
    pool = sorted(u for u in set(candidates) if u not in hold)
    random.Random(cfg.seed).shuffle(pool)
    out = []
    for uid in pool:
        if is_complete(uid):
            out.append(uid)
            if len(out) == cfg.num_clips:
                return sorted(out)
    raise ValueError(f"only {len(out)} complete training clips, need {cfg.num_clips}")


def _clip_actions(clip_dir: Path, cfg: RetainConfig, stop_frame: Optional[int], device: str) -> tuple[int, int]:
    """(ADD count, token count) of one clip written in order, frames >= stop_frame not written."""
    regions = read_clip_regions(clip_dir)
    tokens = prepare_tokens(regions.tokens, device, DTYPES[cfg.memory.store_dtype])
    centers = token_centers(regions.points, cfg.regions.region_input)
    memory = SlotMemory(cfg, int(regions.tokens.shape[1]), device)
    adds = total = 0
    for t, frame in enumerate(int(f) for f in regions.frame_numbers):
        if stop_frame is not None and frame >= stop_frame:
            break
        a, b = int(regions.offsets[t]), int(regions.offsets[t + 1])
        if a == b:
            continue
        rows = np.arange(a, b, dtype=np.int64)
        actions = memory.write(tokens[a:b], centers[a:b], frame, float(regions.timestamps_sec[t]), rows).actions
        adds, total = adds + int((actions == ADD).sum()), total + len(actions)
    return adds, total


def add_rate(clip_dirs: Sequence[Path], theta: float, num_slots: int, *,
             last_query_frames: Mapping[str, int] | None = None, memory: MemoryConfig | None = None,
             device: str = "cpu") -> float:
    """Fraction of written tokens that ADD a slot when replaying the clips at `theta`.

    last_query_frames: per clip uid, the last query frame; the clip is written up to (not including) it, as the
    pipeline stops writing once every query is read. None writes every frame.
    """
    base = memory or MemoryConfig()
    cfg = replace(RetainConfig(), memory=replace(base, theta=float(theta), num_slots=int(num_slots)))
    adds = total = 0
    with torch.no_grad():
        for clip_dir in clip_dirs:
            clip_dir = Path(clip_dir)
            stop = None if last_query_frames is None else int(last_query_frames[clip_dir.name])
            a, n = _clip_actions(clip_dir, cfg, stop, device)
            adds, total = adds + a, total + n
    return adds / total if total else 0.0


def _pick(evals: Mapping[int, float], target: float, ref: int) -> int:
    return min(evals, key=lambda i: (abs(evals[i] - target), abs(i - ref), i))


def calibrate_theta(clip_dirs: Sequence[Path], target_rate: float, cfg: CalibrateConfig, *,
                    last_query_frames: Mapping[str, int] | None = None, memory: MemoryConfig | None = None,
                    device: str = "cpu") -> tuple[float, np.ndarray]:
    """theta on the grid whose ADD rate is closest to `target_rate` among the evaluated grid points, and the rate of
    every grid value (float64 [grid + 1], NaN where not evaluated).

    Grid index 0 (theta = 0) is not a valid write threshold; the lower bracket starts at index 1.
    """
    if not 0.0 <= target_rate <= 1.0:
        raise ValueError(f"target ADD rate must be in [0, 1], got {target_rate}")
    if abs(cfg.reference_index / cfg.grid - cfg.reference_theta) > 1e-12:
        raise ValueError("train.calibrate.reference_theta must equal reference_index / grid")
    evals: dict[int, float] = {}

    def rate(i: int) -> float:
        if i not in evals:
            evals[i] = add_rate(clip_dirs, i / cfg.grid, cfg.num_slots, last_query_frames=last_query_frames,
                                memory=memory, device=device)
        return evals[i]

    ref = cfg.reference_index
    if rate(ref) != target_rate:
        lo, hi = (ref, cfg.grid) if rate(ref) < target_rate else (1, ref)
        if rate(hi) < target_rate or rate(lo) >= target_rate:
            raise ValueError(f"no theta on the grid reaches ADD rate {target_rate:.4f} in [{lo}, {hi}] / {cfg.grid}")
        while hi - lo > 1:  # invariant: rate(lo) < target <= rate(hi)
            mid = (lo + hi) // 2
            if rate(mid) >= target_rate:
                hi = mid
            else:
                lo = mid
    rates = np.full(cfg.grid + 1, np.nan)
    for i, r in evals.items():
        rates[i] = r
    return _pick(evals, target_rate, ref) / cfg.grid, rates
