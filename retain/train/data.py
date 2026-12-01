"""Training sets built from memory replays and stored tracks (spec read_rerank 4, read_select_refine_conf 4)."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import torch

from retain.config import ReadConfig, RetainConfig
from retain.memory.slots import DTYPES, SlotMemory, frames_before, prepare_tokens, token_centers
from retain.read.features import FEATURE_NAMES, candidate_features
from retain.read.retrieve import observation_window, retrieve
from retain.regions.cache import read_clip_regions, read_query_cues, read_query_index
from retain.types import ClipRegions, FrameWrite, GroundTruth, Query, VisualCrop

NO_GT = -1
"""First / last ground-truth frame of a query without ground truth."""


@dataclass(frozen=True)
class RerankSet:
    """Re-ranker set of Q queries: features float32 [Q, N, 28], mask bool [Q, N], frames int64 [Q, N] (-1 = none),
    windows int64 [Q, N, 2] (cost windows), gt int64 [Q, 2] (first, last GT frame, -1 = none), query_frame int64 [Q],
    h int64 [Q] (written frames before the query within the hit tolerance of the GT), qids, clip_uids."""

    features: np.ndarray
    mask: np.ndarray
    frames: np.ndarray
    windows: np.ndarray
    gt: np.ndarray
    query_frame: np.ndarray
    h: np.ndarray
    qids: tuple[str, ...]
    clip_uids: tuple[str, ...]


@dataclass(frozen=True)
class TableSet:
    """Tabular set for the chooser or confidence: X float64 [n, F], target, group (video uid) and query id per row."""

    features: np.ndarray
    feature_names: tuple[str, ...]
    target: np.ndarray
    groups: tuple[str, ...]
    qids: tuple[str, ...]


# ----------------------------------------------------------------------------------------------------------------
# Memory replay
# ----------------------------------------------------------------------------------------------------------------

def replay(regions: ClipRegions, queries: Sequence[Query], cfg: RetainConfig,
           read: Callable[[Query, SlotMemory], Any], device: torch.device | str = "cpu"
           ) -> tuple[dict[str, Any], list[FrameWrite]]:
    """Write the clip's cached frames in order; before writing frame f, read every query with query_frame <= f.

    Writing stops once every query has been read (spec memory_write 2.3, read_rerank pitfall 12).
    Returns ({qid: read(query, memory)}, the frame writes).
    """
    order = sorted(queries, key=lambda q: q.query_frame)
    tokens = prepare_tokens(regions.tokens, device, DTYPES[cfg.memory.store_dtype])
    centers = token_centers(regions.points, cfg.regions.region_input)
    memory = SlotMemory(cfg, int(regions.tokens.shape[1]), device)
    frames = [int(f) for f in regions.frame_numbers]
    reads: dict[str, Any] = {}
    writes: list[FrameWrite] = []
    qi = 0
    for t, frame in enumerate(frames + [None]):
        while qi < len(order) and (frame is None or order[qi].query_frame <= frame):
            reads[order[qi].qid] = read(order[qi], memory)
            qi += 1
        if qi == len(order) or frame is None:
            break
        a, b = int(regions.offsets[t]), int(regions.offsets[t + 1])
        if a == b:
            continue
        rows = np.arange(a, b, dtype=np.int64)
        writes.append(memory.write(tokens[a:b], centers[a:b], frame, float(regions.timestamps_sec[t]), rows))
    return reads, writes


# ----------------------------------------------------------------------------------------------------------------
# Re-ranker set
# ----------------------------------------------------------------------------------------------------------------

def _visual_crop(record: Mapping[str, Any]) -> Optional[VisualCrop]:
    crop = record.get("visual_crop")
    if not crop:
        return None
    return VisualCrop(frame_number=int(crop["frame_number"]), x=float(crop["x"]), y=float(crop["y"]),
                      width=float(crop["width"]), height=float(crop["height"]),
                      original_width=int(crop["original_width"]), original_height=int(crop["original_height"]))


def clip_queries(index: Mapping[str, Mapping[str, Any]], clip_uid: str,
                 ground_truth: Mapping[str, GroundTruth]) -> list[Query]:
    """Queries of one clip in cue-index order."""
    out = []
    for qid, rec in index.items():
        if rec.get("clip_uid") != clip_uid:
            continue
        gt = ground_truth.get(qid)
        out.append(Query(qid=qid, clip_uid=clip_uid, video_uid=gt.video_uid if gt else "",
                         annotation_index=int(rec.get("annotation_index", 0)),
                         query_set_key=str(rec.get("query_set_key", "")), query_frame=int(rec["query_frame"]),
                         visual_crop=_visual_crop(rec)))
    return out


def gt_span(gt: Optional[GroundTruth]) -> tuple[int, int]:
    """(first, last) frame of the ground-truth track, (NO_GT, NO_GT) without one."""
    if gt is None or not gt.boxes:
        return NO_GT, NO_GT
    return int(gt.boxes[0][0]), int(gt.boxes[-1][0])


def is_hit(frame: int, span: tuple[int, int], query_frame: int, tolerance: int) -> bool:
    """A frame hits a query if it lies within `tolerance` frames of the GT track and before the query."""
    if span[0] == NO_GT:
        return False
    return span[0] - tolerance <= frame <= span[1] + tolerance and frame < query_frame


def _cost_config(cfg: RetainConfig) -> RetainConfig:
    """The config whose observations use the training-cost gap (only observation starts depend on the gap)."""
    return replace(cfg, memory=replace(cfg.memory, observation_gap_sec=cfg.train.rerank.cost_gap_sec))


def _query_rows(cfg: RetainConfig, cues: Mapping[str, np.ndarray],
                frame_numbers: Sequence[int]) -> Callable[[Query, SlotMemory], dict]:
    """The read of one query: its candidate features, mask, frames and cost windows."""
    n_max, pad = cfg.read.num_candidates, cfg.train.rerank.cost_end_pad_frames

    def read(query: Query, memory: SlotMemory) -> dict:
        cands = retrieve(memory, torch.as_tensor(cues[query.qid]), cfg)
        x, mask = candidate_features(cands, memory.bank, query, frames_before(frame_numbers, query.query_frame),
                                     memory.slots_used(), cfg.read, cfg.frames.source_fps)
        frames = np.full(n_max, -1, dtype=np.int64)
        windows = np.full((n_max, 2), -1, dtype=np.int64)
        for j, c in enumerate(cands):
            w = observation_window(c, query.query_frame, pad)
            frames[j], windows[j] = c.frame, (w.lo, w.hi)
        return {"features": x, "mask": mask, "frames": frames, "windows": windows}

    return read


def build_rerank_set(clip_dirs: Sequence[Path], cue_dir: Path, ground_truth: Mapping[str, GroundTruth],
                     cfg: RetainConfig, device: torch.device | str = "cpu") -> RerankSet:
    """Replay the memory of each clip and collect the candidates and features of its queries.

    Clips in uid order, queries in cue-index order per clip (spec read_rerank pitfall 17). Candidate windows use the
    training-cost gap and end pad (`train.rerank`).
    """
    index = read_query_index(cue_dir)
    cues = {qid: c.cue for qid, c in read_query_cues(cue_dir).items()}
    cost_cfg, tol = _cost_config(cfg), cfg.train.rerank.hit_tolerance_frames
    rows: list[dict] = []
    for clip_dir in sorted((Path(d) for d in clip_dirs), key=lambda p: p.name):
        regions = read_clip_regions(clip_dir)
        queries = clip_queries(index, regions.clip_uid, ground_truth)
        missing = [q.qid for q in queries if q.qid not in cues]
        if missing:
            raise ValueError(f"{len(missing)} queries of {regions.clip_uid} have no cue, e.g. {missing[:3]}")
        frames = [int(f) for f in regions.frame_numbers]
        reads, _ = replay(regions, queries, cost_cfg, _query_rows(cost_cfg, cues, frames), device)
        for q in queries:
            span = gt_span(ground_truth.get(q.qid))
            h = sum(is_hit(f, span, q.query_frame, tol) for f in frames[:frames_before(frames, q.query_frame)])
            rows.append({**reads[q.qid], "gt": span, "query_frame": q.query_frame, "h": h, "qid": q.qid,
                         "clip_uid": regions.clip_uid})
    return _stack(rows, cfg)


def _stack(rows: list[dict], cfg: RetainConfig) -> RerankSet:
    n, f = cfg.read.num_candidates, len(FEATURE_NAMES)
    if not rows:
        return RerankSet(np.zeros((0, n, f), np.float32), np.zeros((0, n), bool), np.zeros((0, n), np.int64),
                         np.zeros((0, n, 2), np.int64), np.zeros((0, 2), np.int64), np.zeros(0, np.int64),
                         np.zeros(0, np.int64), (), ())
    return RerankSet(features=np.stack([r["features"] for r in rows]), mask=np.stack([r["mask"] for r in rows]),
                     frames=np.stack([r["frames"] for r in rows]), windows=np.stack([r["windows"] for r in rows]),
                     gt=np.asarray([r["gt"] for r in rows], np.int64),
                     query_frame=np.asarray([r["query_frame"] for r in rows], np.int64),
                     h=np.asarray([r["h"] for r in rows], np.int64), qids=tuple(r["qid"] for r in rows),
                     clip_uids=tuple(r["clip_uid"] for r in rows))


# ----------------------------------------------------------------------------------------------------------------
# Files
# ----------------------------------------------------------------------------------------------------------------

_KINDS = {"rerank": RerankSet, "table": TableSet}
_TEXT = {"qids", "clip_uids", "groups", "feature_names"}


def save_set(data: RerankSet | TableSet, path: str | Path) -> None:
    """Write a set as an uncompressed npz (text columns as unicode arrays)."""
    kind = next((k for k, cls in _KINDS.items() if isinstance(data, cls)), None)
    if kind is None:
        raise TypeError(f"cannot save {type(data).__name__}")
    arrays = {fl.name: np.asarray(getattr(data, fl.name), dtype=str if fl.name in _TEXT else None)
              for fl in fields(data)}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("wb") as fh:
        np.savez(fh, kind=np.asarray(kind), **arrays)
    tmp.replace(path)


def load_set(path: str | Path) -> RerankSet | TableSet:
    with np.load(Path(path), allow_pickle=False) as npz:
        kind = str(npz["kind"])
        if kind not in _KINDS:
            raise ValueError(f"{path}: unknown set kind {kind!r}")
        cls = _KINDS[kind]
        values = {fl.name: npz[fl.name] for fl in fields(cls)}
    return cls(**{k: tuple(str(s) for s in v.tolist()) if k in _TEXT else v for k, v in values.items()})


# ----------------------------------------------------------------------------------------------------------------
# Folds and standardisers
# ----------------------------------------------------------------------------------------------------------------

def group_folds(groups: Sequence[str], folds: int, seed: int) -> np.ndarray:
    """int [n] fold index per row; all rows of a group share a fold.

    The sorted distinct groups are shuffled with `numpy.random.default_rng(seed)` and dealt round-robin.
    """
    if folds < 2:
        raise ValueError(f"need at least 2 folds, got {folds}")
    uniq = sorted(set(groups))
    perm = np.random.default_rng(seed).permutation(len(uniq))
    fold = {uniq[p]: i % folds for i, p in enumerate(perm)}
    return np.asarray([fold[g] for g in groups], dtype=np.int64)


def fit_standardiser(rows: np.ndarray, floor: float = ReadConfig.std_floor) -> tuple[np.ndarray, np.ndarray]:
    """(mean, std) float32 [F] over the rows [n, F] in float64, population std; std < floor becomes inf (the
    feature then standardises to 0)."""
    x = torch.as_tensor(np.asarray(rows)).double()
    if x.dim() != 2 or x.shape[0] < 1:
        raise ValueError(f"cannot fit a standardiser on rows of shape {tuple(x.shape)}")
    std = x.std(0, unbiased=False)
    std = torch.where(std < floor, torch.full_like(std, math.inf), std)
    return x.mean(0).float().numpy(), std.float().numpy()


def standardise(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """(x - mean) / std in float64 with the float32 statistics."""
    return (np.asarray(x, dtype=np.float64) - np.asarray(mean).astype(np.float64)) / np.asarray(std).astype(np.float64)
