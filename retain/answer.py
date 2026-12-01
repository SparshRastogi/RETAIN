"""Answering one query from the memory: retrieve, re-rank, track, verify, choose, refine and score.

The stages are the modules of `retain.read` and `retain.track`; this module assembles them in the order of the
paper's read operator and gathers what each stage needs from the memory at query time (run starts, the region
points and boxes of the writes, the observation windows). Track records and crop features come from interchangeable
sources, so the same read runs live (SAM 3 and the crop encoder on the frames) or on stored tracks and crop caches.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

import numpy as np

from retain.config import RegionsConfig, RetainConfig, SelectConfig, TrackConfig
from retain.memory.slots import SlotMemory
from retain.paths import Paths
from retain.read.choose import Chooser, RunStats, answer_features, choice_rows, choose, design_matrix
from retain.read.confidence import RankAverage, assemble_response
from retain.read.features import FEATURE_NAMES, candidate_features
from retain.read.refine import RefineHead, context_box, crop_contexts, crop_query, jpeg_roundtrip, refine_track
from retain.read.rerank import Reranker, rerank_order, top_choices
from retain.read.retrieve import observation_window, read_slots, retrieve
from retain.read.verify import crop_inputs, stored_frames, verifier_columns, visited_steps
from retain.regions.ren import grid_points
from retain.track.tracker import ClipFrames, Sam3Tracker, annotation_scale, answer_boxes, group_plans, is_lost
from retain.track.tracker import plan_track
from retain.types import (ADD, Box, Candidate, CropFeatures, FrameWrite, Query, QueryCropFeatures, QueryCue,
                          Response, TrackPlan, TrackRecord)

RUN_FEATURE_PREFIX = "run_log_sec@"
"""Answer features `run_log_sec@<g>` give the run length of the candidate's slot under observation gap g seconds."""


# ----------------------------------------------------------------------------------------------------------------
# Learned heads
# ----------------------------------------------------------------------------------------------------------------

def run_gaps(names: Sequence[str]) -> tuple[str, ...]:
    """Gap keys (seconds, as written in the feature names) of the `run_log_sec@<g>` features, numerically sorted."""
    keys = {n[len(RUN_FEATURE_PREFIX):] for n in names if n.startswith(RUN_FEATURE_PREFIX)}
    return tuple(sorted(keys, key=float))


@dataclass(frozen=True)
class Heads:
    """The learned components of the read."""

    reranker: Reranker
    chooser: Chooser
    refine_head: RefineHead
    confidence: RankAverage

    @property
    def run_gaps(self) -> tuple[str, ...]:
        """Gap keys whose run starts the chooser and the confidence read."""
        return run_gaps((*self.chooser.feature_names, *self.confidence.feature_names))


def load_heads(cfg: RetainConfig, paths: Paths) -> Heads:
    """Load the re-ranker, the verifier + chooser bundle, the refinement head and the confidence bundle."""
    chooser = Chooser.load(paths.require("weights.chooser"), cfg.select)
    if chooser.margin != cfg.select.choose_margin:
        raise ValueError(f"select.choose_margin {cfg.select.choose_margin} differs from the chooser bundle's "
                         f"margin {chooser.margin}")
    return Heads(reranker=Reranker.load(paths.require("weights.reranker")), chooser=chooser,
                 refine_head=RefineHead.load(paths.require("weights.refine_head")),
                 confidence=RankAverage.load(paths.require("weights.confidence"), cfg.confidence))


# ----------------------------------------------------------------------------------------------------------------
# What the memory keeps for the read besides the slot bank
# ----------------------------------------------------------------------------------------------------------------

class RunStarts:
    """Start frame of each slot's current run under several observation gaps (spec read_rerank 2.3).

    A write to a slot starts a new run if it ADDs the slot or comes more than round(g * fps) native frames after the
    slot's previous write; otherwise the run continues.
    """

    def __init__(self, gaps: Sequence[str], num_slots: int, fps: float) -> None:
        self.gaps = tuple(gaps)
        self._gap_frames = {g: round(float(g) * fps) for g in self.gaps}
        self._last = np.full(num_slots, -1, dtype=np.int64)
        self._start = {g: np.full(num_slots, -1, dtype=np.int64) for g in self.gaps}

    def update(self, write: FrameWrite) -> None:
        """Account for one written frame."""
        slots = np.asarray(write.slots, dtype=np.int64)
        written = np.unique(slots[slots >= 0])
        if not len(written):
            return
        frame = int(write.frame_number)
        added = np.isin(written, slots[np.asarray(write.actions) == ADD])
        prev = self._last[written]
        for g, gap in self._gap_frames.items():
            restart = added | (prev < 0) | (frame - prev > gap)
            start = self._start[g].copy()
            start[written[restart]] = frame
            self._start[g] = start
        last = self._last.copy()
        last[written] = frame
        self._last = last

    def starts(self, slot: int) -> dict[str, int]:
        """{gap key: run start frame} of a written slot."""
        if self._last[slot] < 0:
            raise ValueError(f"slot {slot} has never been written")
        return {g: int(self._start[g][slot]) for g in self.gaps}


def token_boxes(labels: np.ndarray, offsets: np.ndarray, cfg: RegionsConfig) -> np.ndarray:
    """float64 [N, 4] (x0, y0, x1, y1) box of every region token in the region squash.

    The box spans the prompt points of the token's region, widened by half a prompt cell and clipped to the squash.
    """
    offsets = np.asarray(offsets, dtype=np.int64)
    grid = grid_points(cfg.region_input, cfg.grid_prompts).astype(np.float64)
    lab = np.asarray(labels).astype(np.int64)
    if lab.shape != (len(offsets) - 1, len(grid)):
        raise ValueError(f"labels {lab.shape} do not match {len(offsets) - 1} frames x {len(grid)} prompts")
    counts = np.diff(offsets)
    if (lab < -1).any() or (lab >= counts[:, None]).any():
        raise ValueError("a prompt label points outside its frame's tokens")
    keep = lab >= 0
    rows = (lab + offsets[:-1, None] - offsets[0])[keep]
    ys = np.broadcast_to(grid[:, 0], lab.shape)[keep]
    xs = np.broadcast_to(grid[:, 1], lab.shape)[keep]
    n = int(offsets[-1] - offsets[0])
    lo_x, lo_y, hi_x, hi_y = np.full(n, np.inf), np.full(n, np.inf), np.full(n, -np.inf), np.full(n, -np.inf)
    np.minimum.at(lo_x, rows, xs)
    np.minimum.at(lo_y, rows, ys)
    np.maximum.at(hi_x, rows, xs)
    np.maximum.at(hi_y, rows, ys)
    if not np.isfinite(lo_x).all():
        raise ValueError(f"{int((~np.isfinite(lo_x)).sum())} tokens have no prompt")
    half = cfg.region_input / cfg.grid_prompts / 2
    return np.clip(np.stack([lo_x - half, lo_y - half, hi_x + half, hi_y + half], axis=1), 0.0,
                   float(cfg.region_input))


class TokenStore:
    """Region point (int16 (y, x)) and region box (squash px) of the written tokens a read can still refer to."""

    def __init__(self) -> None:
        self._points: dict[int, np.ndarray] = {}
        self._boxes: dict[int, tuple[float, float, float, float]] = {}

    def add(self, rows: np.ndarray, points: np.ndarray, boxes: np.ndarray) -> None:
        if not len(rows) == len(points) == len(boxes):
            raise ValueError(f"{len(rows)} rows, {len(points)} points and {len(boxes)} boxes")
        for r, p, b in zip(np.asarray(rows).tolist(), points, np.asarray(boxes, dtype=np.float64).tolist()):
            self._points[int(r)] = np.asarray(p, dtype=np.int16)
            self._boxes[int(r)] = (b[0], b[1], b[2], b[3])

    def point(self, row: int) -> np.ndarray:
        return self._points[int(row)]

    def box(self, row: int) -> tuple[float, float, float, float]:
        return self._boxes[int(row)]

    def keep_only(self, rows: set[int]) -> None:
        """Drop every token not in `rows` (tokens no observation refers to any more)."""
        self._points = {r: p for r, p in self._points.items() if r in rows}
        self._boxes = {r: b for r, b in self._boxes.items() if r in rows}

    def __len__(self) -> int:
        return len(self._points)


@dataclass
class ReadState:
    """The memory as the read sees it at a query: slots, run starts, write tokens and written frames (all < query)."""

    memory: SlotMemory
    run_starts: RunStarts
    tokens: TokenStore
    written: list[int]


# ----------------------------------------------------------------------------------------------------------------
# Track and crop sources
# ----------------------------------------------------------------------------------------------------------------

class TrackSource(Protocol):
    def records(self, plans: Sequence[TrackPlan]) -> dict[str, TrackRecord]:
        """Track record of every plan key."""


class CropSource(Protocol):
    def query_features(self, query: Query, crop_frame: Optional[np.ndarray]) -> QueryCropFeatures:
        """Encoded visual crop of the query."""

    def crops(self, query: Query, query_features: QueryCropFeatures,
              tracks: Sequence[tuple[TrackRecord, Sequence[int]]]) -> list[CropFeatures]:
        """Encoded stored crops of each (track, stored frames)."""


class Tracker(Protocol):
    def track_group(self, plans: Sequence[TrackPlan], points: Sequence[np.ndarray],
                    frames: ClipFrames) -> list[TrackRecord]: ...


class LiveTracks:
    """Tracks the plans with a tracker (SAM 3) over the frames of the stream."""

    def __init__(self, tracker: Tracker | Sam3Tracker, frames: ClipFrames, tokens: TokenStore,
                 max_objects: int) -> None:
        self.tracker, self.frames, self.tokens, self.max_objects = tracker, frames, tokens, max_objects

    def records(self, plans: Sequence[TrackPlan]) -> dict[str, TrackRecord]:
        out: dict[str, TrackRecord] = {}
        for group in group_plans(plans, self.max_objects):
            points = [self.tokens.point(p.token_row) for p in group]
            out.update({r.key: r for r in self.tracker.track_group(group, points, self.frames)})
        return out


class StoredTracks:
    """Track records of an earlier run, keyed by plan key; a plan without a stored track fails loud."""

    def __init__(self, records: Mapping[str, TrackRecord]) -> None:
        self._records = dict(records)

    def records(self, plans: Sequence[TrackPlan]) -> dict[str, TrackRecord]:
        missing = sorted({p.key for p in plans if p.key not in self._records})
        if missing:
            raise KeyError(f"no stored track for plans {missing[:5]}")
        return {p.key: self._records[p.key] for p in plans}


class CropEncoderLike(Protocol):
    def encode(self, crops: np.ndarray, query: QueryCropFeatures, cfg: SelectConfig) -> dict[str, np.ndarray]: ...

    def encode_query(self, crop: np.ndarray) -> QueryCropFeatures: ...


def empty_crops(dim: int) -> CropFeatures:
    """Crop features of a track without stored crops."""
    z = np.zeros((0, 4), dtype=np.float32)
    return CropFeatures(frames=np.zeros(0, np.int64), box=z, ctx=z.copy(), image_wh=np.zeros((0, 2), np.float32),
                        score=np.zeros(0, np.float32), is_backward=np.zeros(0, bool),
                        ctx_cls=np.zeros((0, dim), np.float16), grid=np.zeros((0, 1, dim), np.float16),
                        sims=np.zeros((0, 3, 1, 1), np.float16))


class LiveCrops:
    """Cuts the context crops of the stored frames, stores them as small JPEGs and encodes them (DINOv2)."""

    def __init__(self, encoder: CropEncoderLike, read_frame: Callable[[int], np.ndarray], cfg: SelectConfig) -> None:
        self.encoder, self.read_frame, self.cfg = encoder, read_frame, cfg

    def query_features(self, query: Query, crop_frame: Optional[np.ndarray]) -> QueryCropFeatures:
        frame = crop_frame if crop_frame is not None else self.read_frame(query.visual_crop.frame_number)
        return self.encoder.encode_query(crop_query(frame, query.visual_crop, self.cfg))

    def crops(self, query: Query, query_features: QueryCropFeatures,
              tracks: Sequence[tuple[TrackRecord, Sequence[int]]]) -> list[CropFeatures]:
        items = []  # (track index, frame, box, score, is_backward, ctx)
        for t, (record, frames) in enumerate(tracks):
            visited = visited_steps(record)
            for f in frames:
                box, score, backward = visited[int(f)]
                items.append((t, int(f), box, score, backward, context_box(box, record.image_wh, self.cfg)))
        if not items:
            return [empty_crops(len(query_features.cls)) for _ in tracks]
        stored: dict[int, np.ndarray] = {}
        for f in sorted({it[1] for it in items}):
            at = [i for i, it in enumerate(items) if it[1] == f]
            # crops of one frame are cut together (see crop_contexts)
            cut = crop_contexts(self.read_frame(f), [items[i][5] for i in at], self.cfg.crop_size)
            stored.update({i: jpeg_roundtrip(c, self.cfg) for i, c in zip(at, cut)})
        encoded = self.encoder.encode(np.stack([stored[i] for i in range(len(items))]), query_features, self.cfg)
        return [self._features(items, encoded, t, tracks[t][0]) for t in range(len(tracks))]

    @staticmethod
    def _features(items: list, encoded: Mapping[str, np.ndarray], t: int, record: TrackRecord) -> CropFeatures:
        rows = [i for i, it in enumerate(items) if it[0] == t]
        if not rows:
            return empty_crops(int(encoded["ctx_cls"].shape[1]))
        pick = [items[i] for i in rows]
        return CropFeatures(frames=np.asarray([it[1] for it in pick], np.int64),
                            box=np.asarray([it[2] for it in pick], np.float32),
                            ctx=np.asarray([it[5] for it in pick], np.float32),
                            image_wh=np.asarray([record.image_wh] * len(pick), np.float32),
                            score=np.asarray([it[3] for it in pick], np.float32),
                            is_backward=np.asarray([it[4] for it in pick], bool),
                            ctx_cls=encoded["ctx_cls"][rows], grid=encoded["grid"][rows], sims=encoded["sims"][rows])


class StoredCrops:
    """Encoded crops of one clip read from a crop cache file (`<clip_uid>.npz`).

    Rows are keyed by (query id, track key, frame). `strict`: a track must have stored rows for exactly the
    requested frames (the verifier's crops); otherwise the requested frames that are stored are returned (the
    refinement crops, stored only on answer frames).
    """

    ROW_KEYS = ("qid", "job", "frame", "box", "ctx", "image_wh", "score", "is_bwd", "ctx_cls", "grid", "sims")

    def __init__(self, arrays: Mapping[str, np.ndarray], strict: bool) -> None:
        missing = [k for k in (*self.ROW_KEYS, "q_ids", "q_cls", "q_mean") if k not in arrays]
        if missing:
            raise ValueError(f"crop cache lacks {missing}")
        self._a, self.strict = dict(arrays), strict
        self._rows: dict[tuple[str, str], dict[int, int]] = {}
        for i, (q, j, f) in enumerate(zip(self._a["qid"].tolist(), self._a["job"].tolist(),
                                          self._a["frame"].tolist())):
            frames = self._rows.setdefault((str(q), str(j)), {})
            if int(f) in frames:
                raise ValueError(f"crop cache holds ({q}, {j}, {f}) twice")
            frames[int(f)] = i

    @classmethod
    def load(cls, path: str | Path, strict: bool) -> "StoredCrops":
        with np.load(Path(path), allow_pickle=False) as npz:
            return cls({k: npz[k] for k in npz.files}, strict)

    def query_features(self, query: Query, crop_frame: Optional[np.ndarray]) -> QueryCropFeatures:
        ids = self._a["q_ids"]
        i = int(np.searchsorted(ids, query.qid))
        if i >= len(ids) or str(ids[i]) != query.qid:
            raise KeyError(f"crop cache has no visual crop of {query.qid}")
        return QueryCropFeatures(cls=self._a["q_cls"][i].astype(np.float32),
                                 mean=self._a["q_mean"][i].astype(np.float32))

    def crops(self, query: Query, query_features: QueryCropFeatures,
              tracks: Sequence[tuple[TrackRecord, Sequence[int]]]) -> list[CropFeatures]:
        return [self._track(query.qid, record, frames, len(query_features.cls)) for record, frames in tracks]

    def _track(self, qid: str, record: TrackRecord, frames: Sequence[int], dim: int) -> CropFeatures:
        have = self._rows.get((qid, record.key), {})
        wanted = [int(f) for f in frames]
        if self.strict and set(have) != set(wanted):
            raise ValueError(f"{qid} {record.key}: stored crop frames {sorted(have)} != stored frames {wanted}")
        rows = [have[f] for f in wanted if f in have]
        if not rows:
            return empty_crops(dim)
        a = self._a
        return CropFeatures(frames=a["frame"][rows].astype(np.int64), box=a["box"][rows], ctx=a["ctx"][rows],
                            image_wh=a["image_wh"][rows], score=a["score"][rows], is_backward=a["is_bwd"][rows],
                            ctx_cls=a["ctx_cls"][rows], grid=a["grid"][rows], sims=a["sims"][rows])


# ----------------------------------------------------------------------------------------------------------------
# The read of one query
# ----------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Answer:
    """A query's response with the read that produced it."""

    response: Response
    order: tuple[int, ...]
    """Read indices of the M re-ranked candidates passed to verification, best first."""
    chosen: int
    """Read index of the answering candidate."""
    plans: tuple[TrackPlan, ...]


def forward_lost(record: TrackRecord, query_frame: int, limit: int, cfg: TrackConfig) -> bool:
    """True if the forward track, cut at query - 1, ended at its `limit`-th consecutive lost frame."""
    run = 0
    for step in record.forward:
        if int(step.frame) > int(query_frame) - 1:
            return False
        run = run + 1 if is_lost(step, cfg) else 0
        if run >= limit:
            return True
    return False


def run_stats(candidate: Candidate, plan: Optional[TrackPlan], tokens: TokenStore) -> Optional[RunStats]:
    """What the slot's run holds about the tracked observation (None without a plan)."""
    if plan is None:
        return None
    obs = candidate.observation
    first = next((w for w in obs.writes if int(w.frame) == plan.start), None)
    return RunStats(n_writes=obs.n_writes, writes_in_window=sum(plan.lo <= w.frame <= plan.hi for w in obs.writes),
                    start_cos=plan.start_cos, start_found=first is not None,
                    start_pre_cos=None if first is None else first.pre_cos, truncated=plan.lo > obs.start_frame,
                    closed=plan.closed, write_boxes=tuple((int(w.frame), *tokens.box(w.token_row))
                                                         for w in obs.writes))


def _context(cand: Candidate, record: Optional[TrackRecord], run: Optional[RunStats], query: Query,
             read: Read, state: ReadState, cfg: RetainConfig) -> dict[str, Any]:
    starts = state.run_starts.starts(cand.slot)
    if starts.get(_key(cfg.memory.observation_gap_sec), cand.observation.start_frame) != cand.observation.start_frame:
        raise RuntimeError(f"slot {cand.slot}: run start {starts} disagrees with its observation start "
                           f"{cand.observation.start_frame}")
    ctx = {"rerank_features": dict(zip(FEATURE_NAMES, read.features[cand.index].tolist())),
           "candidates": list(read.candidates), "read_count": read.read_count,
           "max_candidates": cfg.read.num_candidates,
           "window": observation_window(cand, query.query_frame, cfg.read.end_pad_frames), "run_starts": starts,
           "fps": cfg.frames.source_fps, "squash_size": cfg.regions.region_input, "run": run}
    if record is not None:
        ctx["answer_boxes"] = answer_boxes(record, query.query_frame, cfg.track)
        ctx["forward_lost"] = forward_lost(record, query.query_frame, cfg.track.lost_limit_forward, cfg.track)
    return ctx


def _key(gap_sec: float) -> str:
    """Gap key of a gap in seconds, as the feature names write it ("1", "2.5")."""
    return f"{gap_sec:g}"


@dataclass(frozen=True)
class Read:
    """Retrieval and re-ranking of one query: the N candidates, their re-ranker features, the size of the full
    suppressed read, the M re-ranked candidates (read indices, best first) and their track plans."""

    candidates: tuple[Candidate, ...]
    features: np.ndarray
    read_count: int
    top: tuple[int, ...]
    plans: tuple[Optional[TrackPlan], ...]


def read_memory(state: ReadState, query: Query, cue: QueryCue, heads: Heads, cfg: RetainConfig) -> Optional[Read]:
    """Retrieve, re-rank and plan the tracks of one query (None when the memory holds no candidate)."""
    if state.written and state.written[-1] >= query.query_frame:
        raise RuntimeError(f"{query.qid}: memory already holds frame {state.written[-1]} >= query frame "
                           f"{query.query_frame}; a query is answered before later frames are written")
    bank = state.memory.bank
    candidates = retrieve(state.memory, cue.cue, cfg)
    if not candidates:
        return None
    features, mask = candidate_features(candidates, bank, query, len(state.written), state.memory.slots_used(),
                                        cfg.read, cfg.frames.source_fps)
    top = top_choices(rerank_order(heads.reranker.scores(features, mask), mask), cfg.read.num_choices)
    plans = tuple(plan_track(query.qid, candidates[i], int(query.query_frame), state.written, cfg) for i in top)
    return Read(candidates=tuple(candidates), features=features,
                read_count=len(read_slots(bank, cue.cue, cfg.read.nms_sec)), top=tuple(top), plans=plans)


def answer_query(state: ReadState, query: Query, cue: QueryCue, heads: Heads, tracks: TrackSource,
                 verify_crops: CropSource, refine_crops: CropSource, cfg: RetainConfig,
                 crop_frame: Optional[np.ndarray] = None) -> Optional[Answer]:
    """The response to `query` from the memory as of its query frame (None if the memory holds no candidate).

    The M re-ranked candidates are tracked, verified on their stored crops and scored by the chooser; the chosen
    track is refined from its stored crops and the confidence is computed on the unrefined answer.
    """
    read = read_memory(state, query, cue, heads, cfg)
    if read is None:
        return None
    q = int(query.query_frame)
    top, plans = [read.candidates[i] for i in read.top], read.plans
    records = tracks.records([p for p in plans if p is not None])
    recs = [None if p is None else records[p.key] for p in plans]
    rows = [answer_features(c, r, q, _context(c, r, run_stats(c, p, state.tokens), query, read, state, cfg))
            for c, r, p in zip(top, recs, plans)]
    qfeat = verify_crops.query_features(query, crop_frame)
    tracked = [(r, stored_frames(r, q, cfg.select.crop_cap)) for r in recs if r is not None]
    crop_iter = iter(verify_crops.crops(query, qfeat, tracked))
    crops = [next(crop_iter) if r is not None else empty_crops(len(qfeat.cls)) for r in recs]
    chooser = heads.chooser
    logits = chooser.verifier.logits([crop_inputs(c, qfeat) for c in crops])
    rows = choice_rows(rows, verifier_columns(logits, np.asarray([len(c.frames) for c in crops])))
    rank = choose(chooser.scores(design_matrix(rows, chooser.feature_names)), chooser.margin)
    score = _confidence(heads.confidence, rows[rank], query.qid)
    # one crop source keeps one set of crops per track, used by both the verifier and the refinement
    stored = (qfeat, crops[rank]) if refine_crops is verify_crops else None
    response = _response(query, top[rank], recs[rank], score, heads, refine_crops, cfg, crop_frame, stored)
    return Answer(response=response, order=read.top, chosen=int(top[rank].index),
                  plans=tuple(p for p in plans if p is not None))


def _confidence(model: RankAverage, row: Mapping[str, float], qid: str) -> float:
    missing = [n for n in model.feature_names if n not in row]
    if missing:
        raise ValueError(f"{qid}: the confidence needs features {missing[:5]} that the answer does not have")
    return float(model.score(np.asarray([[row[n] for n in model.feature_names]], dtype=np.float64))[0])


def _annotation_wh(query: Query) -> tuple[int, int]:
    if query.image_wh[0] > 0 and query.image_wh[1] > 0:
        return query.image_wh
    return query.visual_crop.original_width, query.visual_crop.original_height


def _response(query: Query, cand: Candidate, record: Optional[TrackRecord], score: float, heads: Heads,
              refine_crops: CropSource, cfg: RetainConfig, crop_frame: Optional[np.ndarray],
              stored: Optional[tuple[QueryCropFeatures, CropFeatures]]) -> Response:
    """The chosen candidate's answer track, refined from its stored crops (`stored`, or read from `refine_crops`),
    in annotation pixels."""
    q = int(query.query_frame)
    boxes: dict[int, Optional[Box]] = {} if record is None else answer_boxes(record, q, cfg.track)
    if not boxes:
        window = observation_window(cand, q, cfg.read.end_pad_frames)
        return assemble_response(query.qid, {}, (1.0, 1.0), score, window=window)
    if stored is None:
        qfeat = refine_crops.query_features(query, crop_frame)
        crops = refine_crops.crops(query, qfeat, [(record, stored_frames(record, q, cfg.select.crop_cap))])[0]
    else:
        qfeat, crops = stored
    refined = refine_track(heads.refine_head, crops, qfeat, sorted(boxes), boxes, cfg.refine, start=record.start,
                           moment=record.moment, query_frame=q, fps=cfg.frames.source_fps)
    final = {f: refined[f] if refined.get(f) is not None else b for f, b in boxes.items()}
    return assemble_response(query.qid, final, annotation_scale(record.image_wh, _annotation_wh(query)), score)


__all__ = ["RUN_FEATURE_PREFIX", "run_gaps", "Heads", "load_heads", "RunStarts", "token_boxes", "TokenStore",
           "ReadState", "TrackSource", "CropSource", "LiveTracks", "StoredTracks", "LiveCrops", "StoredCrops",
           "empty_crops", "Answer", "Read", "forward_lost", "run_stats", "read_memory", "answer_query"]
