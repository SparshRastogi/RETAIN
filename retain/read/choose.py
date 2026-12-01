"""Chooser among the M verified candidates, and the answer features it shares with confidence
(spec read_select_refine_conf 2.1, 2.3).

The answer features of a candidate use only what the bounded memory holds at query time: the candidate's re-ranker
features and read statistics, its observation window, the run lengths of its slot, its tracked answer (track mode,
extent, tracker scores, box sizes, motion and frame-to-frame stability) and the agreement of that track with the boxes
stored at the slot's writes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from retain.config import SelectConfig
from retain.read.verify import VERIFIER_COLUMNS, Verifier
from retain.types import Box, Candidate, TrackRecord, Window

READ_FEATURES = ("cos_top1", "cos_margin12", "log_n_cands", "n_real_frac", "pick_read_rank")
WINDOW_FEATURES = ("win_log_sec", "win_at_query", "cand_frac")
TRACK_FEATURES = ("trk_tracked", "trk_empty", "trk_no_track", "trk_log_len", "trk_boxed_frac", "trk_log_fwd",
                  "trk_log_bwd", "trk_fwd_lost", "trk_at_horizon", "trk_log_gap_to_query", "trk_score_mean",
                  "trk_score_min", "trk_score_max", "trk_score_start", "trk_area_mean", "trk_area_std", "trk_area_min",
                  "trk_area_max", "trk_area_start", "trk_motion")
RUN_FEATURES = ("run_log_writes", "run_log_writes_in_window", "run_start_cos", "run_start_pre_cos",
                "run_start_is_add", "run_truncated", "run_closed")
STABILITY_FEATURES = ("stab_has", "stab_iou_mean", "stab_iou_min", "stab_iou_low_frac", "stab_jit_mean",
                      "stab_jit_max", "stab_dlogarea_mean", "stab_dlogarea_max")
AGREEMENT_FEATURES = ("wbox_any", "wbox_log_n", "wbox_iou_mean", "wbox_iou_min", "wbox_overlap50_frac")
RANK_COLUMN = "cand_rank"
REL_PREFIX = "rel_"
CONTEXT_KEYS = ("rerank_features", "candidates", "read_count", "max_candidates", "window", "run_starts", "fps",
                "squash_size")
"""Keys every answer-feature context must hold (see `answer_features`)."""

AREA_FLOOR = 1e-6
"""Log-area floor of a degenerate box (share of the image for trk_area_*, px^2 for stab_*)."""
OVERLAP = 0.5
"""IoU of a stable step / an agreeing write box."""
TRACKED, EMPTY, NO_TRACK = "tracked", "empty", "no_track"


@dataclass(frozen=True)
class RunStats:
    """What the slot's run record holds about the tracked observation.

    start_pre_cos is the cosine before the prompt write (None for a slot-creating ADD); write_boxes are the region
    boxes stored at the run's writes, ((frame, x0, y0, x1, y1), ...) in the region squash (squash_size px).
    """

    n_writes: int
    writes_in_window: int
    start_cos: Optional[float]
    start_found: bool
    start_pre_cos: Optional[float]
    truncated: bool
    closed: bool
    write_boxes: tuple[tuple[int, float, float, float, float], ...] = ()


# ----------------------------------------------------------------------------------------------------------------
# Answer features
# ----------------------------------------------------------------------------------------------------------------

def box_iou(a: Box, b: Box) -> float:
    """IoU of continuous boxes (official VQ2D spatial IoU convention; 0 for an empty union)."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _read_part(candidate: Candidate, query_frame: int, context: Mapping[str, Any]) -> dict[str, float]:
    cands, fps, win = context["candidates"], float(context["fps"]), context["window"]
    cos = [float(c.score) for c in cands]
    out = {f"c_{k}": float(v) for k, v in context["rerank_features"].items()}
    out.update(zip(READ_FEATURES, (cos[0], cos[0] - cos[1] if len(cos) > 1 else 0.0,
                                   math.log1p(context["read_count"]), len(cos) / context["max_candidates"],
                                   float(candidate.index))))
    out.update(zip(WINDOW_FEATURES, (math.log1p((win.hi - win.lo + 1) / fps), float(win.hi >= query_frame - 1),
                                     candidate.frame / query_frame)))
    starts = context["run_starts"]
    for g in sorted(starts, key=float):
        out[f"run_log_sec@{g}"] = math.log1p(max(0, candidate.frame - int(starts[g])) / fps)
    return out


def _answer_extent(record: Optional[TrackRecord], raw: Mapping[int, Optional[Box]], win: Window) -> tuple:
    """(mode, (lo, hi), boxed frames) of the answer: a tracked answer spans its first..last kept frame."""
    if record is None:
        return NO_TRACK, (win.lo, win.hi), 0
    if not raw:
        return EMPTY, (win.lo, win.hi), 0
    return TRACKED, (min(raw), max(raw)), sum(b is not None for b in raw.values())


def _scores(record: TrackRecord) -> dict[int, float]:
    """{frame: tracker score}; the forward step wins at the start frame."""
    return {**{int(s.frame): float(s.score) for s in record.backward},
            **{int(s.frame): float(s.score) for s in record.forward}}


def _visit_order(record: TrackRecord, raw: Mapping[int, Optional[Box]]) -> list[int]:
    """Answer frames in tracking order (backward pass, then forward pass): the summation order of the reference."""
    seen = [int(s.frame) for s in record.backward] + [int(s.frame) for s in record.forward]
    order = [f for f in dict.fromkeys(seen) if f in raw]
    if len(order) != len(raw):
        raise ValueError("answer frames that the track did not visit")
    return order


def _box_stats(raw: Mapping[int, Optional[Box]], wh: tuple[int, int], start: int) -> list[float]:
    w, h = float(wh[0]), float(wh[1])
    real = [(f, b) for f, b in sorted(raw.items()) if b is not None]
    if not real:
        return [0.0] * 6
    area = {f: math.log(max((b[2] - b[0]) * (b[3] - b[1]) / (w * h), AREA_FLOOR)) for f, b in real}
    vals = np.asarray(list(area.values()))
    ctr = [((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0) for _, b in real]
    steps = [math.hypot(x1 - x0, y1 - y0) for (x0, y0), (x1, y1) in zip(ctr, ctr[1:])]
    motion = sum(steps) / len(steps) / math.hypot(w, h) if steps else 0.0
    return [float(vals.mean()), float(vals.std()), float(vals.min()), float(vals.max()),
            area.get(start, float(vals.mean())), motion]


def _track_part(record: Optional[TrackRecord], raw: Mapping[int, Optional[Box]], lost: bool, mode: str,
                extent: tuple, boxed: int, query_frame: int, fps: float) -> list[float]:
    lo, hi = extent
    span = hi - lo + 1
    horizon = query_frame - 1
    head = [float(mode == TRACKED), float(mode == EMPTY), float(mode == NO_TRACK),
            math.log1p(span / fps), boxed / span if span else 0.0]
    at_horizon = [float(hi >= horizon), math.log1p(max(0, horizon - hi) / fps)]
    if record is None:
        return head + [0.0, 0.0, 0.0] + at_horizon + [0.0] * 4 + [0.0] * 6
    start = int(record.start)
    fwd = sum(1 for f in raw if f >= start)
    sc = _scores(record)
    kept = [sc[f] for f in _visit_order(record, raw) if raw[f] is not None and f in sc]
    score = [sum(kept) / len(kept), min(kept), max(kept), sc.get(start, 0.0)] if kept else [0.0] * 4
    return (head + [math.log1p(fwd), math.log1p(len(raw) - fwd), float(bool(lost))] + at_horizon + score
            + _box_stats(raw, record.image_wh, start))


def _run_part(run: Optional[RunStats]) -> list[float]:
    if run is None:
        return [0.0] * len(RUN_FEATURES)
    pre = run.start_pre_cos if run.start_found else None
    is_add = run.start_found and run.start_pre_cos is None
    return [math.log1p(run.n_writes), math.log1p(run.writes_in_window), float(run.start_cos or 0.0),
            0.0 if pre is None else float(pre), float(is_add), float(run.truncated), float(run.closed)]


def _area(b: Box) -> float:
    return max((b[2] - b[0]) * (b[3] - b[1]), AREA_FLOOR)


def _stability(raw: Mapping[int, Optional[Box]]) -> list[float]:
    real = [b for _, b in sorted(raw.items()) if b is not None]
    pairs = list(zip(real, real[1:]))
    if not pairs:
        return [0.0] * len(STABILITY_FEATURES)
    iou = [box_iou(a, b) for a, b in pairs]
    jit = [math.hypot((b[0] + b[2]) / 2.0 - (a[0] + a[2]) / 2.0, (b[1] + b[3]) / 2.0 - (a[1] + a[3]) / 2.0)
           / math.sqrt((_area(a) + _area(b)) / 2.0) for a, b in pairs]
    dla = [abs(math.log(_area(b) / _area(a))) for a, b in pairs]
    return [1.0, sum(iou) / len(iou), min(iou), sum(v < OVERLAP for v in iou) / len(iou), sum(jit) / len(jit),
            max(jit), sum(dla) / len(dla), max(dla)]


def _agreement(run: RunStats, raw: Mapping[int, Optional[Box]], extent: tuple, start: int, wh: tuple[int, int],
               squash: int) -> list[float]:
    lo, hi = extent
    sx, sy = float(wh[0]) / squash, float(wh[1]) / squash
    iou = []
    for w in run.write_boxes:
        f = int(w[0])
        if lo <= f <= hi and f != start:
            box = raw.get(f)
            stored = (float(w[1]) * sx, float(w[2]) * sy, float(w[3]) * sx, float(w[4]) * sy)
            iou.append(0.0 if box is None else box_iou(box, stored))
    if not iou:
        return [0.0] * len(AGREEMENT_FEATURES)
    return [1.0, math.log1p(len(iou)), sum(iou) / len(iou), min(iou), sum(v >= OVERLAP for v in iou) / len(iou)]


def answer_features(candidate: Candidate, record: TrackRecord | None, query_frame: int,
                    context: Mapping[str, Any]) -> dict[str, float]:
    """Named features of one candidate answer (candidate, window, track and stability features).

    `record` is the candidate's track (None: not tracked). `context` holds (`CONTEXT_KEYS`):
    rerank_features {name: value} of the candidate (output as c_<name>), candidates (the query's read, in read
    order), read_count (candidates of the full read), max_candidates (N), window (the candidate's observation
    window), run_starts {gap key: run start frame}, fps, squash_size (side of the region squash), and for a tracked
    candidate answer_boxes {frame: box | None} (its answer track, tracker px) and forward_lost; run (RunStats or
    None when the candidate has no run record).
    """
    missing = [k for k in CONTEXT_KEYS if k not in context]
    if record is not None:
        missing += [k for k in ("answer_boxes", "forward_lost") if k not in context]
    if missing:
        raise ValueError(f"answer-feature context lacks {missing}")
    qf, fps = int(query_frame), float(context["fps"])
    raw = dict(context["answer_boxes"]) if record is not None else {}
    mode, extent, boxed = _answer_extent(record, raw, context["window"])
    out = _read_part(candidate, qf, context)
    track = _track_part(record, raw, bool(context.get("forward_lost", False)), mode, extent, boxed, qf, fps)
    out.update(zip(TRACK_FEATURES, track))
    run = context.get("run")
    out.update(zip(RUN_FEATURES, _run_part(run)))
    if run is None or record is None:
        plus = [0.0] * (len(STABILITY_FEATURES) + len(AGREEMENT_FEATURES))
    else:
        plus = _stability(raw) + _agreement(run, raw, extent, int(record.start), record.image_wh,
                                            int(context["squash_size"]))
    out.update(zip(STABILITY_FEATURES + AGREEMENT_FEATURES, plus))
    if not all(math.isfinite(v) for v in out.values()):
        raise FloatingPointError(f"non-finite answer features of candidate {candidate.index}")
    return out


# ----------------------------------------------------------------------------------------------------------------
# Design matrix and chooser
# ----------------------------------------------------------------------------------------------------------------

def choice_rows(rows: Sequence[Mapping[str, float]], verifier: np.ndarray) -> list[dict[str, float]]:
    """Answer-feature rows of a query's candidates (rank order) with cand_rank and the verifier columns added."""
    verifier = np.asarray(verifier, dtype=np.float64)
    if verifier.shape != (len(rows), len(VERIFIER_COLUMNS)):
        raise ValueError(f"verifier columns {verifier.shape} do not match {len(rows)} candidates")
    return [{**row, RANK_COLUMN: float(r), **dict(zip(VERIFIER_COLUMNS, verifier[r].tolist()))}
            for r, row in enumerate(rows)]


def design_matrix(rows: Sequence[Mapping[str, float]], names: Sequence[str]) -> np.ndarray:
    """float64 [M, 2 F]: the named columns plus `rel_<name>` = value - max over the query's candidates."""
    if not rows:
        raise ValueError("no candidates")
    missing = sorted({n for row in rows for n in names if n not in row})
    if missing:
        raise ValueError(f"candidate rows lack features {missing[:5]}")
    x = np.asarray([[float(row[n]) for n in names] for row in rows], dtype=np.float64)
    return np.hstack([x, x - x.max(axis=0)])


class Chooser:
    """Verifier + gradient-boosted chooser bundle."""

    def __init__(self, model: Any, mean: np.ndarray, std: np.ndarray, names: Sequence[str], margin: float,
                 verifier: Verifier) -> None:
        self._model = model
        self._mean = np.asarray(mean, dtype=np.float64)
        self._std = np.asarray(std, dtype=np.float64)
        self._names = tuple(names)
        self.margin = float(margin)
        self._verifier = verifier

    @classmethod
    def load(cls, path: str | Path, cfg: SelectConfig | None = None) -> "Chooser":
        """Load the chooser bundle (model, mean, std, feature_names, margin, verifier)."""
        import joblib

        bundle = joblib.load(path)
        missing = [k for k in ("model", "mean", "std", "feature_names", "margin_abs", "verifier") if k not in bundle]
        if missing:
            raise ValueError(f"{path}: chooser bundle lacks {missing}")
        names = list(bundle["feature_names"])
        half = len(names) // 2
        base = names[:half]
        if names[half:] != [REL_PREFIX + n for n in base]:
            raise ValueError(f"{path}: chooser columns are not <names> + rel_<names>")
        if len(bundle["mean"]) != len(names) or len(bundle["std"]) != len(names):
            raise ValueError(f"{path}: standardiser width differs from the feature names")
        return cls(bundle["model"], bundle["mean"], bundle["std"], base, bundle["margin_abs"],
                   Verifier.from_bundle(bundle["verifier"], cfg))

    @property
    def verifier(self) -> Verifier:
        return self._verifier

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Base column names; the design matrix adds their rel_ copies."""
        return self._names

    def scores(self, design: np.ndarray) -> np.ndarray:
        """Decision values of the M candidates after standardisation (std = inf columns -> 0)."""
        design = np.asarray(design, dtype=np.float64)
        if design.ndim != 2 or design.shape[1] != len(self._mean):
            raise ValueError(f"design {design.shape} does not have {len(self._mean)} columns")
        return np.asarray(self._model.decision_function((design - self._mean) / self._std), dtype=np.float64)


def choose(scores: np.ndarray, margin: float) -> int:
    """Rank of the chosen candidate: the best by (score, -rank) if it beats rank 0 by more than `margin`, else 0."""
    s = [float(v) for v in np.asarray(scores).tolist()]
    if not s:
        raise ValueError("no candidate scores")
    best = max(range(len(s)), key=lambda r: (s[r], -r))
    return best if s[best] - s[0] > margin else 0
