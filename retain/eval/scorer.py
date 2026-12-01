"""Scoring answers against the official universe (spec data_eval 2f).

The headline is scored in-process on float boxes with the vendored official metrics. Every universe query is
scored: an unanswered one is an empty response track (temporal extent (0, -1)) ranked below every real answer, so
its ground truth counts in every denominator (AP positives, success, recovery) while the precision envelope above it
is unchanged.

Ties: the official metrics order predictions with NumPy's `argsort()[::-1]`, whose order among equal scores depends
on the CPU sort dispatch. Ties among the floor-scored empty tracks cannot change any metric (all are false
positives); ties among real scores can, and the order passed to `score` is then part of the result.
"""

from __future__ import annotations

import math
from typing import Mapping, Optional, Sequence

from retain.config import EvalConfig
from retain.eval import vq2d_metrics as vq
from retain.types import GroundTruth, Metrics, Response

# Visual crop of every query: its area only selects the area bucket, and this nominal box puts every query in "all".
_NOMINAL_CROP = (0, 0.0, 0.0, 10.0, 10.0)
_BUCKET = "all"

# Metric -> (name, suffix) of the official result key, `PRINT_FORMAT.format(name, suffix)`.
_KEYS = {
    "tap": ("Temporal AP", "@ IoU=0.25:0.95"),
    "tap25": ("Temporal AP", "@ IoU=0.25"),
    "stap": ("SpatioTemporal AP", "@ IoU=0.25:0.95"),
    "stap25": ("SpatioTemporal AP", "@ IoU=0.25"),
    "success": ("Success (max scr)", "@ IoU=0.05"),
    "recovery": ("Tracking % recovery (max scr)", "@ IoU=0.50"),
}


def pad_predictions(answers: Sequence[Response], universe: Sequence[GroundTruth]) -> list[Optional[Response]]:
    """Answers in their own order, then every other universe query (in universe order) as None.

    Fails on duplicate or unknown ids. The returned order is the order handed to the metrics.
    """
    known = {g.qid for g in universe}
    ids = [a.qid for a in answers]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate answered query ids")
    unknown = [q for q in ids if q not in known]
    if unknown:
        raise ValueError(f"{len(unknown)} answered ids are not universe queries, e.g. {unknown[:3]}")
    missing = len(universe) - len(ids)
    return list(answers) + [None] * missing


def _align(predictions: Sequence[Optional[Response]],
           universe: Sequence[GroundTruth]) -> list[tuple[Optional[Response], GroundTruth]]:
    """Pair each prediction with its ground truth.

    A Response is paired by id; the k-th None is the k-th unanswered universe query in universe order (the order
    `pad_predictions` produces).
    """
    if len(predictions) != len(universe):
        raise ValueError(f"{len(predictions)} predictions for {len(universe)} universe queries")
    by_id = {g.qid: g for g in universe}
    if len(by_id) != len(universe):
        raise ValueError("duplicate ids in the universe")
    answered = [p.qid for p in predictions if p is not None]
    if len(set(answered)) != len(answered):
        raise ValueError("duplicate answered query ids")
    unknown = [q for q in answered if q not in by_id]
    if unknown:
        raise ValueError(f"{len(unknown)} answered ids are not universe queries, e.g. {unknown[:3]}")
    have = set(answered)
    missing = iter([g for g in universe if g.qid not in have])
    return [(p, by_id[p.qid]) if p is not None else (None, next(missing)) for p in predictions]


def _track(boxes: Sequence[Sequence[float]], score: Optional[float]) -> vq.ResponseTrack:
    # Python int frames and float corners: a 0/0 IoU then raises ZeroDivisionError, which the guard catches.
    return vq.ResponseTrack([vq.BBox(int(f), float(x0), float(y0), float(x1), float(y1))
                             for f, x0, y0, x1, y1 in boxes], score)


def _floor_score(predictions: Sequence[Optional[Response]], cfg: EvalConfig) -> float:
    """Score of the empty track of an unanswered query: `min(real scores) - floor_offset`."""
    real = [float(p.score) for p in predictions if p is not None]
    bad = [p.qid for p in predictions if p is not None and not math.isfinite(float(p.score))]
    if bad:
        raise ValueError(f"{len(bad)} answers have a non-finite score, e.g. {bad[:3]}")
    return (min(real) if real else 0.0) - cfg.floor_offset


def score(predictions: Sequence[Optional[Response]], universe: Sequence[GroundTruth], cfg: EvalConfig) -> Metrics:
    """Official metrics over the universe.

    A None prediction becomes an empty track scored `min(real scores) - floor_offset` (or `-floor_offset` when
    nothing is answered). Boxes are scored as floats in-process; a 0/0 spatial IoU counts as 0 when
    `cfg.zero_union_guard`. `predictions` has one entry per universe query, in the order handed to the metrics
    (see `pad_predictions`).
    """
    pairs = _align(predictions, universe)
    floor = _floor_score(predictions, cfg)
    pred_tracks = [[_track([], floor) if p is None else _track(p.track, float(p.score))] for p, _ in pairs]
    gt_tracks = [_track(g.boxes, None) for _, g in pairs]
    crops = [vq.BBox(*_NOMINAL_CROP) for _ in pairs]
    result = vq.compute_visual_query_metrics(pred_tracks, gt_tracks, crops, zero_union_guard=cfg.zero_union_guard)
    if _BUCKET not in result:
        raise RuntimeError(f"the official metrics returned no {_BUCKET!r} bucket")
    cell = result[_BUCKET]
    values = {name: float(cell[vq.PRINT_FORMAT.format(*key)]) for name, key in _KEYS.items()}
    return Metrics(queries=len(pairs), **values)


def metrics_dict(metrics: Metrics) -> Mapping[str, float]:
    """Plain mapping with keys tAP, tAP25, stAP, stAP25, success, recovery, queries."""
    return {"tAP": metrics.tap, "tAP25": metrics.tap25, "stAP": metrics.stap, "stAP25": metrics.stap25,
            "success": metrics.success, "recovery": metrics.recovery, "queries": metrics.queries}
