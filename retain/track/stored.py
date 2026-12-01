"""Loading of stored track records and candidate orders from a previous run (spec tracking 3).

A run directory holds `track/clips/<clip_uid>_plans.jsonl` (one row per tracked candidate of a query),
`track/clips/<clip_uid>_jobs.jsonl` (one row per unique track) and `track/results/<clip_uid>.json` (with the tracked
candidate order of each query). Only rows of tracks that completed are loaded.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator, Optional

from retain.types import Box, TrackPlan, TrackRecord, TrackStep

OK = "ok"


def _clip_file(run_dir: str | Path, *parts: str) -> Path:
    path = Path(run_dir, "track", *parts)
    if not path.is_file():
        raise FileNotFoundError(f"stored track file missing: {path}")
    return path


def _rows(path: Path) -> Iterator[dict]:
    with path.open() as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}:{n}: not a JSON line ({e})") from e


def _box(value: Optional[list]) -> Optional[Box]:
    if value is None:
        return None
    if len(value) != 4:
        raise ValueError(f"a box has 4 corners, got {value}")
    return float(value[0]), float(value[1]), float(value[2]), float(value[3])


def _steps(items: list) -> tuple[TrackStep, ...]:
    return tuple(TrackStep(frame=int(f), box=_box(b), score=float(s)) for f, b, s in items)


def _record(row: dict[str, Any]) -> TrackRecord:
    w, h = row["image_wh"]
    return TrackRecord(key=str(row["job"]), buffer_floor=int(row["lo"]), moment=int(row["moment"]),
                       horizon=int(row["horizon"]), start=int(row["start"]), token_row=int(row["row"]),
                       image_wh=(int(w), int(h)), forward=_steps(row["fwd"]), backward=_steps(row["bwd"]))


def load_track_records(run_dir: str | Path, clip_uid: str) -> dict[str, TrackRecord]:
    """Track records of one clip keyed by plan key (`<clip_uid>_jobs.jsonl`); tracks that did not complete are
    left out."""
    path = _clip_file(run_dir, "clips", f"{clip_uid}_jobs.jsonl")
    out: dict[str, TrackRecord] = {}
    for row in _rows(path):
        if row.get("status") != OK:
            continue
        record = _record(row)
        if record.key in out:
            raise ValueError(f"{path}: track {record.key} appears twice")
        expected = f"L{record.buffer_floor}:{record.moment}:{record.start}:{record.token_row}"
        if record.key != expected:
            raise ValueError(f"{path}: track key {record.key} != its bounds {expected}")
        out[record.key] = record
    return out


def _plan(row: dict[str, Any]) -> TrackPlan:
    bounds = row["loss"]
    plan = TrackPlan(qid=str(row["id"]), candidate=int(row["idx"]), slot=int(row["slot"]),
                     moment=int(row["moment"]), closed=bool(row["closed"]), lo=int(row["lo"]), hi=int(row["hi"]),
                     buffer_floor=int(bounds["lo"]), horizon=int(bounds["horizon"]), start=int(row["start"]),
                     token_row=int(row["row"]), start_cos=float(row["start_cos"]))
    if plan.key != row["job"] or int(bounds["moment"]) != plan.moment:
        raise ValueError(f"plan of {plan.qid} candidate {plan.candidate}: key {row['job']} != {plan.key}")
    return plan


def load_plans(run_dir: str | Path, clip_uid: str, min_writes: int = 1) -> list[TrackPlan]:
    """Track plans of one clip (`<clip_uid>_plans.jsonl`), in file order; plans without a track (fewer than
    `min_writes` writes, or no write inside the window) are left out."""
    path = _clip_file(run_dir, "clips", f"{clip_uid}_plans.jsonl")
    return [_plan(row) for row in _rows(path)
            if row.get("status") == OK and row.get("job") is not None and int(row["n_writes"]) >= min_writes]


def load_candidate_orders(run_dir: str | Path, clip_uid: str) -> dict[str, list[int]]:
    """Query id -> re-ranked candidate indices that were tracked (top M)."""
    path = _clip_file(run_dir, "results", f"{clip_uid}.json")
    try:
        result = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise ValueError(f"{path}: not JSON ({e})") from e
    orders = result.get("track_order")
    if not isinstance(orders, dict):
        raise ValueError(f"{path}: no track_order")
    return {str(q): [int(i) for i in idx] for q, idx in orders.items()}
