"""Prediction files and result reports (spec data_eval 3, outputs)."""

from __future__ import annotations

import gzip
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from retain.types import Metrics, Response


def _replace_atomic(path: Path, write) -> None:
    """Write through a unique temporary file in the target directory, then rename it into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(fd)
    try:
        write(Path(tmp))
        os.chmod(tmp, 0o644)  # mkstemp creates 0600
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _row(qid: str, prediction: Optional[Response], in_scope: bool) -> dict[str, Any]:
    if prediction is None:
        row = {"id": qid, "track": None, "score": None}
    else:
        if prediction.qid != qid:
            raise ValueError(f"prediction {prediction.qid} sits in the row of {qid}")
        track = [[int(b[0]), *(float(v) for v in b[1:])] for b in prediction.track]
        row = {"id": qid, "track": track, "score": float(prediction.score)}
    return {**row, "scope": in_scope}


def write_predictions(path: str | Path, predictions: Sequence[Optional[Response]],
                      universe_ids: Sequence[str], answered: frozenset[str]) -> None:
    """gzip JSON lines `{"id", "track": [[f, x0, y0, x1, y1], ...] | null, "score": float | null, "scope": bool}`.

    `universe_ids` gives the id of each row (the padded order); rows of unanswered queries have null track/score.
    `scope` marks the queries in `answered` (the queries the method itself scored).
    """
    if len(predictions) != len(universe_ids):
        raise ValueError(f"{len(predictions)} predictions for {len(universe_ids)} ids")
    if len(set(universe_ids)) != len(universe_ids):
        raise ValueError("duplicate query ids")
    lines = [json.dumps(_row(q, p, q in answered)) + "\n" for q, p in zip(universe_ids, predictions)]

    def write(tmp: Path) -> None:
        with gzip.open(tmp, "wt") as fh:
            fh.writelines(lines)

    _replace_atomic(Path(path), write)


def _response(row: Mapping[str, Any], path: Path) -> Response:
    value = float(row["score"])
    if not math.isfinite(value):
        raise ValueError(f"{path}: non-finite score of {row['id']}")
    track = tuple((int(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4])) for b in row["track"])
    return Response(qid=str(row["id"]), track=track, score=value)


def read_predictions(path: str | Path) -> list[Optional[Response]]:
    """Read a prediction file written by `write_predictions` (None for unanswered rows), in file order."""
    path = Path(path)
    out: list[Optional[Response]] = []
    seen: set[str] = set()
    with gzip.open(path, "rt") as fh:
        for line in fh:
            row = json.loads(line)
            if row["id"] in seen:
                raise ValueError(f"{path}: duplicate query {row['id']}")
            seen.add(row["id"])
            out.append(None if row["track"] is None else _response(row, path))
    return out


def write_report(path: str | Path, report: Mapping[str, Any]) -> None:
    """Write a JSON report atomically (indent 1, sorted keys)."""
    text = json.dumps(report, indent=1, sort_keys=True)
    _replace_atomic(Path(path), lambda tmp: tmp.write_text(text))


_TABLE = (("tAP25", "tap25", "{:.4f}"), ("stAP25", "stap25", "{:.4f}"), ("success", "success", "{:.2f}"),
          ("recovery", "recovery", "{:.2f}"))


def results_table(rows: Mapping[str, Metrics]) -> str:
    """Markdown table of tAP25, stAP25, success and recovery per named row (AP as fractions, others in %)."""
    head = "| method | " + " | ".join(name for name, _, _ in _TABLE) + " |\n"
    rule = "|" + "---|" * (len(_TABLE) + 1) + "\n"
    body = "".join(f"| {name} | " + " | ".join(fmt.format(getattr(m, attr)) for _, attr, fmt in _TABLE) + " |\n"
                   for name, m in rows.items())
    return head + rule + body
