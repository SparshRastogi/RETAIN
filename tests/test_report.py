import gzip
import json

import pytest

from retain.eval.report import read_predictions, results_table, write_predictions, write_report
from retain.types import Metrics, Response


def test_predictions_round_trip_and_row_format(tmp_path):
    path = tmp_path / "out" / "predictions.jsonl.gz"
    preds = [Response("a", ((1, 0.0, 1.5, 2.0, 3.0), (2, 0.0, 0.0, 0.0, 0.0)), 0.25), Response("b", (), 0.1), None]
    write_predictions(path, preds, ["a", "b", "c"], frozenset({"a", "b"}))
    with gzip.open(path, "rt") as fh:
        lines = fh.read().splitlines()
    assert lines[0] == ('{"id": "a", "track": [[1, 0.0, 1.5, 2.0, 3.0], [2, 0.0, 0.0, 0.0, 0.0]], "score": 0.25, '
                        '"scope": true}')
    assert json.loads(lines[2]) == {"id": "c", "track": None, "score": None, "scope": False}
    assert read_predictions(path) == preds
    assert list(path.parent.iterdir()) == [path]  # no temporary file left


def test_write_predictions_checks_rows(tmp_path):
    path = tmp_path / "p.jsonl.gz"
    with pytest.raises(ValueError):
        write_predictions(path, [Response("b", (), 0.1)], ["a"], frozenset())
    with pytest.raises(ValueError):
        write_predictions(path, [None], ["a", "b"], frozenset())
    with pytest.raises(ValueError):
        write_predictions(path, [None, None], ["a", "a"], frozenset())
    assert not path.exists()


def test_read_predictions_refuses_duplicates_and_non_finite(tmp_path):
    path = tmp_path / "p.jsonl.gz"
    write_predictions(path, [None], ["a"], frozenset())
    with gzip.open(path, "at") as fh:
        fh.write(json.dumps({"id": "a", "track": None, "score": None, "scope": True}) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        read_predictions(path)
    with gzip.open(path, "wt") as fh:
        fh.write(json.dumps({"id": "a", "track": [], "score": float("inf"), "scope": True}) + "\n")
    with pytest.raises(ValueError, match="non-finite"):
        read_predictions(path)


def test_write_report_sorted_indent_one(tmp_path):
    path = tmp_path / "report.json"
    write_report(path, {"b": 1, "a": {"y": 2, "x": 3}})
    assert path.read_text() == '{\n "a": {\n  "x": 3,\n  "y": 2\n },\n "b": 1\n}'


def test_results_table():
    m = Metrics(tap=0.44, tap25=0.6131873, stap=0.21, stap25=0.4408599, success=62.524961, recovery=49.792119,
                queries=4507)
    text = results_table({"RETAIN": m})
    assert text.splitlines() == ["| method | tAP25 | stAP25 | success | recovery |", "|---|---|---|---|---|",
                                 "| RETAIN | 0.6132 | 0.4409 | 62.52 | 49.79 |"]
