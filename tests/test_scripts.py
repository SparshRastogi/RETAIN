"""The command-line scripts: they import, parse their options and convert their inputs and outputs."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

from retain.types import NO_BOX, Query, Response, VisualCrop

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
NAMES = ("extract_regions", "build_memory", "answer_queries", "evaluate", "train_heads", "demo_video")


@pytest.fixture(scope="module")
def scripts():
    sys.path.insert(0, str(SCRIPTS))
    try:
        yield {n: importlib.import_module(n) for n in NAMES}
    finally:
        sys.path.remove(str(SCRIPTS))


def test_every_script_prints_its_help():
    env = {**os.environ, "PYTHONPATH": str(SCRIPTS.parent)}
    for name in NAMES:
        run = subprocess.run([sys.executable, str(SCRIPTS / f"{name}.py"), "--help"], capture_output=True,
                             text=True, cwd=SCRIPTS.parent, env=env, timeout=120)
        assert run.returncode == 0, (name, run.stderr[-2000:])
        assert "--config" in run.stdout and "--paths" in run.stdout, name


def test_evaluate_names_prediction_files(scripts):
    named = scripts["evaluate"]._named(["ours=a/p.jsonl.gz", "runs/base.jsonl.gz"])
    assert named == {"ours": Path("a/p.jsonl.gz"), "base": Path("runs/base.jsonl.gz")}
    with pytest.raises(SystemExit):
        scripts["evaluate"]._named(["x=a", "x=b"])


def test_demo_query_uses_frame_pixels(scripts):
    demo = scripts["demo_video"]
    q = demo.demo_query(12, (10.0, 20.0, 30.0, 40.0), 50, (480, 640))
    assert q.image_wh == (640, 480) and q.query_frame == 50
    assert (q.visual_crop.original_width, q.visual_crop.original_height) == (640, 480)
    assert (q.visual_crop.frame_number, q.visual_crop.width) == (12, 30.0)


def test_demo_answer_marks_frames_without_a_box(scripts):
    demo = scripts["demo_video"]
    response = Response("demo:0:1", ((3, 1.0, 2.0, 3.0, 4.0), (4, *NO_BOX)), 0.25)
    out = demo.response_dict(response)
    assert out == {"answered": True, "score": 0.25, "window": [3, 4],
                   "track": [{"frame": 3, "box": [1.0, 2.0, 3.0, 4.0]}, {"frame": 4, "box": None}]}
    assert demo.response_dict(None) == {"answered": False}


def test_build_memory_rows_of_an_empty_read(scripts):
    crop = VisualCrop(5, 1.0, 1.0, 4.0, 4.0, 64, 48)
    query = Query("c:0:1", "c", "v", 0, "1", 20, crop)
    row = scripts["build_memory"].read_row(query, None)
    assert row == {"id": "c:0:1", "clip_uid": "c", "query_frame": 20, "n_read": 0, "candidates": [], "order": [],
                   "plans": []}
