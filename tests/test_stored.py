import json

import pytest

from retain.track import stored

UID = "clip-a"


def job_row(**over):
    row = {"job": "L301:400:387:24292", "extent": "to_loss", "lo": 301, "moment": 400, "horizon": 455,
           "start": 387, "row": 24292, "n_obj": 1, "status": "ok", "image_wh": [1920, 1080],
           "fwd": [[387, [0.0, 0.0, 1920.0, 610.0], 19.375], [388, None, -2.5]],
           "bwd": [[386, [1.0, 2.0, 3.0, 4.0], 0.5]], "fwd_lost": False, "tracked_frames": 3}
    return {**row, **over}


def plan_row(**over):
    row = {"id": "clip-a:1:1", "idx": 1, "slot": 952, "gap": 1.0, "end_pad": 4, "B": 20.0, "rule": "best_post",
           "run_start": 415, "f_last": 437, "n_writes": 10, "moment": 445, "closed": True, "lo": 415, "hi": 441,
           "status": "ok", "start": 415, "row": 26055, "start_cos": 1.0, "job": "L346:445:415:26055",
           "loss": {"lo": 346, "moment": 445, "horizon": 455}, "writes": [], "write_boxes": []}
    return {**row, **over}


def write_run(tmp_path, jobs=(), plans=(), result=None):
    clips, results = tmp_path / "track" / "clips", tmp_path / "track" / "results"
    clips.mkdir(parents=True)
    results.mkdir(parents=True)
    (clips / f"{UID}_jobs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in jobs))
    (clips / f"{UID}_plans.jsonl").write_text("".join(json.dumps(r) + "\n" for r in plans))
    (results / f"{UID}.json").write_text(json.dumps(result or {"track_order": {"clip-a:1:1": [1, 0, 2]}}))
    return tmp_path


def test_load_track_records(tmp_path):
    run = write_run(tmp_path, jobs=[job_row(), job_row(job="L0:1:1:1", lo=0, moment=1, start=1, row=1,
                                                       status="start_frame_missing")])
    records = stored.load_track_records(run, UID)
    assert list(records) == ["L301:400:387:24292"]
    rec = records["L301:400:387:24292"]
    assert (rec.buffer_floor, rec.moment, rec.horizon, rec.start, rec.token_row) == (301, 400, 455, 387, 24292)
    assert rec.image_wh == (1920, 1080)
    assert rec.forward[0].box == (0.0, 0.0, 1920.0, 610.0) and rec.forward[1].box is None
    assert rec.forward[1].score == -2.5 and rec.backward[0].frame == 386


def test_load_track_records_rejects_inconsistent_key(tmp_path):
    run = write_run(tmp_path, jobs=[job_row(job="L1:400:387:24292")])
    with pytest.raises(ValueError):
        stored.load_track_records(run, UID)


def test_load_plans_and_orders(tmp_path):
    run = write_run(tmp_path, plans=[plan_row(), plan_row(idx=2, status="no_write_in_buffer", job=None),
                                     plan_row(idx=3, n_writes=0)])
    (p,) = stored.load_plans(run, UID)
    assert (p.qid, p.candidate, p.slot, p.buffer_floor, p.horizon, p.key) == (
        "clip-a:1:1", 1, 952, 346, 455, "L346:445:415:26055")
    assert len(stored.load_plans(run, UID, min_writes=0)) == 2
    assert stored.load_candidate_orders(run, UID) == {"clip-a:1:1": [1, 0, 2]}


def test_missing_files_fail_loud(tmp_path):
    with pytest.raises(FileNotFoundError):
        stored.load_track_records(tmp_path, UID)
    run = write_run(tmp_path, result={"uid": UID})
    with pytest.raises(ValueError):
        stored.load_candidate_orders(run, UID)
