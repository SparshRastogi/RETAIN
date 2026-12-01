import numpy as np
import pytest
import torch

from retain.config import RetainConfig, TrackConfig
from retain.track import tracker as tr
from retain.types import NO_BOX, Candidate, Observation, TrackPlan, TrackRecord, TrackStep, WriteRecord

CFG = TrackConfig()


def step(f, box=(1.0, 2.0, 3.0, 4.0), score=1.0):
    return TrackStep(frame=f, box=box, score=score)


def lost(f):
    return TrackStep(frame=f, box=None, score=-1.0)


def candidate(writes, run_start, f_last, n_writes=None, index=1, slot=952):
    recs = tuple(WriteRecord(frame=f, token_row=r, post_cos=c, pre_cos=None) for f, r, c in writes)
    obs = Observation(slot=slot, start_frame=run_start, start_sec=run_start / 5, last_frame=f_last,
                      last_sec=f_last / 5, writes=recs, n_writes=len(recs) if n_writes is None else n_writes)
    return Candidate(index=index, slot=slot, frame=f_last, t_last=f_last / 5, score=0.5, t_add=0.0, n_upd=1.0,
                     center=(0.5, 0.5), observation=obs)


def plan(qid="q", start=40, row=1, floor=0, moment=50, horizon=99):
    return TrackPlan(qid=qid, candidate=0, slot=0, moment=moment, closed=True, lo=floor, hi=moment, buffer_floor=floor,
                     horizon=horizon, start=start, token_row=row, start_cos=0.9)


# ------------------------------------------------------------------------------------------------ plans

def test_track_moment_closes_at_first_written_frame_after_gap():
    written = [400, 402, 405, 407, 410]
    assert tr.track_moment(400, written, 5, 500) == (407, True)  # 405 = f_last + gap is not after the gap
    assert tr.track_moment(400, written, 5, 407) == (406, False)  # closing frame not before the query
    assert tr.track_moment(410, written, 5, 500) == (499, False)  # clip ends first


def test_best_write_ties_go_to_later_frame_and_window_is_inclusive():
    writes = [WriteRecord(10, 1, 0.9, None), WriteRecord(12, 2, 0.9, 0.5), WriteRecord(15, 3, 0.95, 0.5)]
    assert tr.best_write(writes, 10, 12).frame == 12
    assert tr.best_write(writes, 10, 15).frame == 15
    assert tr.best_write(writes, 13, 14) is None


def test_plan_track_matches_reference_plan():
    # reference plan: run 415..437, moment 445, window 415..441, key L346:445:415:26055, horizon 455
    writes = [(415, 26055, 1.0), (417, 26202, 0.96), (420, 26318, 0.95), (437, 26999, 0.93)]
    written = list(range(410, 500, 5)) + list(range(412, 500, 5))
    cand = candidate(writes, 415, 437, n_writes=10)
    p = tr.plan_track("q", cand, 456, sorted(written), RetainConfig())
    assert (p.moment, p.closed, p.lo, p.hi, p.buffer_floor, p.horizon) == (445, True, 415, 441, 346, 455)
    assert (p.start, p.token_row, p.start_cos, p.candidate, p.slot) == (415, 26055, 1.0, 1, 952)
    assert p.key == "L346:445:415:26055"


def test_plan_track_truncates_window_to_buffer():
    writes = [(0, 1, 0.99), (150, 2, 0.8), (200, 3, 0.7)]
    p = tr.plan_track("q", candidate(writes, 0, 200), 300, [0, 150, 200, 207], RetainConfig())
    assert (p.moment, p.lo, p.hi, p.buffer_floor) == (207, 108, 204, 108)
    assert p.start == 150  # the 0.99 write is older than the buffer


def test_plan_track_min_writes_and_validation():
    cfg = RetainConfig()
    strict = RetainConfig(track=TrackConfig(min_writes=2))
    assert tr.plan_track("q", candidate([(10, 1, 1.0)], 10, 10), 20, [10], strict) is None
    assert tr.plan_track("q", candidate([(10, 1, 1.0)], 10, 10), 20, [10], cfg) is not None
    with pytest.raises(ValueError):
        tr.plan_track("q", candidate([(10, 1, 1.0)], 10, 12), 20, [10], cfg)  # writes do not end at f_last
    with pytest.raises(ValueError):
        tr.plan_track("q", candidate([(10, 1, 1.0), (12, 2, 1.0)], 10, 12, n_writes=1), 20, [10], cfg)


def test_group_plans_dedups_by_key_keeps_max_horizon_and_chunks():
    plans = [plan("a", row=5, horizon=90), plan("b", row=5, horizon=120), plan("c", row=2), plan("d", row=9),
             plan("e", start=45, row=1)]
    groups = tr.group_plans(plans, max_objects=2)
    assert [[p.token_row for p in g] for g in groups] == [[2, 5], [9], [1]]
    assert groups[0][1].horizon == 120 and groups[0][1].qid == "a"
    with pytest.raises(ValueError):
        tr.group_plans(plans, 0)


# ------------------------------------------------------------------------------------------------ prompts, boxes

def test_prompt_point_goes_through_image_pixels():
    pt = np.array([317, 101], np.int16)
    x, y = tr.prompt_point(pt, 518, image_wh=(1920, 1080))
    assert (x, y) == ((101.0 * 1920 / 518) / 1920, (317.0 * 1080 / 518) / 1080)
    assert tr.prompt_point(pt, 518) == (101 / 518, 317 / 518)


def test_mask_box_has_exclusive_far_corner():
    logits = torch.full((1, 1, 6, 8), -1.0)
    logits[0, 0, 2:4, 3:7] = 2.0
    assert tr.mask_box(logits) == (3.0, 2.0, 7.0, 4.0)
    assert tr.mask_box(torch.zeros(6, 8)) is None  # logit 0 is not mask
    with pytest.raises(ValueError):
        tr.mask_box(torch.ones(2, 1, 6, 8))


def test_lost_rule():
    assert tr.is_lost(lost(1), CFG)
    assert tr.is_lost(step(1, score=-0.01), CFG)
    assert not tr.is_lost(step(1, score=0.0), CFG)


def test_cut_lost_keeps_the_limit_th_lost_step():
    steps = [step(10), lost(9), step(8), lost(7), lost(6), step(5)]
    assert [s.frame for s in tr.cut_lost(steps, 2, CFG)] == [10, 9, 8, 7, 6]
    assert len(tr.cut_lost(steps, 3, CFG)) == 6


def test_span_inner_lost_runs_none_trailing_dropped_and_beyond():
    steps = [step(1), lost(2), step(3), lost(4), lost(5)]
    assert tr.span(steps, 8, CFG) == {1: steps[0].box, 2: None, 3: steps[2].box}
    assert tr.span(steps, 1, CFG) == {1: steps[0].box}
    assert tr.span(steps, 8, CFG, beyond=lambda f: f > 2) == {1: steps[0].box}


def test_answer_boxes_backward_limit_and_forward_wins():
    record = TrackRecord(key="L0:3:3:1", buffer_floor=0, moment=3, horizon=9, start=3, token_row=1,
                         image_wh=(100, 50),
                         forward=(step(3, (0, 0, 9, 9)), step(4), lost(5), step(6), step(9)),
                         backward=(lost(2), step(1), lost(0)))
    boxes = tr.answer_boxes(record, 7, CFG)
    assert boxes == {2: None, 1: (1.0, 2.0, 3.0, 4.0), 3: (0, 0, 9, 9), 4: (1.0, 2.0, 3.0, 4.0), 5: None,
                     6: (1.0, 2.0, 3.0, 4.0)}
    short = TrackRecord(**{**record.__dict__, "backward": (lost(2), lost(1), step(0))})
    assert 0 not in tr.answer_boxes(short, 7, CFG)  # backward stops at 2 lost
    with pytest.raises(ValueError):
        tr.answer_boxes(record, 11, CFG)


def test_backward_limit_on_patience_8_record_equals_cut_record():
    rng = np.random.default_rng(0)
    for _ in range(200):
        bwd = tuple(step(50 - i) if rng.random() < 0.6 else lost(50 - i) for i in range(30))
        cut = tr.cut_lost(tr.cut_lost(bwd, 8, CFG), 2, CFG)
        assert tr.span(cut, 8, CFG) == tr.span(bwd, 2, CFG)


def test_response_track_fills_window_and_scales():
    sx, sy = tr.annotation_scale((1920, 1080), (960, 540))
    track = tr.response_track({4: (10.0, 20.0, 30.0, 40.0), 6: None, 7: (2.0, 2.0, 4.0, 4.0)}, (sx, sy))
    assert track == ((4, 5.0, 10.0, 15.0, 20.0), (5, *NO_BOX), (6, *NO_BOX), (7, 1.0, 1.0, 2.0, 2.0))
    assert tr.response_track({}, (1.0, 1.0)) == ()


# ------------------------------------------------------------------------------------------------ frames

def test_to_input_and_clip_frames_lru():
    reads = []

    def read(f):
        reads.append(f)
        return np.full((20, 30, 3), 255, np.uint8)

    frames = tr.ClipFrames([5, 1, 3], read, size=16, keep=2)
    assert frames.frames_in(2, 5) == [3, 5]
    x = frames.input(1)
    assert x.shape == (3, 16, 16) and x.dtype == torch.float16 and float(x.max()) == 1.0
    frames.input(3), frames.input(1), frames.input(5), frames.input(3)
    assert reads == [1, 3, 5, 3] and frames.image_hw == (20, 30)


def test_tracker_state_dict_remaps_and_requires_both_parts():
    sd = {"tracker.a.w": 1, "detector.backbone.vision_backbone.b": 2, "detector.head.c": 3}
    assert tr.tracker_state_dict(sd) == {"a.w": 1, "backbone.vision_backbone.b": 2}
    with pytest.raises(ValueError):
        tr.tracker_state_dict({"tracker.a": 1})
