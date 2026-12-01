"""Sam3Tracker pass logic against a scripted stand-in for the SAM 3 predictor (no SAM 3 needed)."""

import numpy as np
import pytest
import torch

from retain.config import TrackConfig
from retain.track import tracker as tr
from retain.types import TrackPlan

H, W = 6, 8


class FakeSam3:
    """Implements the predictor calls the tracker makes; `visible(obj, frame)` scripts each object's mask."""

    image_size = 16

    def __init__(self, visible):
        self.visible, self.calls, self.yielded, self.backbone, self.closed = visible, [], [], [], []
        self.n_states = 0

    def init_state(self, video_height, video_width, num_frames, offload_state_to_cpu):
        self.calls.append(("init", video_height, video_width, num_frames, offload_state_to_cpu))
        self.n_states += 1
        return {"obj": self.n_states - 1}

    def add_new_points_or_box(self, inference_state, frame_idx, obj_id, clear_old_points, rel_coordinates,
                              points, labels):
        assert obj_id == 0 and clear_old_points and rel_coordinates
        assert points.dtype == torch.float32 and labels.tolist() == [1]
        self.calls.append(("prompt", inference_state["obj"], frame_idx, tuple(points[0].tolist())))

    def propagate_in_video_preflight(self, inference_state, run_mem_encoder):
        assert run_mem_encoder
        self.calls.append(("preflight", inference_state["obj"]))

    def forward_image(self, image):
        self.backbone.append(image.shape)
        return "features"

    def _prepare_backbone_features(self, out):
        return ("vision", "pos", "sizes")

    def propagate_in_video(self, state, start_frame_idx, max_frame_num_to_track, reverse, tqdm_disable):
        o, seq = state["obj"], state["images"].seq
        self.calls.append(("pass", o, start_frame_idx, max_frame_num_to_track, reverse))
        if reverse:
            ks = range(start_frame_idx, max(start_frame_idx - max_frame_num_to_track, 0) - 1, -1)
        else:
            ks = range(start_frame_idx, min(start_frame_idx + max_frame_num_to_track, len(seq) - 1) + 1)
        try:
            for k in ks:
                self._get_image_feature(state, k, 1)
                self.yielded.append((o, seq[k], reverse))
                logits = torch.full((1, 1, H, W), -1.0)
                ok = self.visible(o, seq[k])
                if ok:
                    logits[0, 0, 1:3, 2:5] = 1.0
                yield k, [0], None, logits, torch.tensor([[2.0 if ok else -3.0]])
        except GeneratorExit:
            self.closed.append(o)
            raise


def frames_of(numbers):
    return tr.ClipFrames(numbers, lambda f: np.zeros((H, W, 3), np.uint8), size=16)


def plan(row, start=4, moment=6, floor=0, horizon=12):
    return TrackPlan(qid="q", candidate=0, slot=0, moment=moment, closed=True, lo=floor, hi=moment,
                     buffer_floor=floor, horizon=horizon, start=start, token_row=row, start_cos=1.0)


def run(visible, plans, numbers=range(0, 13), cfg=TrackConfig()):
    model = FakeSam3(visible)
    tracker = tr.Sam3Tracker(model, cfg, "cpu")
    points = [np.array([259, 129], np.int16)] * len(plans)
    return model, tracker.track_group(plans, points, frames_of(list(numbers)))


def test_pass_order_ranges_and_start_recorded_once():
    model, (rec,) = run(lambda o, f: True, [plan(7)])
    passes = [c for c in model.calls if c[0] == "pass"]
    assert passes == [("pass", 0, 4, 2, False), ("pass", 0, 4, 4, True), ("pass", 0, 7, 5, False)]
    assert [s.frame for s in rec.forward] == list(range(4, 13))
    assert [s.frame for s in rec.backward] == [3, 2, 1, 0]
    assert rec.forward[0].box == (2.0, 1.0, 5.0, 3.0) and rec.forward[0].score == 2.0
    assert (rec.key, rec.horizon, rec.image_wh) == ("L0:6:4:7", 12, (W, H))
    assert model.calls[0] == ("init", H, W, 13, False)
    x, y = model.calls[1][3]
    assert (x, y) == pytest.approx((129 / 518, 259 / 518))


def test_buffered_passes_run_full_range_but_stop_recording():
    # object lost from frame 5 on: backward recording stops at the 2nd lost frame, the pass runs on to the floor
    model, (rec,) = run(lambda o, f: f == 4, [plan(7)], numbers=range(0, 30))
    assert [s.frame for s in rec.backward] == [3, 2]
    assert [f for o, f, r in model.yielded if r] == [4, 3, 2, 1, 0]
    # forward: 2 lost frames before the moment, the lost count carries into the live pass and ends at the 8th
    assert [s.frame for s in rec.forward] == list(range(4, 13))
    assert tr.span(rec.forward, 8, TrackConfig()) == {4: (2.0, 1.0, 5.0, 3.0)}


def test_live_pass_closes_lost_objects_and_carries_lost_count():
    # object 0 is lost from frame 5 (moment 6 -> 2 lost already), object 1 never lost
    visible = {0: lambda f: f <= 4, 1: lambda f: True}
    cfg = TrackConfig(lost_limit_forward=4)
    model, recs = run(lambda o, f: visible[o](f), [plan(1), plan(2)], cfg=cfg)
    assert [s.frame for s in recs[0].forward] == [4, 5, 6, 7, 8]  # 2 lost before the moment + 2 live
    assert [s.frame for s in recs[1].forward] == list(range(4, 13))
    assert model.closed == [0]
    live = [(o, f) for o, f, r in model.yielded if not r and f > 6]
    assert [f for o, f in live if o == 0] == [7, 8]


def test_live_pass_skips_objects_done_in_buffered_forward():
    visible = {0: lambda f: f == 4, 1: lambda f: True}
    model, recs = run(lambda o, f: visible[o](f), [plan(1), plan(2)], cfg=TrackConfig(lost_limit_forward=2))
    live_calls = [c for c in model.calls if c[0] == "pass" and c[2] == 7]
    assert live_calls == [("pass", 1, 7, 5, False)]
    assert [s.frame for s in recs[0].forward] == [4, 5, 6]


def test_shared_backbone_pass_per_frame_and_lockstep():
    model, _ = run(lambda o, f: True, [plan(1), plan(2), plan(3)])
    assert len(model.backbone) == 3 + 5 + 6  # fwd 4..6, bwd 4..0, live 7..12: once per frame for all states
    first = [o for o, f, r in model.yielded[:3]]
    assert first == [0, 1, 2]


def test_missing_frames_are_skipped_and_offload_threshold():
    cfg = TrackConfig(offload_object_frames=10)
    model, (rec,) = run(lambda o, f: True, [plan(7)], numbers=[0, 1, 2, 4, 6, 9, 12], cfg=cfg)
    assert [s.frame for s in rec.forward] == [4, 6, 9, 12]
    assert [s.frame for s in rec.backward] == [2, 1, 0]
    assert model.calls[0] == ("init", H, W, 7, False)
    model, _ = run(lambda o, f: True, [plan(1), plan(2)], numbers=[0, 1, 2, 4, 6, 9, 12], cfg=cfg)
    assert model.calls[0][-1] is True


def test_track_group_validation():
    with pytest.raises(ValueError):
        run(lambda o, f: True, [plan(1)], numbers=[0, 1, 2, 3, 5])  # start frame missing
    with pytest.raises(ValueError):
        run(lambda o, f: True, [plan(1), plan(2, start=5)])  # not one group


def test_load_refuses_cpu(tmp_path):
    with pytest.raises(ValueError):
        tr.Sam3Tracker.load(tmp_path / "sam3.pt", TrackConfig(), "cpu")
