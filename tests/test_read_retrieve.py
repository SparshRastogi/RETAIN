import numpy as np
import pytest
import torch

from read_fixtures import FakeMemory, make_bank, make_candidate, unit_rows
from retain.config import RetainConfig, config_from_dict
from retain.read.retrieve import observation_window, read_slots, retrieve
from retain.types import Window


def two_d_bank(scores, times, used=None):
    """Slots whose cosine to the cue (1, 0) is exactly the given score."""
    s = np.asarray(scores, dtype=np.float64)
    a = np.stack([s, np.sqrt(1 - s ** 2)], axis=1)
    return make_bank(a, times, used=used)


CUE = torch.tensor([1.0, 0.0])


def test_read_orders_by_score_then_later_time_then_slot():
    bank = two_d_bank([0.5, 0.9, 0.5, 0.5], [10.0, 0.0, 20.0, 20.0])
    got = read_slots(bank, CUE, nms_sec=0.0)
    # 0.0 s radius keeps everything apart from equal times (|dt| > 0 fails for slots 2 and 3).
    assert [slot for slot, _, _ in got] == [1, 2, 0]


def test_read_ignores_unused_slots_and_empty_bank():
    bank = two_d_bank([0.9, 0.8], [0.0, 10.0], used=[False, True])
    assert [s for s, _, _ in read_slots(bank, CUE, 2.0)] == [1]
    empty = two_d_bank([0.9], [0.0], used=[False])
    assert read_slots(empty, CUE, 2.0) == []


def test_nms_is_strict_on_float32_times_compared_in_float64():
    # Decimal gaps are all 2.0 s; float32 storage makes them 2.0 exactly, just above, or just below.
    exact = two_d_bank([0.9, 0.8], [0.0, 2.0])
    above = two_d_bank([0.9, 0.8], [0.2, 2.2])  # float32 gap 2.0000000447...
    below = two_d_bank([0.9, 0.8], [0.6, 2.6])  # float32 gap 1.9999998807...
    assert len(read_slots(exact, CUE, 2.0)) == 1
    assert len(read_slots(above, CUE, 2.0)) == 2
    assert len(read_slots(below, CUE, 2.0)) == 1
    t = read_slots(above, CUE, 2.0)[1][1]
    assert t == float(np.float32(2.2))


def test_nms_compares_against_every_kept_slot():
    # Slot 2 is far from slot 0 but within the radius of the kept slot 1.
    bank = two_d_bank([0.9, 0.8, 0.7, 0.6], [0.0, 3.0, 4.5, 1.0])
    assert [s for s, _, _ in read_slots(bank, CUE, 2.0)] == [0, 1]


def test_read_scores_are_float32_products_widened():
    rng = np.random.default_rng(0)
    a = unit_rows(rng, 6, 16)
    bank = make_bank(a, np.arange(6) * 5.0)
    cue = rng.standard_normal(16).astype(np.float32) * 3.0
    got = read_slots(bank, torch.from_numpy(cue), 2.0)
    q = torch.nn.functional.normalize(torch.from_numpy(cue), dim=0)
    want = (torch.from_numpy(a) @ q).double().tolist()
    assert {s: score for s, _, score in got} == {s: want[s] for s in range(6)}
    assert read_slots(bank, cue * 4.0, 2.0) == got  # numpy cue; an exact rescale changes nothing


def test_read_rejects_bad_cue_and_radius():
    bank = two_d_bank([0.9], [0.0])
    with pytest.raises(ValueError):
        read_slots(bank, torch.zeros(3), 2.0)
    with pytest.raises(ValueError):
        read_slots(bank, CUE, -1.0)


def test_retrieve_takes_first_n_with_slot_fields():
    cfg = config_from_dict({"read": {"num_candidates": 2, "num_choices": 2}})
    s = np.array([0.9, 0.8, 0.7])
    a = np.stack([s, np.sqrt(1 - s ** 2)], axis=1)
    bank = make_bank(a, [10.0, 20.0, 30.0], f_last=[50, 100, 150], t_add=[1.0, 2.0, 3.0], n_upd=[4, 5, 6],
                     c_last=[[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    cands = retrieve(FakeMemory(bank, starts={1: 90}), CUE, cfg)
    assert [c.slot for c in cands] == [0, 1]
    c = cands[1]
    assert (c.index, c.frame, c.t_add, c.n_upd) == (1, 100, 2.0, 5.0)
    assert c.center == (float(np.float32(0.3)), float(np.float32(0.4)))
    assert c.score == float(np.float32(a[1] @ np.array([1.0, 0.0], np.float32)))
    assert c.observation.start_frame == 90 and c.observation.slot == 1


def test_retrieve_empty_memory():
    bank = two_d_bank([0.9], [0.0], used=[False])
    assert retrieve(FakeMemory(bank), CUE, RetainConfig()) == []


def test_observation_window_pads_end_and_clips_to_query():
    cand = make_candidate(0, slot=0, frame=50, score=0.9, start=40)
    assert observation_window(cand, query_frame=100, end_pad_frames=4) == Window(40, 54)
    assert observation_window(cand, query_frame=52, end_pad_frames=4) == Window(40, 51)
    assert observation_window(cand, query_frame=41, end_pad_frames=0) == Window(40, 40)


def test_observation_window_refuses_non_causal():
    cand = make_candidate(0, slot=0, frame=50, score=0.9, start=40)
    with pytest.raises(ValueError):
        observation_window(cand, query_frame=40, end_pad_frames=4)
    with pytest.raises(ValueError):
        observation_window(cand, query_frame=100, end_pad_frames=-1)
    late_start = make_candidate(0, slot=0, frame=50, score=0.9, start=60)
    with pytest.raises(ValueError):
        observation_window(late_start, query_frame=100, end_pad_frames=4)
