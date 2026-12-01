import math

import numpy as np
import pytest

from read_fixtures import make_bank, make_candidate, make_query, unit_rows
from retain.config import ReadConfig
from retain.read.features import FEATURE_NAMES, FRAME_FEATURES, NO_CROP, candidate_features, crop_features
from retain.types import VisualCrop

COL = {name: k for k, name in enumerate(FEATURE_NAMES)}
FPS = 5.0


def setup_three():
    rng = np.random.default_rng(1)
    a = unit_rows(rng, 4, 8)
    a[2] = a[0]  # slot 2 has the appearance of slot 0 (similarity 1)
    bank = make_bank(a, [0.0, 0.0, 0.0, 0.0])
    cands = [make_candidate(0, slot=0, frame=50, score=0.9, t_add=2.0, n_upd=3.0, center=(0.2, 0.7)),
             make_candidate(1, slot=1, frame=80, score=0.7, t_add=12.0, n_upd=1.0),
             make_candidate(2, slot=2, frame=20, score=0.6, t_add=1.0, n_upd=2.0)]
    return a, bank, cands


def test_feature_names_match_checkpoint_order():
    assert len(FEATURE_NAMES) == 28
    assert FEATURE_NAMES[11:15] == FRAME_FEATURES
    assert FEATURE_NAMES[-1] == "log_slots_used" and FEATURE_NAMES[23] == "has_crop"


def test_feature_values_by_hand():
    a, bank, cands = setup_three()
    query = make_query(100)
    x, mask = candidate_features(cands, bank, query, frames_before=37, slots_used=4, cfg=ReadConfig(), fps=FPS)
    assert x.dtype == np.float32 and x.shape == (10, 28)
    assert mask.tolist() == [True] * 3 + [False] * 7
    assert not x[3:].any()
    r0, r1, r2 = x[0], x[1], x[2]
    t0 = float(np.float32(10.0))
    want0 = {"cos": 0.9, "rank": 0.0, "gap_top1": 0.0, "gap_next": 0.9 - 0.7,
             "log_sec_before": math.log1p(10.0), "log_sec_since_add": math.log1p(20.0 - 2.0),
             "log_life": math.log1p(t0 - 2.0), "log_n_upd": math.log1p(3.0), "cx": 0.2, "cy": 0.7,
             "centre_dist": math.hypot(-0.3, 0.2)}
    for name, value in want0.items():
        assert r0[COL[name]] == np.float32(value), name
    assert r2[COL["gap_next"]] == 0.0 and r2[COL["rank"]] == 2.0
    assert r1[COL["gap_top1"]] == np.float32(0.9 - 0.7)
    assert r1[COL["log_life"]] == np.float32(math.log1p(16.0 - 12.0))
    assert r1[COL["log_sec_since_add"]] == np.float32(math.log1p(20.0 - 12.0))


def test_cross_candidate_features():
    a, bank, cands = setup_three()
    x, _ = candidate_features(cands, bank, make_query(100), 37, 4, ReadConfig(), FPS)
    sim = a.astype(np.float64) @ a.astype(np.float64).T
    # times: c0 = 10 s, c1 = 16 s, c2 = 4 s
    assert x[0, COL["time_rank"]] == np.float32(0.5) and x[0, COL["is_latest"]] == 0.0
    assert x[1, COL["time_rank"]] == 0.0 and x[1, COL["is_latest"]] == 1.0
    assert x[2, COL["time_rank"]] == 1.0
    assert x[0, COL["sim_max_other"]] == np.float32(max(sim[0, 1], sim[0, 2]))
    assert x[0, COL["sim_mean_other"]] == np.float32((sim[0, 1] + sim[0, 2]) / 2)
    # c2 is identical to c0 (later): similar; c1 is later too, similar only if >= 0.7.
    assert x[2, COL["n_later_similar"]] == 1.0 + float(sim[2, 1] >= 0.7)
    assert x[2, COL["later_best_gap"]] == np.float32(0.9 - 0.6)
    assert x[1, COL["later_best_gap"]] == 0.0


def test_single_candidate_cross_defaults():
    _, bank, cands = setup_three()
    x, _ = candidate_features(cands[:1], bank, make_query(100), 37, 4, ReadConfig(), FPS)
    for name in ("time_rank", "sim_max_other", "sim_mean_other", "n_later_similar", "later_best_gap"):
        assert x[0, COL[name]] == 0.0
    assert x[0, COL["is_latest"]] == 1.0 and x[0, COL["n_valid_frac"]] == np.float32(0.1)


def test_question_features_and_crop():
    _, bank, cands = setup_three()
    x, _ = candidate_features(cands, bank, make_query(100), 37, 4, ReadConfig(), FPS)
    want = {"crop_log_area": math.log(40 * 20 / (400 * 200)), "crop_log_aspect": math.log(2.0), "has_crop": 1.0,
            "log_frames_before": math.log1p(37), "log_query_sec": math.log1p(20.0), "n_valid_frac": 0.3,
            "log_slots_used": math.log1p(4)}
    for name, value in want.items():
        assert (x[:3, COL[name]] == np.float32(value)).all(), name
    bad = VisualCrop(frame_number=0, x=0, y=0, width=0.0, height=10.0, original_width=100, original_height=100)
    assert crop_features(bad) == NO_CROP and crop_features(None) == NO_CROP


def test_frame_and_dropped_columns_are_zero():
    _, bank, cands = setup_three()
    x, _ = candidate_features(cands, bank, make_query(100), 37, 4, ReadConfig(dropped_features=()), FPS)
    assert not x[:, [COL[n] for n in FRAME_FEATURES]].any()
    x, _ = candidate_features(cands, bank, make_query(100), 37, 4,
                              ReadConfig(dropped_features=("has_crop", "cos")), FPS)
    assert not x[:, COL["has_crop"]].any() and not x[:, COL["cos"]].any()
    assert x[0, COL["rank"]] == 0.0 and x[1, COL["rank"]] == 1.0


def test_feature_input_errors():
    _, bank, cands = setup_three()
    with pytest.raises(ValueError):
        candidate_features(cands, bank, make_query(100), 37, 4, ReadConfig(dropped_features=("nope",)), FPS)
    with pytest.raises(ValueError):
        candidate_features(cands, bank, make_query(100), 37, 4,
                           ReadConfig(num_candidates=2, num_choices=2), FPS)
    x, mask = candidate_features([], bank, make_query(100), 0, 0, ReadConfig(), FPS)
    assert not x.any() and not mask.any()
