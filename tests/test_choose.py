import math

import joblib
import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from retain.read import choose as ch
from retain.read.verify import VerifierNet
from retain.types import Candidate, Observation, TrackRecord, TrackStep, Window

OBS = Observation(slot=0, start_frame=0, start_sec=0.0, last_frame=0, last_sec=0.0, writes=(), n_writes=0)


def _cand(index: int, frame: int, score: float) -> Candidate:
    return Candidate(index=index, slot=index, frame=frame, t_last=frame / 5, score=score, t_add=0.0, n_upd=1.0,
                     center=(0.5, 0.5), observation=OBS)


def _context(**extra) -> dict:
    cands = [_cand(0, 40, 0.9), _cand(1, 30, 0.7)]
    base = {"rerank_features": {"cos": 0.7, "rank": 1.0}, "candidates": cands, "read_count": 7, "max_candidates": 10,
            "window": Window(20, 34), "run_starts": {"10": 5, "1": 25}, "fps": 5.0, "squash_size": 518}
    return {**base, **extra}


def test_answer_features_without_track():
    cand = _cand(1, 30, 0.7)
    out = ch.answer_features(cand, None, 50, _context())
    assert out["c_cos"] == 0.7 and out["c_rank"] == 1.0
    assert np.isclose(out["cos_margin12"], 0.2) and out["cos_top1"] == 0.9
    assert out["log_n_cands"] == math.log1p(7) and out["n_real_frac"] == 0.2 and out["pick_read_rank"] == 1.0
    assert out["win_log_sec"] == math.log1p(15 / 5) and out["win_at_query"] == 0.0 and out["cand_frac"] == 30 / 50
    assert [k for k in out if k.startswith("run_log_sec@")] == ["run_log_sec@1", "run_log_sec@10"]
    assert out["run_log_sec@1"] == math.log1p(1.0)
    assert out["trk_no_track"] == 1.0 and out["trk_tracked"] == 0.0
    assert out["trk_log_len"] == math.log1p(15 / 5) and out["trk_boxed_frac"] == 0.0
    assert out["trk_log_gap_to_query"] == math.log1p(15 / 5)
    assert all(out[n] == 0.0 for n in ch.RUN_FEATURES + ch.STABILITY_FEATURES + ch.AGREEMENT_FEATURES)


def _record() -> TrackRecord:
    fwd = (TrackStep(30, (10.0, 10.0, 20.0, 20.0), 4.0), TrackStep(31, (12.0, 10.0, 22.0, 20.0), 2.0),
           TrackStep(32, None, -1.0))
    bwd = (TrackStep(29, (10.0, 10.0, 20.0, 30.0), 6.0),)
    return TrackRecord(key="k", buffer_floor=0, moment=31, horizon=49, start=30, token_row=0, image_wh=(100, 50),
                       forward=fwd, backward=bwd)


def test_answer_features_tracked_answer():
    rec = _record()
    raw = {29: rec.backward[0].box, 30: rec.forward[0].box, 31: rec.forward[1].box}
    run = ch.RunStats(n_writes=3, writes_in_window=2, start_cos=0.8, start_found=True, start_pre_cos=None,
                      truncated=False, closed=True, write_boxes=((30, 0, 0, 50, 50), (31, 62.16, 103.6, 113.96, 207.2)))
    out = ch.answer_features(_cand(1, 30, 0.7), rec, 50, _context(answer_boxes=raw, forward_lost=True, run=run))
    assert out["trk_tracked"] == 1.0 and out["trk_log_len"] == math.log1p(3 / 5) and out["trk_boxed_frac"] == 1.0
    assert out["trk_log_fwd"] == math.log1p(2) and out["trk_log_bwd"] == math.log1p(1) and out["trk_fwd_lost"] == 1.0
    assert out["trk_score_mean"] == 4.0 and out["trk_score_min"] == 2.0 and out["trk_score_start"] == 4.0
    assert np.isclose(out["trk_area_start"], math.log(100 / 5000))
    assert out["run_log_writes"] == math.log1p(3) and out["run_start_is_add"] == 1.0 and out["run_start_pre_cos"] == 0.0
    assert out["run_closed"] == 1.0 and out["run_start_cos"] == 0.8
    assert out["stab_has"] == 1.0 and np.isclose(out["stab_iou_min"], 0.5) and out["stab_iou_low_frac"] == 0.0
    # one write inside the extent off the start frame: (31, squash box) -> (12, 10, 22, 20) in image px
    assert out["wbox_any"] == 1.0 and out["wbox_log_n"] == math.log1p(1)
    assert np.isclose(out["wbox_iou_mean"], 1.0, atol=1e-3) and out["wbox_overlap50_frac"] == 1.0


def test_answer_features_empty_track_and_missing_context():
    out = ch.answer_features(_cand(0, 40, 0.9), _record(), 50, _context(answer_boxes={}, forward_lost=False))
    assert out["trk_empty"] == 1.0 and out["trk_log_fwd"] == 0.0 and out["trk_score_mean"] == 0.0
    with pytest.raises(ValueError):
        ch.answer_features(_cand(0, 40, 0.9), _record(), 50, _context())
    with pytest.raises(ValueError):
        ch.answer_features(_cand(0, 40, 0.9), None, 50, {"fps": 5.0})


def test_choice_rows_and_design_matrix_rel_columns():
    rows = ch.choice_rows([{"a": 1.0}, {"a": 3.0}], np.array([[0.5, -1.0, 2.0], [1.5, 1.0, 1.0]]))
    assert rows[1] == {"a": 3.0, "cand_rank": 1.0, "ver_logit": 1.5, "ver_gap": 1.0, "ver_n": 1.0}
    x = ch.design_matrix(rows, ["a", "cand_rank", "ver_logit"])
    assert x.tolist() == [[1.0, 0.0, 0.5, -2.0, -1.0, -1.0], [3.0, 1.0, 1.5, 0.0, 0.0, 0.0]]
    with pytest.raises(ValueError):
        ch.design_matrix(rows, ["missing"])
    with pytest.raises(ValueError):
        ch.choice_rows([{"a": 1.0}], np.zeros((2, 3)))


def test_choose_tie_and_strict_margin():
    assert ch.choose(np.array([0.2, 0.5, 0.5]), 0.0) == 1  # tie between ranks 1 and 2 -> lower rank
    assert ch.choose(np.array([0.5, 0.5]), 0.0) == 0  # equal to rank 0 is not a switch
    assert ch.choose(np.array([0.2, 0.5]), 0.3) == 0  # 0.3 is not more than 0.3
    assert ch.choose(np.array([0.2, 0.6]), 0.3) == 1
    with pytest.raises(ValueError):
        ch.choose(np.array([]), 0.0)


def test_chooser_load_and_scores(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 4))
    x[:, 3] = 1.0
    y = x[:, 0] > 0
    model = HistGradientBoostingClassifier(max_iter=5, random_state=0).fit(x, y)
    mean = np.float32([0.0, 0.0, 0.0, 1.0])
    std = np.float32([1.0, 1.0, 1.0, np.inf])
    net = VerifierNet(3, (4, 2), 0.2)
    bundle = {"model": model, "mean": mean, "std": std, "feature_names": ["a", "b", "rel_a", "rel_b"],
              "margin_abs": 0.0, "verifier": {"state": {k: v.numpy() for k, v in net.state_dict().items()},
                                              "mean": np.zeros(3, np.float32), "std": np.ones(3, np.float32),
                                              "d_in": 3, "cfg": {"h1": 4, "h2": 2, "dropout": 0.2}, "cap": 8}}
    joblib.dump(bundle, tmp_path / "chooser.joblib")
    chooser = ch.Chooser.load(tmp_path / "chooser.joblib")
    assert chooser.feature_names == ("a", "b") and chooser.margin == 0.0 and chooser.verifier.cap == 8
    design = np.array([[1.0, 2.0, 3.0, 7.0], [-1.0, 0.0, 0.0, 9.0]])
    want = model.decision_function(np.array([[1.0, 2.0, 3.0, 0.0], [-1.0, 0.0, 0.0, 0.0]]))
    assert np.array_equal(chooser.scores(design), want)
    with pytest.raises(ValueError):
        chooser.scores(np.zeros((1, 3)))
    joblib.dump({**bundle, "feature_names": ["a", "b", "c", "d"]}, tmp_path / "bad.joblib")
    with pytest.raises(ValueError):
        ch.Chooser.load(tmp_path / "bad.joblib")
