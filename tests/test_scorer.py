"""Scoring semantics the headline relies on (spec data_eval 2f, pitfalls 2-6).

Three valid toy queries (c1:0:1 with 3 GT frames, c1:0:3 with 3, c1:1:1 with 2) and the null-clip one.
"""

import pytest

from retain.config import EvalConfig
from retain.data.ego4d_vq2d import query_universe
from retain.eval.scorer import metrics_dict, pad_predictions, score
from retain.types import NO_BOX, GroundTruth, Metrics, Response
from toy_vq2d import toy_annotation

CFG = EvalConfig()


@pytest.fixture
def universe():
    return query_universe(toy_annotation())


@pytest.fixture
def three(universe):
    """The universe without the null-clip query."""
    return universe[:3]


def perfect(gt, s):
    return Response(gt.qid, gt.boxes, s)


def test_pad_appends_missing_in_universe_order(universe):
    answers = [perfect(universe[2], 0.5), perfect(universe[0], 0.4)]
    padded = pad_predictions(answers, universe)
    assert padded == answers + [None, None]


def test_pad_refuses_unknown_and_duplicate_ids(universe):
    with pytest.raises(ValueError):
        pad_predictions([Response("c9:0:1", (), 0.1)], universe)
    with pytest.raises(ValueError):
        pad_predictions([perfect(universe[0], 0.1), perfect(universe[0], 0.2)], universe)


def test_all_perfect_scores_one(three):
    m = score([perfect(g, 0.9 - i / 10) for i, g in enumerate(three)], three, CFG)
    assert (m.tap25, m.tap, m.stap25, m.stap) == pytest.approx((1.0, 1.0, 1.0, 1.0))
    assert (m.success, m.recovery, m.queries) == (pytest.approx(100.0), pytest.approx(100.0), 3)


def test_missing_query_counts_in_every_denominator(three):
    preds = pad_predictions([perfect(three[0], 0.9), perfect(three[1], 0.8)], three)
    full = score(preds, three, CFG)
    for value in (full.tap25, full.stap25, full.tap, full.stap):
        assert value == pytest.approx(2 / 3, abs=1e-12)
    assert full.success == pytest.approx(200 / 3)
    assert full.recovery == pytest.approx(100 * 6 / 8)  # 3 + 3 of 3 + 3 + 2 GT frames


def test_empty_tracks_rank_below_negative_real_scores(three):
    # The floor is min(real) - 1, so the empty track stays last even when a real score is negative (pitfall 3).
    preds = pad_predictions([perfect(three[0], 0.9), perfect(three[1], -0.5)], three)
    assert score(preds, three, CFG).tap25 == pytest.approx(2 / 3, abs=1e-12)


def test_order_by_score_not_by_position(three):
    # A wrong answer ranked first: precision 0, 1/2, 2/3 at recall 0, 1/3, 2/3 -> interpolated AP 4/9; ranked
    # last it gives 2/3.
    wrong = tuple((b[0] + 10, *b[1:]) for b in three[0].boxes)
    first = [Response(three[0].qid, wrong, 0.95), perfect(three[1], 0.5), perfect(three[2], 0.6)]
    last = [Response(three[0].qid, wrong, 0.05), perfect(three[1], 0.5), perfect(three[2], 0.6)]
    assert score(first, three, CFG).tap25 == pytest.approx(4 / 9, abs=1e-12)
    assert score(last, three, CFG).tap25 == pytest.approx(2 / 3, abs=1e-12)


def test_null_clip_query_is_scored_as_a_miss(universe):
    answers = [perfect(g, 0.9) for g in universe[:3]]
    m = score(pad_predictions(answers, universe), universe, CFG)
    assert m.queries == 4
    assert m.tap25 == pytest.approx(3 / 4, abs=1e-12)
    assert m.success == pytest.approx(75.0)
    assert m.recovery == pytest.approx(100 * 8 / 11)


def test_nothing_answered(three):
    m = score([None, None, None], three, CFG)
    assert (m.tap25, m.success, m.recovery) == (0.0, 0.0, 0.0)


def test_nones_take_the_unanswered_queries_in_universe_order(three):
    # The None between the answers is the first unanswered query (c1:0:3), the last None is c1:1:1.
    a = score([perfect(three[0], 0.9), None, perfect(three[2], 0.7)], three, CFG)
    b = score(pad_predictions([perfect(three[0], 0.9), perfect(three[2], 0.7)], three), three, CFG)
    assert a == b


def test_score_checks_alignment(three):
    with pytest.raises(ValueError):
        score([None, None], three, CFG)
    with pytest.raises(ValueError):
        score([perfect(three[0], 0.9), perfect(three[0], 0.8), None], three, CFG)
    with pytest.raises(ValueError, match="non-finite"):
        score([perfect(three[0], float("nan")), None, None], three, CFG)


def test_non_contiguous_answer_fails(three):
    gaps = Response(three[0].qid, (three[0].boxes[0], three[0].boxes[2]), 0.9)
    with pytest.raises(ValueError, match="contiguous"):
        score([gaps, None, None], three, CFG)


def degenerate_universe():
    # A zero-width GT box on frame 1, met by NO_BOX (a 0/0 per-frame IoU).
    return [GroundTruth("c:0:1", "c", "v", ((0, 0.0, 0.0, 10.0, 10.0), (1, 5.0, 5.0, 5.0, 9.0)))]


def test_zero_union_guard():
    universe = degenerate_universe()
    answer = [Response("c:0:1", ((0, 0.0, 0.0, 10.0, 10.0), (1, *NO_BOX)), 0.9)]
    m = score(answer, universe, CFG)
    assert m.recovery == pytest.approx(50.0)
    assert m.success == pytest.approx(100.0)
    with pytest.raises(ZeroDivisionError):
        score(answer, universe, EvalConfig(zero_union_guard=False))


def test_float_boxes_are_scored_as_floats(three):
    # Shifted by 0.9 px: truncation to int would put the boxes back on the GT.
    shifted = [Response(g.qid, tuple((b[0], *(v + 0.9 for v in b[1:])) for b in g.boxes), 0.9 - i / 10)
               for i, g in enumerate(three)]
    m = score(shifted, three, CFG)
    assert m.stap < 1.0 - 1e-6
    assert m.recovery == pytest.approx(100.0)  # per-frame IoU about 0.9


def test_metrics_dict():
    m = Metrics(tap=0.1, tap25=0.2, stap=0.3, stap25=0.4, success=50.0, recovery=60.0, queries=7)
    assert metrics_dict(m) == {"tAP": 0.1, "tAP25": 0.2, "stAP": 0.3, "stAP25": 0.4, "success": 50.0,
                               "recovery": 60.0, "queries": 7}
