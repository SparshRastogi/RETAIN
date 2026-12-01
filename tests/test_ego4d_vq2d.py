import json

import pytest

from retain.data.ego4d_vq2d import (answerable_queries, clip_videos, load_annotations, query_id,
                                    query_universe)
from retain.types import VisualCrop
from toy_vq2d import rt, toy_annotation


@pytest.fixture
def toy():
    return toy_annotation()


def qsets(a, clip=0, ann=0):
    return a["videos"][0]["clips"][clip]["annotations"][ann]["query_sets"]


def test_query_id_with_and_without_clip():
    assert query_id("c1", "v1", 2, "3") == "c1:2:3"
    assert query_id(None, "v2", 0, "1") == "null-clip:v2:0:1"
    assert query_id("", "v2", 0, "1") == "null-clip:v2:0:1"


def test_universe_is_valid_sets_in_file_order_with_null_clip(toy):
    universe = query_universe(toy)
    assert [g.qid for g in universe] == ["c1:0:1", "c1:0:3", "c1:1:1", "null-clip:v2:0:1"]
    assert universe[0].boxes[0] == (3, 10.0, 20.0, 40.0, 60.0)
    assert universe[3].clip_uid is None and universe[3].video_uid == "v2"


def test_universe_sorts_boxes_by_frame(toy):
    qsets(toy)["1"]["response_track"] = rt([5, 3, 4])
    assert [b[0] for b in query_universe(toy)[0].boxes] == [3, 4, 5]


def test_missing_is_valid_counts_as_invalid(toy):
    del qsets(toy)["1"]["is_valid"]
    assert "c1:0:1" not in [g.qid for g in query_universe(toy)]


def test_non_boolean_is_valid_fails(toy):
    qsets(toy)["1"]["is_valid"] = 1
    with pytest.raises(ValueError, match="is_valid"):
        query_universe(toy)


@pytest.mark.parametrize("track", [[], rt([3, 5]), rt([3, 3, 4])])
def test_universe_refuses_empty_or_non_contiguous_ground_truth(toy, track):
    qsets(toy)["1"]["response_track"] = track
    with pytest.raises(ValueError):
        query_universe(toy)


def test_universe_refuses_duplicate_ids(toy):
    toy["videos"].append({"video_uid": "v3", "clips": [toy["videos"][0]["clips"][0]]})
    with pytest.raises(ValueError, match="duplicate"):
        query_universe(toy)


def test_answerable_queries_drop_null_clip_and_incomplete_sets(toy):
    del qsets(toy)["3"]["visual_crop"]
    queries = answerable_queries(toy)
    assert [q.qid for q in queries] == ["c1:0:1", "c1:1:1"]
    q = queries[0]
    assert (q.clip_uid, q.video_uid, q.annotation_index, q.query_set_key) == ("c1", "v1", 0, "1")
    assert q.query_frame == 25 and q.object_title == "cup"
    assert q.visual_crop == VisualCrop(10, 1.0, 2.0, 50.0, 60.0, 640, 480)


def test_answerable_queries_need_a_query_frame(toy):
    del qsets(toy)["1"]["query_frame"]
    assert [q.qid for q in answerable_queries(toy)] == ["c1:0:3", "c1:1:1"]


def test_image_wh_comes_from_the_first_box_by_frame(toy):
    track = rt([4, 5]) + rt([3], w=1920, h=1080)
    qsets(toy)["1"]["response_track"] = track
    assert answerable_queries(toy)[0].image_wh == (1920, 1080)


def test_clip_videos(toy):
    assert clip_videos(toy) == {"c1": "v1"}
    toy["videos"][1]["clips"].append({"clip_uid": "c1", "annotations": []})
    with pytest.raises(ValueError, match="listed under"):
        clip_videos(toy)


def test_load_annotations(tmp_path, toy):
    path = tmp_path / "vq.json"
    path.write_text(json.dumps(toy))
    assert load_annotations(path) == toy
    path.write_text(json.dumps({"clips": []}))
    with pytest.raises(ValueError, match="videos"):
        load_annotations(path)
