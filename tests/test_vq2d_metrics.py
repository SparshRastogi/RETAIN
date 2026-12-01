"""The vendored official metric code: structures, IoUs, interpolation and the result keys."""

import numpy as np
import pytest

from retain.eval import vq2d_metrics as vq


def track(frames, box=(0.0, 0.0, 10.0, 10.0), score=None):
    return vq.ResponseTrack([vq.BBox(f, *box) for f in frames], score)


def test_empty_track_extent_and_contiguity():
    empty = track([])
    assert empty.temporal_extent == (0, -1) and empty.length == 0
    assert track([5, 3, 4]).temporal_extent == (3, 5)
    with pytest.raises(ValueError, match="contiguous"):
        track([3, 5])


def test_segment_iou_counts_inclusive_frames():
    got = vq.segment_iou(np.array([0, 9]), np.array([[5, 14], [10, 12], [0, -1]]))
    assert got.tolist() == pytest.approx([5 / 15, 0.0, 0.0])


def test_interpolated_ap_voc2011():
    prec = np.array([0.0, 0.5, 2 / 3])
    rec = np.array([0.0, 0.5, 1.0])
    assert vq.interpolated_prec_rec(prec, rec) == pytest.approx(2 / 3)


def test_spatial_iou_zero_union_raises_unless_guarded():
    flat = vq.BBox(0, 5.0, 5.0, 5.0, 9.0)
    nothing = vq.BBox(0, 0.0, 0.0, 0.0, 0.0)
    with pytest.raises(ZeroDivisionError):
        vq.spatial_iou(flat, nothing)
    gt, pred = vq.ResponseTrack([flat]), vq.ResponseTrack([nothing], 1.0)
    assert vq.spatial_matches_response_track(pred, gt, zero_union_guard=True) == {0: 0.0}


def test_spatio_temporal_iou():
    pred = track([0, 1], (0.0, 0.0, 10.0, 10.0), 1.0)
    gt = track([1, 2], (5.0, 0.0, 15.0, 10.0))
    # intersection 50 on frame 1; volumes 200 + 200
    assert vq.spatio_temporal_iou(pred, [gt]).tolist() == pytest.approx([50 / 350])


def test_result_keys_and_bucket():
    preds = [[track([0, 1], score=0.9)], [track([], score=-1.0)]]
    gts = [track([0, 1]), track([4])]
    crops = [vq.BBox(0, 0.0, 0.0, 10.0, 10.0)] * 2
    result = vq.compute_visual_query_metrics(preds, gts, crops)
    assert list(result) == ["all"]
    keys = list(result["all"])
    want = [vq.PRINT_FORMAT.format(*k) for k in (
        ("Temporal AP", "@ IoU=0.25:0.95"), ("Temporal AP", "@ IoU=0.25"),
        ("SpatioTemporal AP", "@ IoU=0.25:0.95"), ("SpatioTemporal AP", "@ IoU=0.25"),
        ("Tracking % recovery (max scr)", "@ IoU=0.50"), ("Success (max scr)", "@ IoU=0.05"))]
    assert keys == want
    values = list(result["all"].values())
    assert values == pytest.approx([0.5, 0.5, 0.5, 0.5, 200 / 3, 50.0])
