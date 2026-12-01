# MIT License
#
# Copyright (c) 2021 EGO4D Dataset and Benchmark Suite
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Official Ego4D VQ2D metrics (spec data_eval 2f.4, 5).

Vendored from EGO4D/episodic-memory, commit 5275b9570a3d77884e8685bad474309f7778db1f,
files `VQ2D/vq2d/structures.py` (BBox, ResponseTrack) and `VQ2D/vq2d/metrics/{metrics,utils,temporal_metrics,
spatio_temporal_metrics,success_metrics,tracking_metrics}.py`, merged into one module. Changes to the original:

- `np.float` (removed in NumPy 1.24) is replaced by `float`;
- the print on an empty response track is removed;
- `zero_union_guard` (off by default) scores a 0/0 per-frame spatial IoU as 0 instead of raising
  `ZeroDivisionError`; it only changes inputs on which the original raises;
- the unused JSON helpers and the search-efficiency inputs are dropped.

The metric arithmetic, the sort order (`argsort()[::-1]`, whose tie order depends on NumPy's sort dispatch) and the
matching rules are unchanged.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

PRINT_FORMAT = "{:<30s} {:<15s}"


# ----------------------------------------------------------------------------------------------------------------
# structures.py
# ----------------------------------------------------------------------------------------------------------------

class BBox:
    def __init__(self, fno, x1, y1, x2, y2):
        self.fno = fno
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2

    def area(self):
        return (self.x2 - self.x1) * (self.y2 - self.y1)

    def __repr__(self):
        return "BBox[fno = {}, x1 = {}, y1 = {}, x2 = {}, y2 = {}]".format(
            self.fno, self.x1, self.y1, self.x2, self.y2
        )


class ResponseTrack:
    def __init__(self, bboxes: List[BBox], score: float = None):
        # A set of bounding boxes with time, and an optional confidence score
        self._bboxes = sorted(bboxes, key=lambda x: x.fno)
        if self._check_empty(self._bboxes):
            self._empty_init()
        else:
            self._non_empty_init(self._bboxes)
        self._score = score
        self._check_contiguous()

    @property
    def temporal_extent(self):
        return (self._t_start, self._t_end)

    @property
    def bboxes(self):
        return self._bboxes

    @property
    def length(self):
        return self._length

    @property
    def score(self):
        return self._score

    def has_score(self):
        return self._score is not None

    def _check_empty(self, bboxes):
        return len(bboxes) == 0

    def _empty_init(self):
        self._t_start = 0
        self._t_end = -1
        self._length = 0

    def _non_empty_init(self, bboxes):
        self._t_start = bboxes[0].fno
        self._t_end = bboxes[-1].fno
        self._length = len(bboxes)

    def _check_contiguous(self):
        if self._length != (self._t_end - self._t_start + 1):
            raise ValueError("====> ResponseTrack: BBoxes not contiguous")

    def volume(self):
        v = 0.0
        for bbox in self._bboxes:
            v += bbox.area()
        return v


# ----------------------------------------------------------------------------------------------------------------
# metrics/utils.py
# ----------------------------------------------------------------------------------------------------------------

def segment_iou(target_segment: np.ndarray, candidate_segments: np.ndarray) -> np.ndarray:
    """Temporal IoU of a target segment with N candidate segments (inclusive frame ends)."""
    tt1 = np.maximum(target_segment[0], candidate_segments[:, 0])
    tt2 = np.minimum(target_segment[1], candidate_segments[:, 1])
    # Intersection including Non-negative overlap score.
    segments_intersection = (tt2 - tt1 + 1).clip(0)
    # Segment union.
    segments_union = (
        (candidate_segments[:, 1] - candidate_segments[:, 0] + 1)
        + (target_segment[1] - target_segment[0] + 1)
        - segments_intersection
    )
    tIoU = segments_intersection.astype(float) / segments_union
    return tIoU


def interpolated_prec_rec(prec: np.ndarray, rec: np.ndarray) -> np.ndarray:
    """Interpolated AP - VOCdevkit from VOC 2011."""
    mprec = np.hstack([[0], prec, [0]])
    mrec = np.hstack([[0], rec, [1]])
    for i in range(len(mprec) - 1)[::-1]:
        mprec[i] = max(mprec[i], mprec[i + 1])
    idx = np.where(mrec[1::] != mrec[0:-1])[0] + 1
    ap = np.sum((mrec[idx] - mrec[idx - 1]) * mprec[idx])
    return ap


def spatial_iou(box1: BBox, box2: BBox) -> float:
    """IoU between two boxes."""
    xi_s = max(box1.x1, box2.x1)
    xi_e = min(box1.x2, box2.x2)
    yi_s = max(box1.y1, box2.y1)
    yi_e = min(box1.y2, box2.y2)
    inter = (np.clip(xi_e - xi_s, 0, np.inf) * np.clip(yi_e - yi_s, 0, np.inf)).item()

    area1 = box1.area()
    area2 = box2.area()

    iou = inter / (area1 + area2 - inter)

    return iou


def _spatial_iou_zero_union(box1: BBox, box2: BBox) -> float:
    """`spatial_iou`, with a 0/0 union (a degenerate box against a zero-area box) scored 0."""
    try:
        return spatial_iou(box1, box2)
    except ZeroDivisionError:
        return 0.0


def spatial_intersection(box1: BBox, box2: BBox) -> float:
    """Intersection area between two boxes."""
    xi_s = max(box1.x1, box2.x1)
    xi_e = min(box1.x2, box2.x2)
    yi_s = max(box1.y1, box2.y1)
    yi_e = min(box1.y2, box2.y2)
    inter = (np.clip(xi_e - xi_s, 0, np.inf) * np.clip(yi_e - yi_s, 0, np.inf)).item()

    return inter


def spatio_temporal_iou_response_track(rt1: ResponseTrack, rt2: ResponseTrack) -> float:
    """Tube IoU between two response tracks (one box per frame)."""
    boxes1_dict = {box.fno: box for box in rt1.bboxes}
    inter = 0.0
    for box2 in rt2.bboxes:
        box1 = boxes1_dict.get(box2.fno, None)
        if box1 is None:
            continue
        inter += spatial_intersection(box1, box2)
    volume1 = rt1.volume()
    volume2 = rt2.volume()

    iou = inter / (volume1 + volume2 - inter)

    return iou


def spatio_temporal_iou(target_rt: ResponseTrack, candidate_rts: List[ResponseTrack]) -> np.ndarray:
    """Spatio-temporal IoU of a target track (prediction) with each candidate track (ground truth)."""
    ious = []
    for candidate_rt in candidate_rts:
        ious.append(spatio_temporal_iou_response_track(target_rt, candidate_rt))

    return np.array(ious)


def spatial_matches_response_track(pred: ResponseTrack, gt: ResponseTrack,
                                   zero_union_guard: bool = False) -> Dict[str, float]:
    """Per ground-truth frame, the IoU with the predicted box on the same frame (0 if there is none)."""
    iou_fn = _spatial_iou_zero_union if zero_union_guard else spatial_iou
    gt_dict = {box.fno: box for box in gt.bboxes}
    ious = {box.fno: 0.0 for box in gt.bboxes}
    for pred_box in pred.bboxes:
        gt_box = gt_dict.get(pred_box.fno, None)
        if gt_box is not None:
            ious[gt_box.fno] = iou_fn(gt_box, pred_box)
    return ious


def spatio_temporal_iou_matches(target_rt: ResponseTrack, candidate_rts: List[ResponseTrack],
                                zero_union_guard: bool = False) -> List[Dict[str, float]]:
    """Per candidate (ground truth), the per-frame IoUs with the target (prediction)."""
    ious = []
    for candidate_rt in candidate_rts:
        ious.append(spatial_matches_response_track(target_rt, candidate_rt, zero_union_guard))
    return ious


# ----------------------------------------------------------------------------------------------------------------
# Shared data-frame import of the detection-style metrics
# ----------------------------------------------------------------------------------------------------------------

def _import_track_ground_truth(ground_truth: List[ResponseTrack]) -> pd.DataFrame:
    video_lst, response_track_lst = [], []
    for i, gt in enumerate(ground_truth):
        video_lst.append(i)
        response_track_lst.append(gt)
    return pd.DataFrame({"video-id": video_lst, "response_track": response_track_lst})


def _import_track_prediction(prediction: List[List[ResponseTrack]]) -> pd.DataFrame:
    video_lst, response_track_lst, score_lst = [], [], []
    for i, preds in enumerate(prediction):
        for pred in preds:
            video_lst.append(i)
            response_track_lst.append(pred)
            score_lst.append(pred.score)
    return pd.DataFrame({"video-id": video_lst, "response_track": response_track_lst, "score": score_lst})


def _greedy_ap(ground_truth: pd.DataFrame, prediction: pd.DataFrame, thresholds: Sequence[float],
               iou_fn) -> np.ndarray:
    """AP per threshold: predictions in decreasing score order, each matched to an unlocked ground truth."""
    ap = np.zeros(len(thresholds))
    if prediction.empty:
        return ap

    npos = float(len(ground_truth))
    lock_gt = np.ones((len(thresholds), len(ground_truth))) * -1
    # Sort predictions by decreasing score order.
    sort_idx = prediction["score"].values.argsort()[::-1]
    prediction = prediction.loc[sort_idx].reset_index(drop=True)

    tp = np.zeros((len(thresholds), len(prediction)))
    fp = np.zeros((len(thresholds), len(prediction)))

    ground_truth_gbvn = ground_truth.groupby("video-id")

    for idx, this_pred in prediction.iterrows():
        try:
            ground_truth_videoid = ground_truth_gbvn.get_group(this_pred["video-id"])
        except Exception:
            fp[:, idx] = 1
            continue

        this_gt = ground_truth_videoid.reset_index()
        tiou_arr = iou_fn(this_pred, this_gt)
        tiou_sorted_idx = tiou_arr.argsort()[::-1]
        for tidx, tiou_thr in enumerate(thresholds):
            for jdx in tiou_sorted_idx:
                if tiou_arr[jdx] < tiou_thr:
                    fp[tidx, idx] = 1
                    break
                if lock_gt[tidx, this_gt.loc[jdx]["index"]] >= 0:
                    continue
                tp[tidx, idx] = 1
                lock_gt[tidx, this_gt.loc[jdx]["index"]] = idx
                break

            if fp[tidx, idx] == 0 and tp[tidx, idx] == 0:
                fp[tidx, idx] = 1

    tp_cumsum = np.cumsum(tp, axis=1).astype(float)
    fp_cumsum = np.cumsum(fp, axis=1).astype(float)
    recall_cumsum = tp_cumsum / npos

    precision_cumsum = tp_cumsum / (tp_cumsum + fp_cumsum)

    for tidx in range(len(thresholds)):
        ap[tidx] = interpolated_prec_rec(precision_cumsum[tidx, :], recall_cumsum[tidx, :])

    return ap


def _ap_metrics(metric_uuid: str, thresholds: np.ndarray, to_report: List[float], ap: np.ndarray,
                ignore_iou_averaging: bool) -> Dict[str, float]:
    metrics = OrderedDict()
    avg_suffix = f"@ IoU={thresholds[0]:.2f}:{thresholds[-1]:.2f}"
    if not ignore_iou_averaging:
        metrics[PRINT_FORMAT.format(metric_uuid, avg_suffix)] = ap.mean().item()
    for tidx, thr in enumerate(thresholds):
        if thr not in to_report:
            continue
        metrics[PRINT_FORMAT.format(metric_uuid, f"@ IoU={thr:.2f}")] = ap[tidx].item()
    return metrics


# ----------------------------------------------------------------------------------------------------------------
# metrics/temporal_metrics.py
# ----------------------------------------------------------------------------------------------------------------

class TemporalDetection:
    metric_uuid: str = "Temporal AP"
    tiou_thresholds: np.ndarray = np.array([0.25, 0.5, 0.75, 0.95])
    tious_to_report: List[float] = [0.25]

    def __init__(self, ground_truth: List[ResponseTrack], prediction: List[List[ResponseTrack]],
                 ignore_iou_averaging: bool = False):
        self.ground_truth = pd.DataFrame({
            "video-id": list(range(len(ground_truth))),
            "t-start": [gt.temporal_extent[0] for gt in ground_truth],
            "t-end": [gt.temporal_extent[1] for gt in ground_truth],
        })
        video_lst, t_start_lst, t_end_lst, score_lst = [], [], [], []
        for i, preds in enumerate(prediction):
            for pred in preds:
                assert pred.has_score()
                video_lst.append(i)
                t_start_lst.append(pred.temporal_extent[0])
                t_end_lst.append(pred.temporal_extent[1])
                score_lst.append(pred.score)
        self.prediction = pd.DataFrame(
            {"video-id": video_lst, "t-start": t_start_lst, "t-end": t_end_lst, "score": score_lst})
        self.ignore_iou_averaging = ignore_iou_averaging

    def get_metrics(self) -> Dict[str, float]:
        def tiou(this_pred, this_gt):
            return segment_iou(this_pred[["t-start", "t-end"]].values, this_gt[["t-start", "t-end"]].values)

        self.ap = _greedy_ap(self.ground_truth, self.prediction, self.tiou_thresholds, tiou)
        return _ap_metrics(self.metric_uuid, self.tiou_thresholds, self.tious_to_report, self.ap,
                           self.ignore_iou_averaging)


# ----------------------------------------------------------------------------------------------------------------
# metrics/spatio_temporal_metrics.py
# ----------------------------------------------------------------------------------------------------------------

class SpatioTemporalDetection:
    metric_uuid: str = "SpatioTemporal AP"
    iou_thresholds: np.ndarray = np.array([0.25, 0.5, 0.75, 0.95])
    ious_to_report: List[float] = [0.25]

    def __init__(self, ground_truth: List[ResponseTrack], prediction: List[List[ResponseTrack]],
                 ignore_iou_averaging: bool = False):
        self.ground_truth = _import_track_ground_truth(ground_truth)
        self.prediction = _import_track_prediction(prediction)
        self.ignore_iou_averaging = ignore_iou_averaging

    def get_metrics(self) -> Dict[str, float]:
        def stiou(this_pred, this_gt):
            return spatio_temporal_iou(this_pred["response_track"], this_gt["response_track"].values)

        self.ap = _greedy_ap(self.ground_truth, self.prediction, self.iou_thresholds, stiou)
        return _ap_metrics(self.metric_uuid, self.iou_thresholds, self.ious_to_report, self.ap,
                           self.ignore_iou_averaging)


# ----------------------------------------------------------------------------------------------------------------
# metrics/success_metrics.py and metrics/tracking_metrics.py
# ----------------------------------------------------------------------------------------------------------------

def _sorted_by_score(prediction: pd.DataFrame) -> pd.DataFrame:
    sort_idx = prediction["score"].values.argsort()[::-1]
    return prediction.loc[sort_idx].reset_index(drop=True)


def _pick(prediction_gbvn, this_gt, st_iou: np.ndarray, mode: str) -> list[int]:
    """Per threshold, the prediction matched to a ground truth: max ST-IoU or max score in its video."""
    prediction_videoid = prediction_gbvn.get_group(this_gt["video-id"])
    pred_idxs = prediction_videoid.index.tolist()
    picks = []
    for tidx in range(st_iou.shape[0]):
        if mode == "take_max_stiou":
            max_idx = st_iou[tidx, pred_idxs].argmax().item()
        elif mode == "take_max_score":
            max_idx = prediction_videoid["score"].values.argmax().item()
        picks.append(pred_idxs[max_idx])
    return picks


def compute_success(ground_truth: pd.DataFrame, prediction: pd.DataFrame, iou_thresholds: Sequence[float],
                    mode: str = "take_max_stiou") -> np.ndarray:
    """Success %: share of ground truths whose matched prediction has ST-IoU >= threshold."""
    assert mode in ["take_max_stiou", "take_max_score"]
    success = np.zeros(len(iou_thresholds))
    if prediction.empty:
        return {"Success": success}

    prediction = _sorted_by_score(prediction)
    st_iou = np.zeros((len(iou_thresholds), len(prediction)))
    track_success = np.zeros((len(iou_thresholds), len(prediction)))
    ground_truth_gbvn = ground_truth.groupby("video-id")

    for idx, this_pred in prediction.iterrows():
        try:
            ground_truth_videoid = ground_truth_gbvn.get_group(this_pred["video-id"])
        except Exception:
            continue  # Ignore false positives
        this_gt = ground_truth_videoid.reset_index()
        # Assuming that there is only 1 ground-truth per video
        stiou_arr = spatio_temporal_iou(this_pred["response_track"], this_gt["response_track"].values)[0]
        for tidx, iou_thr in enumerate(iou_thresholds):
            if stiou_arr >= iou_thr:
                track_success[tidx, idx] = 1
            st_iou[tidx, idx] = stiou_arr

    final_track_success = [[] for _ in iou_thresholds]
    prediction_gbvn = prediction.groupby("video-id")
    for _, this_gt in ground_truth.iterrows():
        for tidx, max_idx in enumerate(_pick(prediction_gbvn, this_gt, st_iou, mode)):
            final_track_success[tidx].append(track_success[tidx, max_idx])

    for tidx, _thr in enumerate(iou_thresholds):
        success[tidx] = np.mean(np.array(final_track_success[tidx])) * 100.0
    return success


class SuccessMetrics:
    metric_uuid: str = "Success"
    iou_thresholds: np.ndarray = np.array([0.05, 0.1, 0.2])
    ious_to_report: List[float] = [0.05]

    def __init__(self, ground_truth: List[ResponseTrack], prediction: List[List[ResponseTrack]],
                 mode: str = "take_max_score", ignore_iou_averaging: bool = False):
        self.ground_truth = _import_track_ground_truth(ground_truth)
        self.prediction = _import_track_prediction(prediction)
        assert mode in ["take_max_stiou", "take_max_score"]
        self.mode = mode
        self.suffix = "(max iou)" if mode == "take_max_stiou" else "(max scr)"
        self.ignore_iou_averaging = ignore_iou_averaging

    def get_metrics(self) -> Dict[str, float]:
        self.success = compute_success(self.ground_truth, self.prediction, self.iou_thresholds, mode=self.mode)
        metric_name = "{} {}".format(self.metric_uuid, self.suffix)
        return _ap_metrics(metric_name, self.iou_thresholds, self.ious_to_report, self.success,
                           self.ignore_iou_averaging)


def compute_tracking_metrics(ground_truth: pd.DataFrame, prediction: pd.DataFrame, iou_thresholds: Sequence[float],
                             mode: str = "take_max_stiou", zero_union_guard: bool = False) -> Dict[str, np.ndarray]:
    """% of ground-truth frames recovered (per-frame IoU >= threshold) by the matched predictions."""
    assert mode in ["take_max_stiou", "take_max_score"]
    robustness = np.zeros(len(iou_thresholds))
    if prediction.empty:
        return {"% recovery": robustness}

    prediction = _sorted_by_score(prediction)
    shape = (len(iou_thresholds), len(prediction))
    st_iou, track_acc_count, track_total_count = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    ground_truth_gbvn = ground_truth.groupby("video-id")

    for idx, this_pred in prediction.iterrows():
        try:
            ground_truth_videoid = ground_truth_gbvn.get_group(this_pred["video-id"])
        except Exception:
            continue  # Ignore false positives
        this_gt = ground_truth_videoid.reset_index()
        # Assuming that there is only 1 ground-truth per video
        stiou_arr = spatio_temporal_iou(this_pred["response_track"], this_gt["response_track"].values)[0]
        stiou_matches = spatio_temporal_iou_matches(
            this_pred["response_track"], this_gt["response_track"].values, zero_union_guard)[0]
        for tidx, iou_thr in enumerate(iou_thresholds):
            stiou_values = np.array(list(stiou_matches.values()))
            st_iou[tidx, idx] = stiou_arr
            track_acc_count[tidx, idx] = np.count_nonzero(stiou_values >= iou_thr)
            track_total_count[tidx, idx] = this_gt["response_track"].values[0].length

    final_acc = [[] for _ in iou_thresholds]
    final_total = [[] for _ in iou_thresholds]
    prediction_gbvn = prediction.groupby("video-id")
    for _, this_gt in ground_truth.iterrows():
        for tidx, max_idx in enumerate(_pick(prediction_gbvn, this_gt, st_iou, mode)):
            final_acc[tidx].append(track_acc_count[tidx, max_idx])
            final_total[tidx].append(track_total_count[tidx, max_idx])

    for tidx, _thr in enumerate(iou_thresholds):
        acc, total = np.array(final_acc[tidx]), np.array(final_total[tidx])
        if total.sum() > 0:
            robustness[tidx] = 100.0 * acc.sum() / (total.sum())
    return {"% recovery": robustness}


class TrackingMetrics:
    metric_uuid: str = "Tracking"
    iou_thresholds: np.ndarray = np.array([0.5, 0.75, 0.95])
    ious_to_report: List[float] = [0.5]

    def __init__(self, ground_truth: List[ResponseTrack], prediction: List[List[ResponseTrack]],
                 mode: str = "take_max_score", ignore_iou_averaging: bool = False, zero_union_guard: bool = False):
        self.ground_truth = _import_track_ground_truth(ground_truth)
        self.prediction = _import_track_prediction(prediction)
        assert mode in ["take_max_stiou", "take_max_score"]
        self.mode = mode
        self.suffix = "(max iou)" if mode == "take_max_stiou" else "(max scr)"
        self.ignore_iou_averaging = ignore_iou_averaging
        self.zero_union_guard = zero_union_guard

    def get_metrics(self) -> Dict[str, float]:
        self.tracking_metrics = compute_tracking_metrics(
            self.ground_truth, self.prediction, self.iou_thresholds, mode=self.mode,
            zero_union_guard=self.zero_union_guard)
        metrics = OrderedDict()
        for k, v in self.tracking_metrics.items():
            metric_name = "{} {} {}".format(self.metric_uuid, k, self.suffix)
            metrics.update(_ap_metrics(metric_name, self.iou_thresholds, self.ious_to_report, v,
                                       self.ignore_iou_averaging))
        return metrics


# ----------------------------------------------------------------------------------------------------------------
# metrics/metrics.py
# ----------------------------------------------------------------------------------------------------------------

def compute_visual_query_metrics(
    predictions: List[List[ResponseTrack]],
    ground_truth: List[ResponseTrack],
    visual_crop_boxes: List[BBox],
    area_ranges: Dict[str, List[float]] = None,
    vc_rt_pairings: Dict[str, Tuple[str, str]] = None,
    zero_union_guard: bool = False,
) -> Dict[str, Dict[str, float]]:
    """Official metrics per (visual-crop area, response-track area) bucket.

    `predictions[i]` is the list of predicted tracks of query i, `ground_truth[i]` its ground-truth track and
    `visual_crop_boxes[i]` its visual crop. Buckets without a query are left out.
    """
    if area_ranges is None:
        area_ranges = {"all": [0 ** 2, 1e5 ** 2], "medium": [32 ** 2, 96 ** 2], "large": [96 ** 2, 1e5 ** 2]}
    if vc_rt_pairings is None:
        vc_rt_pairings = {"all": ("all", "all")}
    metric_fns = [
        lambda gt, pred: TemporalDetection(gt, pred).get_metrics(),
        lambda gt, pred: SpatioTemporalDetection(gt, pred).get_metrics(),
        lambda gt, pred: TrackingMetrics(gt, pred, ignore_iou_averaging=True,
                                         zero_union_guard=zero_union_guard).get_metrics(),
        lambda gt, pred: SuccessMetrics(gt, pred, ignore_iou_averaging=True).get_metrics(),
    ]

    vc_areas = np.array([abs(b.x2 - b.x1) * abs(b.y2 - b.y1) for b in visual_crop_boxes])
    rt_areas = np.array([
        np.array([abs(b.x2 - b.x1) * abs(b.y2 - b.y1) for b in rt.bboxes]).max().item() for rt in ground_truth])

    pair_metrics = OrderedDict()
    for pair_name, (vc_cat, rt_cat) in vc_rt_pairings.items():
        vc_range = area_ranges[vc_cat]
        rt_range = area_ranges[rt_cat]
        mask = ((vc_areas >= vc_range[0]) & (vc_areas < vc_range[1])
                & (rt_areas >= rt_range[0]) & (rt_areas < rt_range[1]))
        if np.count_nonzero(mask) == 0:
            continue
        pred_rt = [predictions[i] for i, cond in enumerate(mask) if cond]
        gt_rt = [ground_truth[i] for i, cond in enumerate(mask) if cond]
        metrics = OrderedDict()
        for metric_fn in metric_fns:
            metrics.update(metric_fn(gt_rt, pred_rt))
        pair_metrics[pair_name] = metrics

    return pair_metrics
