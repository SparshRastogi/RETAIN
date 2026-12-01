"""Ego4D VQ2D annotations: the official query universe and the answerable queries (spec data_eval 2a, 3).

One validity rule: a query set belongs to the universe iff its `is_valid` is true (a missing key counts as invalid).
The universe includes the queries of the one clip whose `clip_uid` is null (3 on val): they have no video, so no
method can answer them, but they count in the denominator of the official metrics (4,507 on val).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional

from retain.types import GroundTruth, Query, VisualCrop

NULL_CLIP = "null-clip"

_CROP_KEYS = ("frame_number", "x", "y", "width", "height", "original_width", "original_height")


def load_annotations(path: str | Path) -> dict[str, Any]:
    """Read a `vq_<split>.json` annotation file."""
    with open(path) as fh:
        annotations = json.load(fh)
    if not isinstance(annotations, dict) or not isinstance(annotations.get("videos"), list):
        raise ValueError(f"{path}: not a VQ2D annotation file (no 'videos' list)")
    return annotations


def query_id(clip_uid: Optional[str], video_uid: str, annotation_index: int, query_set_key: str) -> str:
    """`"<clip_uid>:<ai>:<key>"`, or `"null-clip:<video_uid>:<ai>:<key>"` when the clip uid is missing."""
    if clip_uid:
        return f"{clip_uid}:{int(annotation_index)}:{query_set_key}"
    return f"{NULL_CLIP}:{video_uid}:{int(annotation_index)}:{query_set_key}"


def _is_valid(query_set: Mapping[str, Any], where: str) -> bool:
    flag = query_set.get("is_valid", False)
    if not isinstance(flag, bool):
        raise ValueError(f"{where}: is_valid must be a boolean, got {flag!r}")
    return flag


def _valid_sets(annotations: Mapping[str, Any]) -> Iterator[tuple[str, Optional[str], int, str, Mapping[str, Any]]]:
    """(video_uid, clip_uid, annotation index, query set key, query set) of every valid set, in file order."""
    for video in annotations["videos"]:
        video_uid = str(video["video_uid"])
        for clip in video.get("clips") or []:
            clip_uid = clip.get("clip_uid") or None
            for ai, annotation in enumerate(clip.get("annotations") or []):
                for key, query_set in (annotation.get("query_sets") or {}).items():
                    if _is_valid(query_set, query_id(clip_uid, video_uid, ai, str(key))):
                        yield video_uid, clip_uid, ai, str(key), query_set


def _gt_box(box: Mapping[str, Any]) -> tuple[int, float, float, float, float]:
    x, y = float(box["x"]), float(box["y"])
    return int(box["frame_number"]), x, y, x + float(box["width"]), y + float(box["height"])


def _ground_truth(qid: str, clip_uid: Optional[str], video_uid: str, query_set: Mapping[str, Any]) -> GroundTruth:
    boxes = sorted((_gt_box(b) for b in query_set.get("response_track") or []), key=lambda b: b[0])
    if not boxes:
        raise ValueError(f"{qid}: valid query without a response track")
    if [b[0] for b in boxes] != list(range(boxes[0][0], boxes[-1][0] + 1)):
        raise ValueError(f"{qid}: ground-truth response track is not contiguous")
    return GroundTruth(qid=qid, clip_uid=clip_uid, video_uid=video_uid, boxes=tuple(boxes))


def _universe_items(annotations: Mapping[str, Any]) -> Iterator[tuple[GroundTruth, int, str, Mapping[str, Any]]]:
    seen: set[str] = set()
    for video_uid, clip_uid, ai, key, query_set in _valid_sets(annotations):
        qid = query_id(clip_uid, video_uid, ai, key)
        if qid in seen:
            raise ValueError(f"duplicate query id {qid}")
        seen.add(qid)
        yield _ground_truth(qid, clip_uid, video_uid, query_set), ai, key, query_set


def query_universe(annotations: Mapping[str, Any]) -> list[GroundTruth]:
    """Every query set with `is_valid` literally true, in file order (videos, clips, annotations, query sets).

    Includes the null-clip queries (the denominator of the official metrics). Fails on an empty or
    non-contiguous ground truth and on duplicate ids.
    """
    return [gt for gt, _, _, _ in _universe_items(annotations)]


def _visual_crop(crop: Mapping[str, Any]) -> VisualCrop:
    missing = [k for k in _CROP_KEYS if k not in crop]
    if missing:
        raise ValueError(f"visual crop without {missing}")
    return VisualCrop(frame_number=int(crop["frame_number"]), x=float(crop["x"]), y=float(crop["y"]),
                      width=float(crop["width"]), height=float(crop["height"]),
                      original_width=int(crop["original_width"]), original_height=int(crop["original_height"]))


def _first_box_wh(query_set: Mapping[str, Any]) -> tuple[int, int]:
    """(original_width, original_height) of the first ground-truth box by frame: the annotation pixel frame."""
    first = min(query_set["response_track"], key=lambda b: int(b["frame_number"]))
    return int(first["original_width"]), int(first["original_height"])


def answerable_queries(annotations: Mapping[str, Any]) -> list[Query]:
    """The universe queries that have a clip uid, a query frame and a visual crop, in universe order."""
    out = []
    for gt, ai, key, query_set in _universe_items(annotations):
        if gt.clip_uid is None or "query_frame" not in query_set or not query_set.get("visual_crop"):
            continue
        out.append(Query(qid=gt.qid, clip_uid=gt.clip_uid, video_uid=gt.video_uid, annotation_index=ai,
                         query_set_key=key, query_frame=int(query_set["query_frame"]),
                         visual_crop=_visual_crop(query_set["visual_crop"]),
                         object_title=str(query_set.get("object_title") or ""),
                         image_wh=_first_box_wh(query_set)))
    return out


def clip_videos(annotations: Mapping[str, Any]) -> dict[str, str]:
    """clip_uid -> owning video_uid (clips without a uid are left out)."""
    owner: dict[str, str] = {}
    for video in annotations["videos"]:
        video_uid = str(video["video_uid"])
        for clip in video.get("clips") or []:
            clip_uid = clip.get("clip_uid")
            if not clip_uid:
                continue
            if owner.setdefault(str(clip_uid), video_uid) != video_uid:
                raise ValueError(f"clip {clip_uid} is listed under videos {owner[str(clip_uid)]} and {video_uid}")
    return owner
