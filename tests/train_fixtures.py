"""Tiny synthetic region caches and query cues for the training tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from retain.config import RetainConfig, config_from_dict
from retain.regions.cache import write_clip_regions, write_query_cues
from retain.types import ClipRegions, GroundTruth, QueryCue

DIM = 8


def small_config(**train) -> RetainConfig:
    return config_from_dict({"memory": {"num_slots": 16, "theta": 0.9}, "read": {"num_candidates": 4},
                             "train": train})


def directions(seed: int, n: int, dim: int = DIM) -> np.ndarray:
    x = np.random.default_rng(seed).standard_normal((n, dim))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def make_clip(uid: str, objects: list[list[int]], frames: list[int], seed: int = 0) -> ClipRegions:
    """A clip whose frame t shows the objects objects[t] (rows of `directions(seed, ...)`, slightly perturbed)."""
    dirs = directions(seed, 1 + max(o for objs in objects for o in objs))
    rng = np.random.default_rng(seed + 1)
    rows, offsets = [], [0]
    for objs in objects:
        for o in objs:
            rows.append(dirs[o] + 0.01 * rng.standard_normal(DIM))
        offsets.append(len(rows))
    tokens = np.asarray(rows, dtype=np.float16).reshape(-1, DIM)
    n = len(tokens)
    f = np.asarray(frames, np.int64)
    return ClipRegions(clip_uid=uid, frame_numbers=f, timestamps_sec=(f / 5.0).astype(np.float32), tokens=tokens,
                       points=np.full((n, 2), 259, np.int16), sizes=np.full(n, 2, np.int16),
                       offsets=np.asarray(offsets, np.int64), labels=np.full((len(f), 4), -1, np.int16),
                       image_hw=(100, 200))


def crop_record(uid: str, query_frame: int) -> dict:
    return {"clip_uid": uid, "annotation_index": 0, "query_set_key": str(query_frame), "query_frame": query_frame,
            "visual_crop": {"frame_number": query_frame + 10, "x": 1.0, "y": 2.0, "width": 40.0, "height": 20.0,
                            "original_width": 400, "original_height": 200}}


def write_cache(root: Path, clips: list[ClipRegions], queries: list[tuple[str, int, int, tuple[int, int] | None]],
                seed: int = 0) -> tuple[list[Path], Path, dict[str, GroundTruth]]:
    """Write clips and cues; queries = (clip uid, query frame, object index, GT (first, last) or None)."""
    clip_dirs = []
    for clip in clips:
        write_clip_regions(root / "regions" / clip.clip_uid, clip)
        clip_dirs.append(root / "regions" / clip.clip_uid)
    cues, index, gts = [], {}, {}
    for uid, qf, obj, span in queries:
        qid = f"{uid}:0:{qf}"
        cues.append(QueryCue(qid=qid, cue=directions(seed, obj + 1)[obj].astype(np.float32)))
        index[qid] = crop_record(uid, qf)
        if span is not None:
            gts[qid] = GroundTruth(qid=qid, clip_uid=uid, video_uid=f"video-{uid}",
                                   boxes=tuple((f, 0.0, 0.0, 1.0, 1.0) for f in range(span[0], span[1] + 1)))
    write_query_cues(root / "cues", cues, index)
    return clip_dirs, root / "cues", gts
