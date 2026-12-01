"""Train / held-out split of the training clips, grouped by video (spec data_eval 2b, pitfall 14).

The clips are the training clips with at least one query; whole videos are held out, so no video is in both parts,
and the result does not depend on the order of the annotation file.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Mapping

from retain.config import SplitConfig
from retain.types import Split

SPLIT_VERSION = 1


def _video_key(seed: int, video_uid: str) -> tuple[str, str]:
    return hashlib.sha1(f"{seed}:{video_uid}".encode()).hexdigest(), video_uid


def holdout_split(clip_videos: Mapping[str, str], cfg: SplitConfig) -> Split:
    """Hold out whole videos until the held-out clip count reaches ceil(fraction * n_clips).

    `clip_videos` maps each training clip that has at least one query to its video. Videos are ordered by
    `(sha1(f"{seed}:{video_uid}").hexdigest(), video_uid)`; the stop rule is checked before adding each video.
    """
    if not clip_videos:
        raise ValueError("no clips to split")
    videos: dict[str, list[str]] = {}
    for clip in sorted(clip_videos):
        videos.setdefault(clip_videos[clip], []).append(clip)
    order = sorted(videos, key=lambda v: _video_key(cfg.seed, v))
    want = math.ceil(cfg.holdout_fraction * len(clip_videos))
    held: list[str] = []
    count = 0
    for video in order:
        if count >= want:
            break
        held.append(video)
        count += len(videos[video])
    held_set = set(held)
    holdout = sorted(c for v in held for c in videos[v])
    train = sorted(c for v, cs in videos.items() if v not in held_set for c in cs)
    return Split(train_clips=tuple(train), holdout_clips=tuple(holdout), holdout_videos=tuple(sorted(held)),
                 fraction=cfg.holdout_fraction, seed=cfg.seed)


def save_split(split: Split, path: str | Path) -> None:
    """Write a split file (JSON)."""
    record = {"version": SPLIT_VERSION, "group": "video_uid", "seed": split.seed, "fraction": split.fraction,
              "holdout": {"videos": list(split.holdout_videos), "clips": list(split.holdout_clips)},
              "train": {"clips": list(split.train_clips)}}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")


def load_split(path: str | Path) -> Split:
    """Read a split file and check that the parts are disjoint."""
    record = json.loads(Path(path).read_text())
    if record.get("version") != SPLIT_VERSION or record.get("group") != "video_uid":
        raise ValueError(f"{path}: not a version-{SPLIT_VERSION} split file")
    train, holdout = record["train"]["clips"], record["holdout"]["clips"]
    videos = record["holdout"]["videos"]
    for name, items in (("train clips", train), ("holdout clips", holdout), ("holdout videos", videos)):
        if len(set(items)) != len(items) or list(items) != sorted(items):
            raise ValueError(f"{path}: {name} are not unique and sorted")
    overlap = sorted(set(train) & set(holdout))
    if overlap:
        raise ValueError(f"{path}: {len(overlap)} clips are in both parts, e.g. {overlap[:3]}")
    return Split(train_clips=tuple(train), holdout_clips=tuple(holdout), holdout_videos=tuple(videos),
                 fraction=float(record["fraction"]), seed=int(record["seed"]))
