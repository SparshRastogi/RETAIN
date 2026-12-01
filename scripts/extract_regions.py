"""Extract the region-token cache and the query cues of a split from its frame tree (GPU).

    python scripts/extract_regions.py --split val [--clips <uid> ...] [--device cuda]

Writes `cache.regions_<split>/<clip_uid>/` (region tokens of the write frames) and `cache.queries_<split>/`
(`cues.npz`, `index.json`). Clips whose cache is complete are skipped unless --overwrite is given.
"""

from __future__ import annotations

import dataclasses
import math
import sys
from pathlib import Path

import numpy as np
import torch

import _cli
from retain.config import RegionsConfig, RetainConfig
from retain.data.frames import frame_path, list_frames, read_frame, read_frames_gpu, timestamps, write_frames
from retain.regions.cache import is_complete, write_clip_regions, write_query_cues
from retain.regions.query import cue_order, query_cue
from retain.regions.ren import RegionEncoder, load_region_backbone, propose_regions
from retain.regions.tokens import FeatureEncoder, encode_tokens
from retain.types import ClipRegions, Query, RegionLayout


def _read(root: Path, uid: str, frames: list[int]) -> torch.Tensor:
    """Frames for the REN regions (CPU decode)."""
    return torch.from_numpy(np.stack([read_frame(frame_path(root, uid, f)) for f in frames]))


def _read_features(root: Path, uid: str, frames: list[int], device: str) -> torch.Tensor:
    """Frames for the DINOv3 tokens and cues: GPU decode on CUDA, as in the paper (see `read_frames_gpu`)."""
    if str(device).startswith("cuda"):
        return read_frames_gpu([frame_path(root, uid, f) for f in frames], device)
    return _read(root, uid, frames)


def clip_layouts(root: Path, uid: str, frames: list[int], models: dict, cfg: RetainConfig) -> dict:
    """Regions of every write frame, proposed per sampling phase in chunks aligned with both batch sizes."""
    rc, period = cfg.regions, cfg.frames.write_period
    chunk = math.lcm(rc.backbone_batch, rc.region_batch)
    out: dict[int, RegionLayout] = {}
    for phase in sorted({f % period for f in frames}):
        part = [f for f in frames if f % period == phase]
        for i in range(0, len(part), chunk):
            got = propose_regions(_read(root, uid, part[i:i + chunk]), models["backbone"], models["encoder"], rc)
            out.update(zip(part[i:i + chunk], got))
    return out


def clip_regions(root: Path, uid: str, models: dict, cfg: RetainConfig) -> ClipRegions:
    frames = write_frames(list_frames(root, uid), cfg.frames)
    layouts = clip_layouts(root, uid, frames, models, cfg)
    counts = [len(layouts[f].points) for f in frames]
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    labels = np.stack([layouts[f].labels for f in frames])
    step = cfg.regions.feature_batch
    tokens = [encode_tokens(_read_features(root, uid, frames[i:i + step], models["device"]), labels[i:i + step],
                            offsets[i:i + step + 1], models["features"], cfg.regions)
              for i in range(0, len(frames), step)]
    first = read_frame(frame_path(root, uid, frames[0]))
    return ClipRegions(clip_uid=uid, frame_numbers=np.asarray(frames, np.int64),
                       timestamps_sec=timestamps(frames, cfg.frames), tokens=np.concatenate(tokens),
                       points=np.concatenate([layouts[f].points for f in frames]),
                       sizes=np.concatenate([layouts[f].sizes for f in frames]), offsets=offsets, labels=labels,
                       image_hw=(int(first.shape[0]), int(first.shape[1])),
                       meta={"config": dataclasses.asdict(cfg.regions)})


def query_cues(root: Path, items: list[Query], features: FeatureEncoder, cfg: RegionsConfig, device: str) -> list:
    """Cues in `cue_order`, one feature pass per (clip, crop frame)."""
    by_id = {q.qid: q for q in items}
    cues, cached = [], (None, None)
    for qid in cue_order(items):
        q = by_id[qid]
        key = (q.clip_uid, q.visual_crop.frame_number)
        if cached[0] != key:
            cached = (key, features(_read_features(root, key[0], [key[1]], device))[0])
        cues.append(query_cue(cached[1], q, cfg))
    return cues


def main() -> int:
    p = _cli.parser(__doc__.splitlines()[0])
    _cli.add_split(p)
    p.add_argument("--device", default="cuda")
    p.add_argument("--overwrite", action="store_true", help="re-extract clips whose cache is complete")
    p.add_argument("--no-cues", action="store_true", help="skip the query cues")
    args = p.parse_args()
    cfg, paths = _cli.setup(args)
    frames_root = _cli.split_location(paths, "data", "frames", args.split)
    out_root = _cli.split_location(paths, "cache", "regions", args.split)
    items, _ = _cli.queries(paths, args.split, args.clips)
    models = {"device": args.device, "backbone": load_region_backbone(paths.weights.region_backbone, args.device),
              "encoder": RegionEncoder.from_checkpoint(paths.require("weights.region_encoder"), cfg.regions,
                                                       args.device),
              "features": FeatureEncoder.load(paths.weights.feature_encoder, cfg.regions, args.device)}
    for n, uid in enumerate(_cli.by_clip(items)):
        if is_complete(out_root / uid) and not args.overwrite:
            continue
        write_clip_regions(out_root / uid, clip_regions(frames_root, uid, models, cfg))
        print(f"[{n + 1}] {uid}", flush=True)
    if not args.no_cues:
        cues = query_cues(frames_root, items, models["features"], cfg.regions, args.device)
        index = {q.qid: {"clip_uid": q.clip_uid, "annotation_index": q.annotation_index,
                         "query_set_key": q.query_set_key, "query_frame": q.query_frame,
                         "visual_crop": dataclasses.asdict(q.visual_crop)} for q in items}
        write_query_cues(_cli.split_location(paths, "cache", "queries", args.split), cues, index)
    return 0


if __name__ == "__main__":
    sys.exit(main())
