"""Answer the queries of a split from the cached region tokens and write the prediction file.

    python scripts/answer_queries.py --split val [--clips <uid> ...] [--tracks live|stored] [--crops live|stored]

Tracking is live (SAM 3 on the frame tree, GPU) or read from a stored track run (`--tracks-dir`, default
`cache.tracks_<split>`). Crop features are encoded live (DINOv2 on the frame tree) or read from crop caches
(`<dir>/clips/<clip_uid>.npz`): `--verify-crops` holds the crops of the M re-ranked candidates, `--refine-crops` the
crops of the answers (both default to `cache.crops_<split>`).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Optional

import numpy as np

import _cli
from retain.answer import StoredCrops, StoredTracks
from retain.config import RetainConfig
from retain.data.frames import frame_path, list_frames, read_frame
from retain.eval.report import write_predictions
from retain.online import FrameStore, RetainStream, answer_clip, load_components
from retain.regions.cache import read_clip_regions, read_query_cues
from retain.track.stored import load_track_records
from retain.types import Query


def _frames(root: Optional[Path], uid: str, cfg: RetainConfig
            ) -> tuple[FrameStore, Optional[Callable[[Query], np.ndarray]]]:
    """Frame store reading the clip's frame tree (none needed when tracks and crops are stored)."""
    if root is None:
        return FrameStore(cfg.buffer_frames, present=()), None
    def read(frame: int) -> np.ndarray:
        return read_frame(frame_path(root, uid, frame))

    store = FrameStore(cfg.buffer_frames, past=read, present=list_frames(root, uid))
    return store, lambda q: read(q.visual_crop.frame_number)


def _crop_sources(args, uid: str) -> dict:
    if args.crops == "live":
        return {}
    verify_dir, refine_dir = Path(args.verify_crops), Path(args.refine_crops)
    verify = StoredCrops.load(verify_dir / "clips" / f"{uid}.npz", strict=True)
    if refine_dir == verify_dir:
        return {"verify_crops": verify, "refine_crops": verify}
    return {"verify_crops": verify, "refine_crops": StoredCrops.load(refine_dir / "clips" / f"{uid}.npz",
                                                                     strict=False)}


def _read_row(query: Query, answer) -> dict:
    if answer is None:
        return {"id": query.qid, "answered": False}
    return {"id": query.qid, "answered": True, "order": list(answer.order), "chosen": answer.chosen,
            "score": answer.response.score}


def main() -> int:
    p = _cli.parser(__doc__.splitlines()[0])
    _cli.add_split(p)
    p.add_argument("--device", default="cuda")
    p.add_argument("--tracks", choices=("live", "stored"), default="live")
    p.add_argument("--tracks-dir", type=Path, default=None)
    p.add_argument("--crops", choices=("live", "stored"), default="live")
    p.add_argument("--verify-crops", type=Path, default=None)
    p.add_argument("--refine-crops", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None,
                   help="prediction file (default: <outputs>/<split>/predictions.jsonl.gz)")
    args = p.parse_args()
    cfg, paths = _cli.setup(args)
    if args.crops == "stored":
        default = _cli.split_location(paths, "cache", "crops", args.split)
        args.verify_crops, args.refine_crops = args.verify_crops or default, args.refine_crops or default
    tracks_dir = args.tracks_dir or (_cli.split_location(paths, "cache", "tracks", args.split)
                                     if args.tracks == "stored" else None)
    live = args.tracks == "live" or args.crops == "live"
    frames_root = _cli.split_location(paths, "data", "frames", args.split) if live else None
    regions_root = _cli.split_location(paths, "cache", "regions", args.split)
    cues = read_query_cues(_cli.split_location(paths, "cache", "queries", args.split))
    items, universe = _cli.queries(paths, args.split, args.clips)
    components = load_components(cfg, paths, args.device, regions=False, tracker=args.tracks == "live",
                                 crops=args.crops == "live")
    responses, rows = {}, []
    for n, (uid, clip_queries) in enumerate(_cli.by_clip(items).items()):
        frames, crop_frame = _frames(frames_root, uid, cfg)
        tracks = StoredTracks(load_track_records(tracks_dir, uid)) if args.tracks == "stored" else None
        stream = RetainStream(cfg, paths, args.device, components=components, frames=frames, tracks=tracks,
                              **_crop_sources(args, uid))
        answers = answer_clip(stream, read_clip_regions(regions_root / uid), clip_queries, cues, crop_frame)
        responses.update({qid: a.response for qid, a in answers.items() if a is not None})
        rows += [_read_row(q, answers[q.qid]) for q in clip_queries]
        print(f"[{n + 1}] {uid}: {len(clip_queries)} queries", flush=True)
    out = args.out or paths.require("outputs") / args.split / "predictions.jsonl.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_predictions(out, [responses.get(g.qid) for g in universe], [g.qid for g in universe],
                      frozenset(responses))
    _cli.write_jsonl(out.with_name("answers.jsonl"), rows)
    print(f"{len(responses)} of {len(universe)} universe queries answered -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
