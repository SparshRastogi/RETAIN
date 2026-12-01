"""Write the memory of each clip from its cached region tokens and record the read of every query (no tracking).

    python scripts/build_memory.py --split val [--clips <uid> ...] [--device cuda] [--out reads.jsonl]

Per query: the retrieved candidates (slot, last write, read cosine, observation start, writes), the M re-ranked
candidates and their track plans; per clip the written frames, tokens and slots in use. The memory is written on
`--device`; the paper's memory was written on an A100 GPU, and a decision at a cosine close to theta can differ on
other hardware.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import _cli
from retain.answer import Read, load_heads
from retain.online import Components, FrameStore, RetainStream, replay_clip
from retain.regions.cache import read_clip_regions, read_query_cues
from retain.types import Query, TrackPlan


def _plan(plan: Optional[TrackPlan]) -> Optional[dict]:
    if plan is None:
        return None
    return {"candidate": plan.candidate, "key": plan.key, "moment": plan.moment, "closed": plan.closed,
            "lo": plan.lo, "hi": plan.hi, "start": plan.start, "row": plan.token_row, "start_cos": plan.start_cos}


def read_row(query: Query, read: Optional[Read]) -> dict:
    row = {"id": query.qid, "clip_uid": query.clip_uid, "query_frame": query.query_frame}
    if read is None:
        return {**row, "n_read": 0, "candidates": [], "order": [], "plans": []}
    cands = [{"index": c.index, "slot": c.slot, "frame": c.frame, "cos": c.score, "t_last": c.t_last,
              "start": c.observation.start_frame, "n_writes": c.observation.n_writes} for c in read.candidates]
    return {**row, "n_read": read.read_count, "candidates": cands, "order": list(read.top),
            "plans": [_plan(p) for p in read.plans]}


def main() -> int:
    p = _cli.parser(__doc__.splitlines()[0])
    _cli.add_split(p)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, default=None, help="reads file (default: <outputs>/<split>/reads.jsonl)")
    args = p.parse_args()
    cfg, paths = _cli.setup(args)
    regions_root = _cli.split_location(paths, "cache", "regions", args.split)
    cues = read_query_cues(_cli.split_location(paths, "cache", "queries", args.split))
    items, _ = _cli.queries(paths, args.split, args.clips)
    components = Components(heads=load_heads(cfg, paths))
    rows, stats = [], []
    for uid, clip_queries in _cli.by_clip(items).items():
        regions = read_clip_regions(regions_root / uid)
        stream = RetainStream(cfg, paths, args.device, components=components,
                              frames=FrameStore(cfg.buffer_frames, present=()))
        reads = replay_clip(stream, regions, clip_queries, lambda q: stream.candidates(q, cues[q.qid]))
        rows += [read_row(q, reads[q.qid]) for q in clip_queries]
        stats.append({"clip_uid": uid, "frames": regions.num_frames, "tokens": int(regions.tokens.shape[0]),
                      "slots_used": stream.memory.slots_used()})
    out = args.out or paths.require("outputs") / args.split / "reads.jsonl"
    _cli.write_jsonl(out, rows)
    _cli.write_jsonl(out.with_name(out.stem + "_clips.jsonl"), stats)
    print(f"{len(rows)} queries of {len(stats)} clips -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
