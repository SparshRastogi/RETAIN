"""Train the learned heads of RETAIN and calibrate theta (the recipes of `retain.train`).

    python scripts/train_heads.py split      --out train_holdout.json
    python scripts/train_heads.py calibrate  --reference <region cache of the reference tokens> --out theta.json
    python scripts/train_heads.py rerank     --out reranker.pt [--device cuda]
    python scripts/train_heads.py verifier   --set verifier_train.npz --out verifier.joblib
    python scripts/train_heads.py chooser    --set chooser_train.npz --verifier verifier.joblib --out chooser.joblib
    python scripts/train_heads.py refine     --set refine_train.npz --holdout refine_holdout.npz --out refine_head.pt
    python scripts/train_heads.py confidence --set confidence_train.npz --out confidence.joblib

Training uses the training clips; the held-out clips (`data.split`, made by `split`) select epochs and models. The verifier set is an
npz with `inputs` float32 [rows, d] (crop inputs of all candidates, stacked), `offsets` int64 [n + 1] (candidate i
owns rows offsets[i]:offsets[i + 1]), `labels` [n] and `groups` [n] (video uids). The chooser and confidence sets
are tables saved with `retain.train.data.save_set`; the refinement sets are npz files of per-sample arrays.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import _cli
from retain.config import RetainConfig
from retain.data.ego4d_vq2d import answerable_queries, clip_videos, load_annotations, query_universe
from retain.data.splits import holdout_split, load_split, save_split
from retain.paths import Paths


def _train_clips(paths: Paths, root: Path) -> tuple[list[Path], list[Path]]:
    """Cache directories of the training clips and of the held-out clips."""
    split = load_split(paths.require("data.split"))
    return [root / uid for uid in split.train_clips], [root / uid for uid in split.holdout_clips]


def split(args: argparse.Namespace, cfg: RetainConfig, paths: Paths) -> None:
    """Hold out whole videos of the training clips that have queries."""
    annotations = load_annotations(paths.require("data.annotations") / "vq_train.json")
    owners = clip_videos(annotations)
    clips = sorted({q.clip_uid for q in answerable_queries(annotations)})
    save_split(holdout_split({c: owners[c] for c in clips}, cfg.split), args.out)


def calibrate(args: argparse.Namespace, cfg: RetainConfig, paths: Paths) -> dict:
    """theta whose slot-creation rate matches the reference tokens at the reference theta, on sampled training clips
    written up to their last query frame."""
    from retain.regions.cache import is_complete
    from retain.train.calibrate import add_rate, calibrate_theta, calibration_clips

    c = cfg.train.calibrate
    items, _ = _cli.queries(paths, "train")
    last = {}
    for q in items:
        last[q.clip_uid] = max(last.get(q.clip_uid, 0), int(q.query_frame))
    ours, reference = paths.require("cache.regions_train"), Path(args.reference)
    split = load_split(paths.require("data.split"))
    clips = calibration_clips(sorted(last), split.holdout_clips,
                              lambda uid: is_complete(ours / uid) and is_complete(reference / uid), c)
    kw = {"last_query_frames": {uid: last[uid] for uid in clips}, "memory": cfg.memory, "device": args.device}
    target = add_rate([reference / uid for uid in clips], c.reference_theta, c.num_slots, **kw)
    theta, rates = calibrate_theta([ours / uid for uid in clips], target, c, **kw)
    return {"theta": float(theta), "target_rate": float(target), "clips": clips,
            "rates": [None if np.isnan(r) else float(r) for r in np.asarray(rates)]}


def rerank(args: argparse.Namespace, cfg: RetainConfig, paths: Paths) -> None:
    import torch

    from retain.train.data import build_rerank_set
    from retain.train.rerank import train_reranker

    gt = {g.qid: g for g in query_universe(load_annotations(paths.require("data.annotations") / "vq_train.json"))}
    cues = paths.require("cache.queries_train")
    train, holdout = _train_clips(paths, paths.require("cache.regions_train"))
    sets = [build_rerank_set(dirs, cues, gt, cfg) for dirs in (train, holdout)]
    torch.save(train_reranker(sets[0], sets[1], cfg.train.rerank, args.device), args.out)


def verifier(args: argparse.Namespace, cfg: RetainConfig, paths: Paths) -> None:
    import joblib

    from retain.train.verify import train_verifier

    with np.load(args.set, allow_pickle=False) as data:
        x, offsets, labels, groups = data["inputs"], data["offsets"], data["labels"], data["groups"]
    inputs = [x[offsets[i]:offsets[i + 1]] for i in range(len(offsets) - 1)]
    joblib.dump(train_verifier(inputs, labels, [str(g) for g in groups], cfg.train.verifier), args.out)


def chooser(args: argparse.Namespace, cfg: RetainConfig, paths: Paths) -> None:
    import joblib

    from retain.train.data import load_set
    from retain.train.verify import train_chooser

    bundle = train_chooser(load_set(args.set), cfg.train.chooser)
    joblib.dump({**bundle, "verifier": joblib.load(args.verifier)}, args.out)


def refine(args: argparse.Namespace, cfg: RetainConfig, paths: Paths) -> None:
    import torch

    from retain.train.refine import train_refine_head

    sets = []
    for path in (args.set, args.holdout):
        with np.load(path, allow_pickle=False) as data:
            sets.append({k: data[k] for k in data.files})
    torch.save(train_refine_head(sets[0], sets[1], cfg.train.refine, args.device), args.out)


def confidence(args: argparse.Namespace, cfg: RetainConfig, paths: Paths) -> None:
    import joblib

    from retain.train.confidence import train_confidence
    from retain.train.data import load_set

    joblib.dump(train_confidence(load_set(args.set), cfg.train.confidence, cfg.confidence), args.out)


COMMANDS = {"split": split, "calibrate": calibrate, "rerank": rerank, "verifier": verifier, "chooser": chooser, "refine": refine,
            "confidence": confidence}


def main() -> int:
    p = _cli.parser(__doc__.splitlines()[0])
    p.add_argument("command", choices=sorted(COMMANDS))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--set", type=Path, help="training set (verifier, chooser, refine, confidence)")
    p.add_argument("--holdout", type=Path, help="held-out set (refine)")
    p.add_argument("--verifier", type=Path, help="trained verifier (chooser)")
    p.add_argument("--reference", type=Path, help="region cache of the reference token type (calibrate)")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    needs = {"calibrate": ("reference",), "verifier": ("set",), "chooser": ("set", "verifier"),
             "refine": ("set", "holdout"), "confidence": ("set",)}.get(args.command, ())
    missing = [f"--{n}" for n in needs if getattr(args, n) is None]
    if missing:
        p.error(f"{args.command} needs {' '.join(missing)}")
    cfg, paths = _cli.setup(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = COMMANDS[args.command](args, cfg, paths)
    if result is not None:
        args.out.write_text(json.dumps(result, indent=1))
    print(f"{args.command} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
