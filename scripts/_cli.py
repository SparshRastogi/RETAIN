"""Shared command-line options of the scripts: configuration, locations, split and clip selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from retain.config import RetainConfig, load_config
from retain.data.ego4d_vq2d import answerable_queries, load_annotations, query_universe
from retain.paths import Paths, load_paths
from retain.types import GroundTruth, Query

DEFAULT_CONFIG = Path("configs") / "retain_k2048.yaml"
SPLITS = ("train", "val")


def parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="configuration file (default: %(default)s)")
    p.add_argument("--paths", type=Path, default=None,
                   help="paths file (default: $RETAIN_PATHS, else configs/paths.yaml)")
    return p


def add_split(p: argparse.ArgumentParser) -> None:
    p.add_argument("--split", choices=SPLITS, default="val", help="annotation split (default: %(default)s)")
    p.add_argument("--clips", nargs="*", default=None, help="only these clip uids (default: every clip)")


def setup(args: argparse.Namespace) -> tuple[RetainConfig, Paths]:
    return load_config(args.config), load_paths(args.paths)


def split_location(paths: Paths, section: str, name: str, split: str) -> Path:
    """`paths.<section>.<name>_<split>`, e.g. cache.regions_val."""
    return paths.require(f"{section}.{name}_{split}")


def queries(paths: Paths, split: str, clips: Sequence[str] | None = None) -> tuple[list[Query], list[GroundTruth]]:
    """Answerable queries (optionally of some clips only) and the scoring universe of a split."""
    annotations = load_annotations(paths.require("data.annotations") / f"vq_{split}.json")
    answerable = answerable_queries(annotations)
    if clips is not None:
        wanted = set(clips)
        answerable = [q for q in answerable if q.clip_uid in wanted]
    return answerable, query_universe(annotations)


def by_clip(items: Sequence[Query]) -> dict[str, list[Query]]:
    """Queries grouped by clip, clips in sorted order, queries in input order."""
    out: dict[str, list[Query]] = {}
    for q in items:
        out.setdefault(q.clip_uid, []).append(q)
    return dict(sorted(out.items()))


def write_jsonl(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    tmp.replace(path)
