"""Reader and writer of the region-token cache and the query cues (spec regions 3)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from retain.types import ClipRegions, QueryCue

COMPLETE_MARKER = "_COMPLETE.json"
META_FILE = "meta.json"
LAYOUT_FILES = ("points", "sizes", "offsets", "labels")
ARRAY_DTYPES = {"tokens": np.float16, "points": np.int16, "sizes": np.int16, "offsets": np.int64,
                "labels": np.int16}
CUES_FILE = "cues.npz"
INDEX_FILE = "index.json"
CUE_KEY = "cue"
# The paper's cue file stores the query vectors under this research key.
PAPER_CUE_KEY = "ren_inbox"
_HASH_BLOCK = 1 << 22


def _write_json(path: Path, value: Any) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(value, indent=1, sort_keys=True))
    tmp.replace(path)


def _check_clip(regions: ClipRegions) -> None:
    """Shapes and dtypes of one clip; raises ValueError on any mismatch."""
    for name, dtype in ARRAY_DTYPES.items():
        if getattr(regions, name).dtype != dtype:
            raise ValueError(f"{regions.clip_uid}: {name} dtype {getattr(regions, name).dtype} != {np.dtype(dtype)}")
    t, n = regions.num_frames, regions.tokens.shape[0]
    off = regions.offsets
    if regions.frame_numbers.ndim != 1 or regions.timestamps_sec.shape != (t,):
        raise ValueError(f"{regions.clip_uid}: frame_numbers / timestamps_sec do not match")
    if t > 1 and (np.diff(regions.frame_numbers) <= 0).any():
        raise ValueError(f"{regions.clip_uid}: frame_numbers must be increasing")
    if off.shape != (t + 1,) or off[0] != 0 or off[-1] != n or (np.diff(off) < 0).any():
        raise ValueError(f"{regions.clip_uid}: offsets {off.shape} do not cover {n} tokens of {t} frames")
    if regions.tokens.ndim != 2 or regions.points.shape != (n, 2) or regions.sizes.shape != (n,):
        raise ValueError(f"{regions.clip_uid}: tokens / points / sizes rows differ")
    if regions.labels.ndim != 2 or regions.labels.shape[0] != t:
        raise ValueError(f"{regions.clip_uid}: labels {regions.labels.shape} do not match {t} frames")


def read_clip_regions(clip_dir: str | Path) -> ClipRegions:
    """Load `tokens/points/sizes/offsets/labels.npy` + `meta.json` of one clip, checking shapes and dtypes."""
    clip_dir = Path(clip_dir)
    meta = json.loads((clip_dir / META_FILE).read_text())
    uid = meta.get("clip_uid", clip_dir.name)
    if uid != clip_dir.name:
        raise ValueError(f"{clip_dir}: meta clip_uid {uid!r} != directory name")
    arrays = {name: np.load(clip_dir / f"{name}.npy", allow_pickle=False) for name in ARRAY_DTYPES}
    regions = ClipRegions(
        clip_uid=uid, frame_numbers=np.asarray(meta["frame_numbers"], dtype=np.int64),
        timestamps_sec=np.asarray(meta["timestamps_sec"], dtype=np.float32), image_hw=tuple(meta["image_hw"]),
        meta=meta, **arrays)
    _check_clip(regions)
    return regions


def _json_times(times: np.ndarray) -> list[float]:
    """float32 times as their shortest decimal form, so the file reads back to the same float32 values."""
    return [float(str(t)) for t in np.asarray(times, dtype=np.float32)]


def write_clip_regions(clip_dir: str | Path, regions: ClipRegions) -> None:
    """Write a clip in the cache format; the completeness marker is written last."""
    _check_clip(regions)
    clip_dir = Path(clip_dir)
    clip_dir.mkdir(parents=True, exist_ok=True)
    (clip_dir / COMPLETE_MARKER).unlink(missing_ok=True)
    for name in ARRAY_DTYPES:
        np.save(clip_dir / f"{name}.npy", getattr(regions, name))
    meta = {**regions.meta, "clip_uid": regions.clip_uid,
            "frame_numbers": [int(f) for f in regions.frame_numbers],
            "timestamps_sec": _json_times(regions.timestamps_sec),
            "image_hw": [int(v) for v in regions.image_hw], "store_dtype": "float16",
            "token_dim": int(regions.tokens.shape[1])}
    _write_json(clip_dir / META_FILE, meta)
    _write_json(clip_dir / COMPLETE_MARKER, {"frames": regions.num_frames, "tokens": int(regions.tokens.shape[0])})


def is_complete(clip_dir: str | Path) -> bool:
    """True if the clip's completeness marker exists and matches its arrays."""
    clip_dir = Path(clip_dir)
    marker = clip_dir / COMPLETE_MARKER
    if not marker.is_file() or not (clip_dir / "offsets.npy").is_file() or not (clip_dir / "tokens.npy").is_file():
        return False
    done = json.loads(marker.read_text())
    offsets = np.load(clip_dir / "offsets.npy", allow_pickle=False)
    tokens = np.load(clip_dir / "tokens.npy", mmap_mode="r", allow_pickle=False)
    return done == {"frames": len(offsets) - 1, "tokens": int(offsets[-1])} and tokens.shape[0] == int(offsets[-1])


def region_sha256(clip_dir: str | Path) -> str:
    """sha256 of the bytes of `offsets.npy` followed by `labels.npy` (region definition fingerprint)."""
    digest = hashlib.sha256()
    for name in ("offsets.npy", "labels.npy"):
        with (Path(clip_dir) / name).open("rb") as f:
            for block in iter(lambda: f.read(_HASH_BLOCK), b""):
                digest.update(block)
    return digest.hexdigest()


def _cue_arrays(npz: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """(cues float32 [Q, D], n_cells or None, fallback or None) of a cue file in the release or the paper's format."""
    if CUE_KEY in npz:
        n_cells = np.asarray(npz["n_cells"]) if "n_cells" in npz else None
        fallback = np.asarray(npz["fallback"]) if "fallback" in npz else None
        return np.asarray(npz[CUE_KEY], dtype=np.float32), n_cells, fallback
    if PAPER_CUE_KEY in npz:
        return np.asarray(npz[PAPER_CUE_KEY], dtype=np.float32), None, None
    raise ValueError(f"cue file has neither {CUE_KEY!r} nor {PAPER_CUE_KEY!r}: {sorted(npz)}")


def read_query_cues(cue_dir: str | Path) -> dict[str, QueryCue]:
    """Query cues of `cues.npz`, keyed by id, in file order."""
    with np.load(Path(cue_dir) / CUES_FILE, allow_pickle=False) as npz:
        files = {name: npz[name] for name in npz.files}
    ids = [str(i) for i in files.get("ids", [])]
    cues, n_cells, fallback = _cue_arrays(files)
    if len(set(ids)) != len(ids):
        raise ValueError(f"{cue_dir}: repeated query ids")
    if cues.ndim != 2 or cues.shape[0] != len(ids) or not np.isfinite(cues).all():
        raise ValueError(f"{cue_dir}: cue matrix {cues.shape} malformed or non-finite for {len(ids)} ids")
    return {qid: QueryCue(qid=qid, cue=cues[i],
                          n_cells=0 if n_cells is None else int(n_cells[i]),
                          fallback=False if fallback is None else bool(fallback[i]))
            for i, qid in enumerate(ids)}


def read_query_index(cue_dir: str | Path) -> dict[str, dict[str, Any]]:
    """`index.json`: id -> {clip_uid, annotation_index, query_set_key, query_frame, visual_crop, ...}."""
    index = json.loads((Path(cue_dir) / INDEX_FILE).read_text())
    if not isinstance(index, dict) or not all(isinstance(v, dict) for v in index.values()):
        raise ValueError(f"{cue_dir}: index.json must map query ids to records")
    return index


def write_query_cues(cue_dir: str | Path, cues: Sequence[QueryCue], index: Mapping[str, Mapping[str, Any]]) -> None:
    """Write `cues.npz` (ids <U40, cue vectors float32) and `index.json`."""
    ids = [c.qid for c in cues]
    if len(set(ids)) != len(ids):
        raise ValueError("repeated query ids")
    missing = [qid for qid in ids if qid not in index]
    if missing:
        raise ValueError(f"{len(missing)} cues have no index entry, e.g. {missing[:3]}")
    matrix = np.stack([np.asarray(c.cue, dtype=np.float32) for c in cues]) if cues else np.zeros((0, 0), np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError("non-finite query cues")
    cue_dir = Path(cue_dir)
    cue_dir.mkdir(parents=True, exist_ok=True)
    tmp = cue_dir / f".{CUES_FILE}.tmp"
    with tmp.open("wb") as f:
        np.savez(f, ids=np.asarray(ids, dtype=str), **{CUE_KEY: matrix},
                 n_cells=np.asarray([c.n_cells for c in cues], np.int32),
                 fallback=np.asarray([c.fallback for c in cues], bool))
    tmp.replace(cue_dir / CUES_FILE)
    _write_json(cue_dir / INDEX_FILE, {qid: dict(index[qid]) for qid in ids})
