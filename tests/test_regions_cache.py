import dataclasses
import hashlib
import json

import numpy as np
import pytest

from retain.regions.cache import (
    PAPER_CUE_KEY,
    is_complete,
    read_clip_regions,
    read_query_cues,
    read_query_index,
    region_sha256,
    write_clip_regions,
    write_query_cues,
)
from retain.types import ClipRegions, QueryCue

UID = "0a1b2c3d-0000-1111-2222-333344445555"


def _clip(uid=UID):
    rng = np.random.default_rng(0)
    frames = np.array([0, 2, 5], np.int64)
    labels = np.full((3, 16), -1, np.int16)
    labels[0, [0, 1]] = 0
    labels[1, [2, 3]] = 0
    labels[1, [4, 5, 6]] = 1
    return ClipRegions(
        clip_uid=uid, frame_numbers=frames, timestamps_sec=(frames / 5.0).astype(np.float32),
        tokens=rng.normal(size=(3, 4)).astype(np.float16), points=np.array([[1, 1], [2, 2], [3, 3]], np.int16),
        sizes=np.array([2, 2, 3], np.int16), offsets=np.array([0, 1, 3, 3], np.int64), labels=labels,
        image_hw=(1080, 1920), meta={"grid_prompts": 4})


def test_clip_round_trip_and_marker(tmp_path):
    d = tmp_path / UID
    write_clip_regions(d, _clip())
    assert is_complete(d)
    assert json.loads((d / "_COMPLETE.json").read_text()) == {"frames": 3, "tokens": 3}
    meta = json.loads((d / "meta.json").read_text())
    assert meta["timestamps_sec"] == [0.0, 0.4, 1.0]  # shortest decimal of the float32 times
    assert meta["frame_numbers"] == [0, 2, 5] and meta["image_hw"] == [1080, 1920] and meta["grid_prompts"] == 4
    back = read_clip_regions(d)
    src = _clip()
    for name in ("frame_numbers", "timestamps_sec", "tokens", "points", "sizes", "offsets", "labels"):
        assert getattr(back, name).dtype == getattr(src, name).dtype
        assert np.array_equal(getattr(back, name), getattr(src, name))
    assert back.image_hw == (1080, 1920) and back.clip_uid == UID
    assert back.frame_rows(1) == slice(1, 3)


def test_is_complete_false_without_or_with_stale_marker(tmp_path):
    d = tmp_path / UID
    assert not is_complete(d)
    write_clip_regions(d, _clip())
    (d / "_COMPLETE.json").write_text(json.dumps({"frames": 3, "tokens": 99}))
    assert not is_complete(d)
    (d / "_COMPLETE.json").unlink()
    assert not is_complete(d)


def test_read_rejects_wrong_dtype_and_uid(tmp_path):
    d = tmp_path / UID
    write_clip_regions(d, _clip())
    np.save(d / "tokens.npy", np.zeros((3, 4), np.float32))
    with pytest.raises(ValueError, match="dtype"):
        read_clip_regions(d)
    other = tmp_path / "other"
    write_clip_regions(other, _clip())
    with pytest.raises(ValueError, match="clip_uid"):
        read_clip_regions(other)


def test_write_rejects_inconsistent_offsets(tmp_path):
    bad = dataclasses.replace(_clip(), offsets=np.array([0, 1, 2, 3], np.int64)[[0, 2, 1, 3]])
    with pytest.raises(ValueError):
        write_clip_regions(tmp_path / UID, bad)


def test_region_sha256_hashes_offsets_then_labels(tmp_path):
    d = tmp_path / UID
    write_clip_regions(d, _clip())
    want = hashlib.sha256((d / "offsets.npy").read_bytes() + (d / "labels.npy").read_bytes()).hexdigest()
    assert region_sha256(d) == want


def _index(ids):
    return {qid: {"clip_uid": qid.split(":")[0], "query_frame": 10, "visual_crop": {"frame_number": 3}} for qid in ids}


def test_query_cues_round_trip_in_order(tmp_path):
    cues = [QueryCue(qid=f"{UID}:{i}:1", cue=np.full(4, 0.5, np.float32), n_cells=3 + i, fallback=i == 1)
            for i in (2, 0, 1)]
    write_query_cues(tmp_path, cues, _index([c.qid for c in cues]))
    back = read_query_cues(tmp_path)
    assert list(back) == [c.qid for c in cues]
    assert all(np.array_equal(back[c.qid].cue, c.cue) for c in cues)
    assert [(b.n_cells, b.fallback) for b in back.values()] == [(5, False), (3, False), (4, True)]
    assert set(read_query_index(tmp_path)) == {c.qid for c in cues}
    with np.load(tmp_path / "cues.npz", allow_pickle=False) as npz:
        assert npz["ids"].dtype.kind == "U"


def test_read_query_cues_paper_format(tmp_path):
    ids = np.asarray([f"{UID}:0:1", f"{UID}:0:2"], dtype=str)
    np.savez(tmp_path / "cues.npz", ids=ids, **{PAPER_CUE_KEY: np.eye(2, 3, dtype=np.float32)})
    back = read_query_cues(tmp_path)
    assert list(back) == ids.tolist() and np.array_equal(back[ids[1]].cue, np.eye(2, 3, dtype=np.float32)[1])


def test_query_cue_errors(tmp_path):
    np.savez(tmp_path / "cues.npz", ids=np.asarray(["a"]), other=np.zeros((1, 2), np.float32))
    with pytest.raises(ValueError):
        read_query_cues(tmp_path)
    with pytest.raises(ValueError, match="index"):
        write_query_cues(tmp_path / "x", [QueryCue(qid="a", cue=np.zeros(2, np.float32))], {})
    (tmp_path / "index.json").write_text(json.dumps({"a": 1}))
    with pytest.raises(ValueError):
        read_query_index(tmp_path)
