import numpy as np
import pytest
import torch

from train_fixtures import make_clip, small_config, write_cache
from retain.read.features import FEATURE_NAMES, candidate_features
from retain.read.retrieve import retrieve
from retain.regions.cache import read_clip_regions
from retain.train.data import (
    NO_GT,
    RerankSet,
    TableSet,
    build_rerank_set,
    clip_queries,
    fit_standardiser,
    group_folds,
    load_set,
    replay,
    save_set,
)
from retain.types import ADD

FRAMES = [0, 2, 5, 7, 10, 12, 15, 17]
# object 0 is seen at frames 0, 2 and again at 12 (10 native frames later); object 1 is always seen
OBJECTS = [[0, 1], [0, 1], [1], [1], [1], [0, 1], [1], [1]]


def _clip(uid="clip-b"):
    return make_clip(uid, OBJECTS, FRAMES)


def _cache(tmp_path, queries=None):
    clips = [_clip("clip-b"), _clip("clip-a")]
    queries = queries or [("clip-b", 16, 0, (11, 13)), ("clip-b", 6, 1, (4, 5)), ("clip-a", 16, 0, None)]
    return write_cache(tmp_path, clips, queries)


def test_replay_reads_before_writing_and_stops_after_the_last_query(tmp_path):
    clip_dirs, cue_dir, gts = _cache(tmp_path)
    regions = read_clip_regions(clip_dirs[0])
    from retain.regions.cache import read_query_index
    queries = clip_queries(read_query_index(cue_dir), "clip-b", gts)
    cfg = small_config()
    seen = {}

    def read(q, memory):
        used = memory.bank.used
        seen[q.qid] = int(memory.bank.f_last[used].max()) if bool(used.any()) else -1
        return q.query_frame

    reads, writes = replay(regions, queries, cfg, read)
    assert set(reads) == {q.qid for q in queries}
    # a query at frame 6 sees frames 0, 2, 5; at 16 frames up to 15
    assert seen["clip-b:0:6"] == 5 and seen["clip-b:0:16"] == 15
    # writing stops once the last query (frame 16) is read: frame 17 is never written
    assert [w.frame_number for w in writes] == [0, 2, 5, 7, 10, 12, 15]
    assert int((writes[0].actions == ADD).sum()) == 2


def test_build_rerank_set_orders_clips_and_uses_cost_gap(tmp_path):
    clip_dirs, cue_dir, gts = _cache(tmp_path)
    cfg = small_config()
    data = build_rerank_set(clip_dirs, cue_dir, gts, cfg)
    assert data.clip_uids == ("clip-a", "clip-b", "clip-b")
    assert data.qids == ("clip-a:0:16", "clip-b:0:16", "clip-b:0:6")  # clips by uid, cue-index order within
    n = cfg.read.num_candidates
    assert data.features.shape == (3, n, len(FEATURE_NAMES)) and data.features.dtype == np.float32
    assert data.mask.dtype == bool and data.frames.dtype == np.int64 and data.windows.shape == (3, n, 2)
    # object 0, last written at 12, first seen at 0: gap 3 s (15 frames) continues the observation over the
    # 10-frame absence, so the cost window starts at 0 (gap 1 s would start it at 12); end pad 4 frames
    j = int(np.flatnonzero(data.frames[1] == 12)[0])
    assert tuple(data.windows[1, j]) == (0, 15)  # 12 + 4 clipped to query - 1
    assert tuple(data.gt[1]) == (11, 13) and tuple(data.gt[0]) == (NO_GT, NO_GT)
    # h: written frames before the query within 5 frames of the GT track
    assert data.h.tolist() == [0, 4, 3]  # clip-b:16 sees 7, 10, 12, 15; clip-b:6 sees 0, 2, 5
    assert data.query_frame.tolist() == [16, 16, 6]
    assert (data.frames[~data.mask] == -1).all() and (data.windows[~data.mask] == -1).all()


def test_build_rerank_set_features_match_a_direct_read(tmp_path):
    clip_dirs, cue_dir, gts = _cache(tmp_path)
    cfg = small_config()
    data = build_rerank_set(clip_dirs, cue_dir, gts, cfg)
    regions = read_clip_regions(clip_dirs[0])
    from retain.regions.cache import read_query_cues, read_query_index
    queries = [q for q in clip_queries(read_query_index(cue_dir), "clip-b", gts) if q.query_frame == 6]
    cue = read_query_cues(cue_dir)[queries[0].qid].cue

    def read(q, memory):
        cands = retrieve(memory, torch.as_tensor(cue), cfg)
        return candidate_features(cands, memory.bank, q, 3, memory.slots_used(), cfg.read, 5.0)

    (x, mask), = replay(regions, queries, cfg, read)[0].values()
    assert np.array_equal(x, data.features[2]) and np.array_equal(mask, data.mask[2])


def test_build_rerank_set_fails_on_missing_cue(tmp_path):
    clip_dirs, cue_dir, gts = _cache(tmp_path)
    import json
    index = json.loads((cue_dir / "index.json").read_text())
    index["clip-b:0:9"] = {**index["clip-b:0:6"], "query_frame": 9}
    (cue_dir / "index.json").write_text(json.dumps(index))
    with pytest.raises(ValueError, match="no cue"):
        build_rerank_set(clip_dirs, cue_dir, gts, small_config())


def test_save_and_load_round_trip(tmp_path):
    rs = RerankSet(features=np.ones((2, 3, 28), np.float32), mask=np.array([[1, 1, 0], [1, 0, 0]], bool),
                   frames=np.arange(6).reshape(2, 3), windows=np.zeros((2, 3, 2), np.int64),
                   gt=np.array([[1, 2], [-1, -1]]), query_frame=np.array([9, 8]), h=np.array([1, 0]),
                   qids=("a", "b"), clip_uids=("c", "c"))
    ts = TableSet(features=np.eye(2), feature_names=("x", "rel_x"), target=np.array([0.1, 0.9]),
                  groups=("v1", "v2"), qids=("a", "b"))
    for data, name in ((rs, "r.npz"), (ts, "t.npz")):
        save_set(data, tmp_path / name)
        back = load_set(tmp_path / name)
        assert type(back) is type(data)
        for key, value in vars(data).items():
            got = getattr(back, key)
            assert got == value if isinstance(value, tuple) else np.array_equal(got, value)


def test_group_folds_keeps_groups_whole_and_follows_the_seeded_deal():
    groups = ["v3", "v1", "v2", "v1", "v4", "v3", "v5"]
    folds = group_folds(groups, 2, seed=1)
    assert folds.dtype == np.int64
    for g in set(groups):
        assert len({int(folds[i]) for i, h in enumerate(groups) if h == g}) == 1
    uniq = sorted(set(groups))
    perm = np.random.default_rng(1).permutation(len(uniq))
    want = {uniq[p]: i % 2 for i, p in enumerate(perm)}
    assert folds.tolist() == [want[g] for g in groups]
    assert np.array_equal(folds, group_folds(groups, 2, seed=1))
    with pytest.raises(ValueError):
        group_folds(groups, 1, 0)


def test_fit_standardiser_population_std_and_floor():
    rows = np.array([[1.0, 5.0], [3.0, 5.0]])
    mean, std = fit_standardiser(rows)
    assert mean.dtype == np.float32 and std.dtype == np.float32
    assert mean.tolist() == [2.0, 5.0]
    assert std[0] == 1.0 and np.isinf(std[1])
    with pytest.raises(ValueError):
        fit_standardiser(np.zeros((0, 2)))
