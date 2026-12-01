"""End-to-end read of a tiny synthetic stream on the CPU, with small stand-ins for the frozen models."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from retain.answer import (Heads, LiveCrops, RunStarts, StoredCrops, StoredTracks, TokenStore, forward_lost,
                           run_gaps, token_boxes)
from retain.config import ConfidenceConfig, config_from_dict
from retain import online
from retain.online import Components, FrameStore, RegionExtractor, RetainStream, answer_clip, replay_clip
from retain.paths import Paths
from retain.read.choose import Chooser
from retain.read.confidence import RankAverage
from retain.read.refine import RefineHead
from retain.read.rerank import Reranker, RerankMLP
from retain.read.verify import Verifier, VerifierNet, stored_frames
from retain.regions.ren import grid_points
from retain.types import (ADD, UPDATE, ClipRegions, FrameWrite, Query, QueryCropFeatures, QueryCue, RegionLayout,
                          TrackRecord, TrackStep, VisualCrop)

CFG = config_from_dict({"memory": {"num_slots": 64}, "regions": {"token_dim": 16}})
D, CROP_D, IMAGE_HW = 16, 8, (120, 160)
PROMPTS = CFG.regions.grid_prompts ** 2
FRAMES = range(0, 200)
OBJECTS = {0: [(20, 60), (120, 140)], 1: [(0, 100)], 2: [(80, 190)]}
CHOOSER_NAMES = ("cos_top1", "pick_read_rank", "trk_tracked", "trk_log_len", "run_log_sec@1", "run_log_sec@3",
                 "cand_rank", "ver_logit", "ver_gap", "ver_n", "stab_iou_mean", "wbox_iou_mean")
CONF_NAMES = ("c_cos", "trk_score_mean", "run_log_writes", "run_log_sec@1", "wbox_any")


def _basis() -> np.ndarray:
    rng = np.random.default_rng(7)
    x = rng.standard_normal((len(OBJECTS) + 1, D))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


BASIS = _basis()


def image(frame: int) -> np.ndarray:
    """A random frame whose first pixel encodes its frame number."""
    out = np.random.default_rng(1000 + frame).integers(0, 256, (*IMAGE_HW, 3), dtype=np.uint8)
    out[0, 0, :2] = divmod(frame, 256)
    return out


def frame_of(im: np.ndarray) -> int:
    return int(im[0, 0, 0]) * 256 + int(im[0, 0, 1])


def visible(frame: int) -> list[int]:
    return [k for k, spans in OBJECTS.items() if any(a <= frame <= b for a, b in spans)]


def fake_regions(frame: int) -> tuple[RegionLayout, np.ndarray]:
    """One region per visible object plus a background region; region r owns prompts [40 r, 40 r + 40)."""
    objects = visible(frame) + [len(OBJECTS)]
    rng = np.random.default_rng(frame)
    labels = np.full(PROMPTS, -1, dtype=np.int16)
    grid = grid_points(CFG.regions.region_input, CFG.regions.grid_prompts)
    points = []
    for r, k in enumerate(objects):
        labels[40 * k:40 * k + 40] = r
        points.append(grid[40 * k + 5])
    tokens = np.stack([BASIS[k] + 0.03 * rng.standard_normal(D) for k in objects]).astype(np.float16)
    layout = RegionLayout(labels=labels, points=np.asarray(points, np.int16),
                          sizes=np.full(len(objects), 40, np.int16))
    return layout, tokens


class FakeTracker:
    """Boxes on 12 frames forward of the start (then lost) and 4 frames backward (then lost); keeps its records."""

    def __init__(self) -> None:
        self.records: dict[str, TrackRecord] = {}

    def track_group(self, plans, points, frames):
        assert len(points) == len(plans) and all(p.shape == (2,) for p in points)
        out = []
        for o, p in enumerate(plans):
            seq = frames.frames_in(p.buffer_floor, max(q.horizon for q in plans))
            box = (20.0 + o, 10.0, 60.0 + o, 50.0)
            fwd = [TrackStep(f, box if f - p.start < 12 else None, 1.0 if f - p.start < 12 else -1.0)
                   for f in seq if f >= p.start][:20]
            bwd = [TrackStep(f, box if p.start - f <= 4 else None, 0.5) for f in reversed(seq) if f < p.start][:6]
            out.append(TrackRecord(key=p.key, buffer_floor=p.buffer_floor, moment=p.moment,
                                   horizon=max(q.horizon for q in plans), start=p.start, token_row=p.token_row,
                                   image_wh=(IMAGE_HW[1], IMAGE_HW[0]), forward=tuple(fwd), backward=tuple(bwd)))
        self.records.update({r.key: r for r in out})
        return out


class FakeCropEncoder:
    """Deterministic crop features from the mean colour of each crop."""

    def encode(self, crops, query, cfg):
        m = crops.reshape(len(crops), -1, 3).mean(1) / 255.0
        cls = np.concatenate([m, 1.0 - m, m[:, :2]], 1)[:, :CROP_D] + 0.1
        return {"ctx_cls": cls.astype(np.float16), "grid": np.repeat(cls[:, None], 16, 1).astype(np.float16),
                "sims": np.full((len(crops), 3, 16, 16), 0.5, np.float16)}

    def encode_query(self, crop):
        v = np.linspace(0.1, 1.0, CROP_D)
        v = (v / np.linalg.norm(v)).astype(np.float16).astype(np.float32)  # float16-rounded, as cached
        return QueryCropFeatures(cls=v, mean=v[::-1].copy(), patches=np.tile(v, (4, 1)))


class Linear:
    def __init__(self, w: np.ndarray) -> None:
        self.w = w

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=np.float64) @ self.w


def heads() -> Heads:
    torch.manual_seed(0)
    reranker = Reranker(RerankMLP(28, 8, 2, 0.0), np.zeros(28, np.float32), np.ones(28, np.float32))
    d_in = 2 * CROP_D + 11
    verifier = Verifier(VerifierNet(d_in, (8, 4), 0.0), np.zeros(d_in), np.ones(d_in), cap=8, batch=16)
    w = np.random.default_rng(3).standard_normal(2 * len(CHOOSER_NAMES))
    chooser = Chooser(Linear(w), np.zeros(len(w)), np.ones(len(w)), CHOOSER_NAMES, 0.0, verifier)
    conf_cfg = ConfidenceConfig(members=("gbt",))
    knots = np.linspace(-3, 3, 11)
    confidence = RankAverage([("gbt", Linear(np.linspace(-1, 1, len(CONF_NAMES))))],
                             [((knots, np.linspace(0, 1, 11)), (0.0, 1.0))], np.zeros(len(CONF_NAMES)),
                             np.ones(len(CONF_NAMES)), CONF_NAMES, conf_cfg)
    return Heads(reranker=reranker, chooser=chooser, refine_head=RefineHead(hidden=16, dim=CROP_D).eval(),
                 confidence=confidence)


QUERY = Query(qid="clip:0:1", clip_uid="clip", video_uid="video", annotation_index=0, query_set_key="1",
              query_frame=150, visual_crop=VisualCrop(130, 10.0, 10.0, 40.0, 30.0, 320, 240), image_wh=(320, 240))
CUE = QueryCue(qid=QUERY.qid, cue=BASIS[0].astype(np.float32))


HEADS = heads()


def make_stream(tracker=None, **kw) -> RetainStream:
    comp = Components(heads=HEADS, regions=lambda im, features_image=None: fake_regions(frame_of(im)),
                      tracker=tracker or FakeTracker(), crop_encoder=FakeCropEncoder())
    frames = kw.pop("frames", FrameStore(CFG.buffer_frames, past=image))
    return RetainStream(CFG, Paths(), "cpu", components=comp, frames=frames, **kw)


def run_stream(stream: RetainStream, until: int) -> None:
    for f in FRAMES:
        if f >= until:
            break
        stream.step(f, image(f))


def clip_regions() -> ClipRegions:
    written = [f for f in FRAMES if f % 5 in (0, 2)]
    layouts = [fake_regions(f) for f in written]
    counts = [len(t) for _, t in layouts]
    return ClipRegions(clip_uid="clip", frame_numbers=np.asarray(written, np.int64),
                       timestamps_sec=(np.asarray(written) / 5.0).astype(np.float32),
                       tokens=np.concatenate([t for _, t in layouts]),
                       points=np.concatenate([lay.points for lay, _ in layouts]),
                       sizes=np.concatenate([lay.sizes for lay, _ in layouts]),
                       offsets=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
                       labels=np.stack([lay.labels for lay, _ in layouts]), image_hw=IMAGE_HW)


# ----------------------------------------------------------------------------------------------------------------

def test_stream_answers_from_memory():
    stream = make_stream()
    run_stream(stream, QUERY.query_frame)
    answer = stream.read(QUERY, cue=CUE)
    assert answer is not None
    track = answer.response.track
    frames = [b[0] for b in track]
    assert frames == list(range(frames[0], frames[-1] + 1)) and frames[-1] < QUERY.query_frame
    assert 1 <= len(answer.order) <= CFG.read.num_choices and answer.chosen in answer.order
    assert math.isfinite(answer.response.score)
    boxed = [b for b in track if b[1:] != (0.0, 0.0, 0.0, 0.0)]
    # tracker px (160 x 120) -> annotation px (320 x 240)
    assert boxed and all(0 <= b[1] < b[3] <= 320 and 0 <= b[2] < b[4] <= 240 for b in boxed)
    assert {p.key for p in answer.plans} and all(p.horizon == QUERY.query_frame - 1 for p in answer.plans)


def test_step_gives_the_features_image_to_the_region_source():
    seen = []

    def regions(im, features_image=None):
        seen.append((frame_of(im), features_image))
        return fake_regions(frame_of(im))

    comp = Components(heads=HEADS, regions=regions, tracker=FakeTracker(), crop_encoder=FakeCropEncoder())
    stream = RetainStream(CFG, Paths(), "cpu", components=comp, frames=FrameStore(CFG.buffer_frames, past=image))
    marker = object()
    stream.step(0, image(0), features_image=marker)
    stream.step(1, image(1), features_image=marker)  # not a write frame: no regions
    stream.step(2, image(2))
    assert seen == [(0, marker), (2, None)]


def _recording_extractor(monkeypatch):
    seen = {}

    def regions(frames, backbone, encoder, cfg):
        seen["regions"] = frames
        return [fake_regions(frame_of(frames[0].numpy()))[0]]

    def tokens(frames, labels, offsets, features, cfg):
        seen["tokens"] = frames
        return np.zeros((int(offsets[-1]), 4), np.float16)

    monkeypatch.setattr(online, "propose_regions", regions)
    monkeypatch.setattr(online, "encode_tokens", tokens)
    return RegionExtractor(None, None, None, CFG.regions), seen


def test_region_extractor_encodes_tokens_from_the_features_image(monkeypatch):
    extract, seen = _recording_extractor(monkeypatch)
    cpu, gpu = image(0), image(0) // 2
    extract(cpu, features_image=torch.from_numpy(gpu))
    assert np.array_equal(seen["regions"][0].numpy(), cpu) and np.array_equal(seen["tokens"][0].numpy(), gpu)
    extract(cpu)
    assert np.array_equal(seen["tokens"][0].numpy(), cpu)


def test_region_extractor_needs_frames_of_one_size(monkeypatch):
    extract, _ = _recording_extractor(monkeypatch)
    with pytest.raises(ValueError, match="differ in size"):
        extract(image(0), features_image=image(0)[:-2])


def test_cache_replay_gives_the_stream_answer():
    stream = make_stream()
    run_stream(stream, QUERY.query_frame)
    live = stream.read(QUERY, cue=CUE)
    replay = make_stream(frames=FrameStore(CFG.buffer_frames, past=image, present=FRAMES))
    out = answer_clip(replay, clip_regions(), [QUERY], {QUERY.qid: CUE}, crop_frame=lambda q: image(130))
    assert out[QUERY.qid] == live
    # writing stops once every query is read
    assert replay.written_frames[-1] == max(f for f in FRAMES if f % 5 in (0, 2) and f < QUERY.query_frame)


def test_stored_tracks_and_crops_give_the_live_answer():
    tracker = FakeTracker()
    stream = make_stream(tracker)
    run_stream(stream, QUERY.query_frame)
    live = stream.read(QUERY, cue=CUE)
    records = [tracker.records[p.key] for p in live.plans]
    crops_live = LiveCrops(FakeCropEncoder(), image, CFG.select)
    qfeat = crops_live.query_features(QUERY, image(130))
    feats = crops_live.crops(QUERY, qfeat, [(r, stored_frames(r, QUERY.query_frame, CFG.select.crop_cap))
                                            for r in records])
    arrays = _crop_arrays(QUERY.qid, records, feats, qfeat)
    crops = StoredCrops(arrays, strict=True)
    stored = make_stream(tracks=StoredTracks({r.key: r for r in records}), verify_crops=crops, refine_crops=crops)
    run_stream(stored, QUERY.query_frame)
    got = stored.read(QUERY, cue=CUE)
    assert got.order == live.order and got.chosen == live.chosen
    assert got.response == live.response


def _crop_arrays(qid, records, feats, qfeat) -> dict:
    keys = ("frames", "box", "ctx", "image_wh", "score", "is_backward", "ctx_cls", "grid", "sims")
    cat = {k: np.concatenate([getattr(f, k) for f in feats]) for k in keys}
    n = len(cat["frames"])
    return {"qid": np.asarray([qid] * n), "job": np.asarray([r.key for r, f in zip(records, feats)
                                                             for _ in range(len(f.frames))]),
            "frame": cat["frames"], "box": cat["box"], "ctx": cat["ctx"], "image_wh": cat["image_wh"],
            "score": cat["score"], "is_bwd": cat["is_backward"], "ctx_cls": cat["ctx_cls"], "grid": cat["grid"],
            "sims": cat["sims"], "q_ids": np.asarray([qid]), "q_cls": qfeat.cls[None].astype(np.float16),
            "q_mean": qfeat.mean[None].astype(np.float16)}


def test_replay_reads_each_query_before_its_query_frame_is_written():
    stream = make_stream(frames=FrameStore(CFG.buffer_frames, present=FRAMES))
    queries = [replace(QUERY, qid="late", query_frame=152), replace(QUERY, qid="early", query_frame=41),
               replace(QUERY, qid="after", query_frame=500)]
    seen = replay_clip(stream, clip_regions(), queries, lambda q: stream.written_frames[-1])
    assert seen == {"early": 40, "late": 150, "after": 197}
    assert stream.written_frames[-1] == 197


def test_answer_needs_the_memory_before_the_query_frame():
    stream = make_stream()
    run_stream(stream, QUERY.query_frame + 1)
    with pytest.raises(RuntimeError, match="before later frames"):
        stream.read(QUERY, cue=CUE)


def test_empty_memory_gives_no_answer():
    stream = make_stream()
    assert stream.answer(replace(QUERY, query_frame=1), crop_frame=image(0), cue=CUE) is None


def test_frame_store_fails_loud_on_frames_out_of_the_buffer():
    store = FrameStore(5)
    for f in range(10):
        store.push(f, image(f))
    assert store.read(9).shape == (*IMAGE_HW, 3)
    with pytest.raises(RuntimeError, match="left the 5-frame buffer"):
        store.read(2)
    assert FrameStore(5, past=image).read(2).shape == (*IMAGE_HW, 3)


def test_stored_crops_check_their_frames():
    record = TrackRecord("L0:9:3:7", 0, 9, 20, 3, 7, (160, 120), (), ())
    arrays = {"qid": np.asarray(["q"] * 2), "job": np.asarray([record.key] * 2), "frame": np.asarray([3, 5]),
              "box": np.zeros((2, 4), np.float32), "ctx": np.zeros((2, 4), np.float32),
              "image_wh": np.zeros((2, 2), np.float32), "score": np.zeros(2, np.float32),
              "is_bwd": np.zeros(2, bool), "ctx_cls": np.zeros((2, 4), np.float16),
              "grid": np.zeros((2, 16, 4), np.float16), "sims": np.zeros((2, 3, 16, 16), np.float16),
              "q_ids": np.asarray(["q"]), "q_cls": np.ones((1, 4), np.float16), "q_mean": np.ones((1, 4), np.float16)}
    query = replace(QUERY, qid="q")
    qfeat = StoredCrops(arrays, strict=True).query_features(query, None)
    assert qfeat.cls.dtype == np.float32
    assert StoredCrops(arrays, strict=False).crops(query, qfeat, [(record, [3, 4])])[0].frames.tolist() == [3]
    with pytest.raises(ValueError, match="stored crop frames"):
        StoredCrops(arrays, strict=True).crops(query, qfeat, [(record, [3, 4])])


def test_run_starts_follow_the_gap_rule():
    starts = RunStarts(("1", "3"), num_slots=4, fps=5.0)

    def write(frame, actions, slots):
        starts.update(FrameWrite(frame, frame / 5, np.asarray(actions, np.int8), np.asarray(slots, np.int64), ()))

    write(0, [ADD], [2])
    write(5, [UPDATE], [2])
    assert starts.starts(2) == {"1": 0, "3": 0}
    write(12, [UPDATE], [2])
    assert starts.starts(2) == {"1": 12, "3": 0}
    write(30, [ADD], [2])
    assert starts.starts(2) == {"1": 30, "3": 30}
    with pytest.raises(ValueError):
        starts.starts(1)


def test_run_gaps_and_token_boxes():
    assert run_gaps(["run_log_sec@10", "x", "run_log_sec@2", "run_log_sec@1"]) == ("1", "2", "10")
    labels = np.full((1, PROMPTS), -1, np.int16)
    labels[0, [0, 1, CFG.regions.grid_prompts]] = 0
    box = token_boxes(labels, np.asarray([0, 1]), CFG.regions)[0]
    grid = grid_points(CFG.regions.region_input, CFG.regions.grid_prompts)
    half = CFG.regions.region_input / CFG.regions.grid_prompts / 2
    assert box.tolist() == pytest.approx([max(0, grid[0, 1] - half), max(0, grid[0, 0] - half),
                                          grid[1, 1] + half, grid[CFG.regions.grid_prompts, 0] + half])
    with pytest.raises(ValueError, match="no prompt"):
        token_boxes(labels, np.asarray([0, 2]), CFG.regions)


def test_token_store_keeps_only_referenced_rows():
    store = TokenStore()
    store.add(np.asarray([4, 5]), np.asarray([[1, 2], [3, 4]], np.int16), np.zeros((2, 4)))
    store.keep_only({5})
    assert len(store) == 1 and store.point(5).tolist() == [3, 4]


def test_forward_lost_cuts_at_the_query():
    lost = [TrackStep(f, None, -1.0) for f in range(11, 19)]
    record = TrackRecord("k", 0, 10, 30, 10, 0, (8, 8), (TrackStep(10, (0, 0, 1, 1), 1.0), *lost), ())
    assert forward_lost(record, 30, 8, CFG.track)
    assert not forward_lost(record, 15, 8, CFG.track)
