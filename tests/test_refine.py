import numpy as np
import pytest
import torch

from retain.config import RefineConfig, SelectConfig
from retain.read import refine as rf
from retain.types import CropFeatures, QueryCropFeatures, VisualCrop

D = 8


def test_kept_positions_stride_doubling():
    assert rf.kept_positions(0, 8) == []
    assert rf.kept_positions(8, 8) == list(range(8))
    assert rf.kept_positions(9, 8) == [0, 2, 4, 6, 8]
    assert rf.kept_positions(17, 8) == [0, 4, 8, 12, 16]
    assert rf.kept_positions(3, 1) == [0]
    with pytest.raises(ValueError):
        rf.kept_positions(3, 0)


def test_context_box_min_side_shift_and_clip():
    cfg = SelectConfig()
    assert rf.context_box((10, 10, 14, 12), (100, 80), cfg) == (0.0, 0.0, 32.0, 32.0)
    x0, y0, x1, y1 = rf.context_box((40, 30, 60, 40), (200, 100), cfg)
    assert (x1 - x0, y1 - y0) == (40.0, 40.0) and (x0, y0) == (30.0, 15.0)
    big = rf.context_box((0, 0, 190, 90), (200, 100), cfg)
    assert big[2] - big[0] == 100.0 and big[2] <= 200.0


def test_crop_contexts_constant_frame():
    frame = np.full((60, 80, 3), 100, np.uint8)
    out = rf.crop_contexts(frame, [(0, 0, 32, 32), (10.5, 5.5, 50.5, 45.5)], 16)
    assert out.shape == (2, 16, 16, 3) and out.dtype == np.uint8
    assert (out == 100).all()
    assert rf.crop_contexts(frame, [], 16).shape == (0, 16, 16, 3)
    with pytest.raises(ValueError):
        rf.crop_contexts(frame.astype(np.float32), [(0, 0, 4, 4)], 16)


def test_query_crop_box_clamps_and_min_side():
    crop = VisualCrop(frame_number=0, x=-1.1, y=10, width=0.5, height=20, original_width=200, original_height=100)
    x0, y0, x1, y1 = rf.query_crop_box(crop, (100, 50))
    assert (x0, x1) == (0.0, 2.0) and (y0, y1) == (5.0, 15.0)


def test_jpeg_roundtrip_shape_and_smooth_content():
    cfg = SelectConfig()
    crop = np.tile(np.linspace(0, 255, 224, dtype=np.uint8)[None, :, None], (224, 1, 3))
    out = rf.jpeg_roundtrip(crop, cfg)
    assert out.shape == (224, 224, 3) and out.dtype == np.uint8
    assert np.abs(out.astype(int) - crop.astype(int)).mean() < 3
    assert len(rf.jpeg_encode(crop, cfg)) < crop.nbytes


class FakeBackbone(torch.nn.Module):
    def __init__(self, grid: int = 16):
        super().__init__()
        self.grid = grid
        self.proj = torch.nn.Linear(3, D)

    def get_intermediate_layers(self, x, n, return_class_token):
        assert n == [23] and return_class_token
        pooled = torch.nn.functional.adaptive_avg_pool2d(x, self.grid).flatten(2).transpose(1, 2)
        patches = self.proj(pooled)
        return [(patches, patches.mean(1) + 1.0)]


def test_crop_encoder_shapes_and_similarity_maps():
    enc = rf.CropEncoder(FakeBackbone(), 23, (0.5, 0.5, 0.5), (0.25, 0.25, 0.25))
    rng = np.random.default_rng(0)
    crops = rng.integers(0, 256, (3, 32, 32, 3), dtype=np.uint8)
    q = enc.encode_query(crops[0])
    assert q.cls.dtype == np.float32 and np.allclose(np.linalg.norm(q.cls), 1, atol=1e-3)
    assert np.array_equal(q.cls, q.cls.astype(np.float16).astype(np.float32))
    out = enc.encode(crops, q, SelectConfig(encode_batch=2))
    assert out["ctx_cls"].shape == (3, D) and out["grid"].shape == (3, 16, D) and out["sims"].shape == (3, 3, 16, 16)
    assert all(v.dtype == np.float16 for v in out.values())
    _, patches = enc.tokens(crops[1:2])
    pn = torch.nn.functional.normalize(patches[0], dim=-1).numpy()
    assert np.allclose(out["sims"][1, 0].reshape(-1), pn @ q.mean, atol=2e-3)
    with pytest.raises(ValueError):
        enc.encode(crops, QueryCropFeatures(cls=q.cls, mean=q.mean), SelectConfig())


def _batch(n: int, box=(20.0, 20.0, 40.0, 50.0)) -> dict:
    g = torch.Generator().manual_seed(0)
    return {"ctx_cls": torch.randn(n, D, generator=g), "grid": torch.randn(n, 16, D, generator=g),
            "sims": torch.rand(n, 3, 16, 16, generator=g), "q_cls": torch.randn(n, D, generator=g),
            "q_mean": torch.randn(n, D, generator=g), "box": torch.tensor([box] * n),
            "ctx": torch.tensor([[0.0, 0.0, 64.0, 64.0]] * n), "wh": torch.tensor([[100.0, 80.0]] * n),
            "extra": torch.zeros(n, 6)}


def test_refine_head_forward_and_checkpoint_roundtrip(tmp_path):
    head = rf.RefineHead(hidden=16, dim=D)
    assert head(_batch(3)).shape == (3, 5)
    path = tmp_path / "head.pt"
    torch.save({"state": head.state_dict(), "cfg": {"hidden": 16}}, path)
    loaded = rf.RefineHead.load(path)
    assert torch.equal(loaded(_batch(2)), head.eval()(_batch(2)))
    torch.save({"state": head.state_dict()}, tmp_path / "bad.pt")
    with pytest.raises(ValueError):
        rf.RefineHead.load(tmp_path / "bad.pt")


def test_decode_box_identity_clamp_and_clip():
    cfg = RefineConfig()
    box = torch.tensor([[10.0, 10.0, 20.0, 30.0]])
    wh = torch.tensor([[100.0, 100.0]])
    assert torch.equal(rf.decode_box(box, torch.zeros(1, 4), wh, cfg), box)
    far = torch.tensor([[1000.0, 1000.0, 1010.0, 1020.0]])
    grown = rf.decode_box(far, torch.tensor([[0.0, 0.0, 1e3, 0.0]]), torch.tensor([[1e6, 1e6]]), cfg)
    assert torch.isclose(grown[0, 2] - grown[0, 0], torch.tensor(10.0 * 62.5))
    clipped = rf.decode_box(box, torch.tensor([[-10.0, 0.0, 0.0, 0.0]]), wh, cfg)
    assert clipped[0, 0] == 0.0 and clipped[0, 2] >= 0.0


class ConstantHead(rf.RefineHead):
    """Head whose deltas are fixed (before delta_std scaling)."""

    def __init__(self, deltas):
        super().__init__(hidden=4, dim=D)
        self.deltas = torch.tensor(deltas, dtype=torch.float32)

    def forward(self, batch):
        n = batch["box"].shape[0]
        return torch.cat([self.deltas.expand(n, 4), torch.zeros(n, 1)], 1)


def test_refine_boxes_moves_proper_boxes_only():
    head = ConstantHead([1.0, 0.0, 0.0, 0.0])
    batch = _batch(2)
    batch["box"] = torch.tensor([[20.0, 20.0, 40.0, 50.0], [20.0, 20.0, 20.5, 50.0]])
    out = rf.refine_boxes(head, batch, RefineConfig(batch=1))
    assert np.allclose(out[0], [22.0, 20.0, 42.0, 50.0])
    assert np.array_equal(out[1], [20.0, 20.0, 20.5, 50.0])


def test_interpolation_links():
    lo, hi, w = rf.interpolation_links([1, 2, 4, 6, 9], [2, 6])
    assert lo.tolist() == [1, 1, 1, 3, 3] and hi.tolist() == [1, 1, 3, 3, 3]
    assert w.tolist() == [0.0, 0.0, 0.5, 0.0, 0.0]


def test_sample_extras():
    ex = rf.sample_extras(np.array([10, 20]), np.array([5.0, np.nan], np.float32), np.array([False, True]),
                          start=10, moment=15, query_frame=31, fps=5.0, cfg=RefineConfig())
    assert ex.dtype == np.float32
    assert np.allclose(ex[0], [0.5, 0.0, 0.0, -0.1, 20 / 5 / 60, 0.0])
    assert np.allclose(ex[1], [0.0, 1.0, 0.2, 0.1, 10 / 5 / 60, 1.0])


def _crops(frames, boxes) -> CropFeatures:
    n = len(frames)
    return CropFeatures(frames=np.asarray(frames, np.int64), box=np.asarray(boxes, np.float32),
                        ctx=np.tile(np.float32([0, 0, 64, 64]), (n, 1)), image_wh=np.tile(np.float32([100, 80]), (n, 1)),
                        score=np.ones(n, np.float32), is_backward=np.zeros(n, bool),
                        ctx_cls=np.ones((n, D), np.float16), grid=np.ones((n, 16, D), np.float16),
                        sims=np.zeros((n, 3, 16, 16), np.float16))


def _query() -> QueryCropFeatures:
    return QueryCropFeatures(cls=np.ones(D, np.float32) / np.sqrt(D), mean=np.ones(D, np.float32) / np.sqrt(D))


def test_refine_track_anchors_interpolation_and_untouched_frames():
    box = (20.0, 20.0, 30.0, 40.0)
    boxes = {f: box for f in (1, 2, 3, 4, 5)}
    boxes[6] = None
    crops = _crops([2, 4, 9], [box, box, box])  # frame 9 is stored but not an answer frame
    head = ConstantHead([1.0, 0.0, 0.0, 0.0])  # dx = 0.1 box widths = 1 px
    out = rf.refine_track(head, crops, _query(), [1, 2, 3, 4, 5, 6], boxes, RefineConfig(), start=2, moment=4,
                          query_frame=10, fps=5.0)
    shifted = (21.0, 20.0, 31.0, 40.0)
    for f in (1, 2, 3, 4, 5):
        assert np.allclose(out[f], shifted, atol=1e-5)
    assert out[6] is None


def test_refine_track_zero_delta_and_anchorless():
    box = (20.0, 20.0, 30.0, 40.0)
    boxes = {1: box, 2: box, 3: box}
    zero = ConstantHead([0.0, 0.0, 0.0, 0.0])
    out = rf.refine_track(zero, _crops([2], [box]), _query(), [1, 2, 3], boxes, RefineConfig(), start=1, moment=2,
                          query_frame=5, fps=5.0)
    assert out[1] is None and out[3] is None
    assert out[2] == box  # the refined frame keeps its (unchanged) refined box
    none = rf.refine_track(zero, _crops([7], [box]), _query(), [1, 2], boxes, RefineConfig(), start=1, moment=2,
                           query_frame=9, fps=5.0)
    assert none == {1: None, 2: None}


def test_refine_track_rejects_foreign_crop_box():
    box = (20.0, 20.0, 30.0, 40.0)
    with pytest.raises(ValueError):
        rf.refine_track(ConstantHead([0.0] * 4), _crops([1], [(0.0, 0.0, 5.0, 5.0)]), _query(), [1], {1: box},
                        RefineConfig(), start=1, moment=1, query_frame=3, fps=5.0)


def test_refine_track_degenerate_box_never_moves():
    thin = (20.0, 20.0, 20.5, 40.0)
    out = rf.refine_track(ConstantHead([1.0, 0.0, 0.0, 0.0]), _crops([1], [thin]), _query(), [1, 2],
                          {1: thin, 2: thin}, RefineConfig(), start=1, moment=1, query_frame=4, fps=5.0)
    assert out == {1: None, 2: None}
