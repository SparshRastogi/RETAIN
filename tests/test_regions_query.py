from types import SimpleNamespace

import numpy as np
import pytest
import torch

from retain.config import RegionsConfig
from retain.regions.query import crop_box, crop_cells, cue_order, encode_query, query_cue
from retain.regions.ren import grid_points
from retain.regions.tokens import FeatureEncoder, point_cells
from retain.types import Query, VisualCrop

HEADLINE = RegionsConfig()


def _query(qid, clip, frame, **crop):
    vc = VisualCrop(frame_number=frame, **{"x": 10.0, "y": 20.0, "width": 30.0, "height": 40.0,
                                           "original_width": 1920, "original_height": 1080, **crop})
    return Query(qid=qid, clip_uid=clip, video_uid="v", annotation_index=0, query_set_key="1", query_frame=100,
                 visual_crop=vc)


def test_crop_box_scales_each_axis_by_size_over_original():
    vc = _query("q", "c", 0, x=1435.88, y=885.08, width=85.52, height=91.49).visual_crop
    box = crop_box(vc, 518)
    sx, sy = 518 / 1920.0, 518 / 1080.0
    assert box == (1435.88 * sx, 885.08 * sy, (1435.88 + 85.52) * sx, (885.08 + 91.49) * sy)
    assert np.allclose(box, (387.388, 424.511, 410.461, 468.392), atol=1e-3)  # index.json box_518 (rounded)
    with pytest.raises(ValueError):
        crop_box(_query("q", "c", 0, original_width=0).visual_crop, 518)


def test_crop_cells_inclusive_box_on_the_32_grid():
    c = np.linspace(1, 516, 32, dtype=int)
    box = (float(c[3]), float(c[5]), float(c[4]), float(c[5]))  # edges exactly on grid points
    cells, fallback = crop_cells(box, HEADLINE)
    pts = np.array([[c[5], c[3]], [c[5], c[4]]])
    assert not fallback
    assert cells.tolist() == sorted(set(point_cells(pts, 37, 518).tolist()))


def test_crop_cells_fallback_nearest_centre_first_on_tie():
    c = np.linspace(1, 516, 32, dtype=int)
    mid_x = (c[0] + c[1]) / 2  # equidistant from the first two grid columns
    cells, fallback = crop_cells((mid_x - 0.1, c[0] - 0.2, mid_x + 0.1, c[0] - 0.1), HEADLINE)
    assert fallback
    assert cells.tolist() == point_cells(np.array([[c[0], c[0]]]), 37, 518).tolist()


def test_crop_cells_are_unique_and_sorted():
    cells, fallback = crop_cells((0.0, 0.0, 517.0, 517.0), HEADLINE)
    assert not fallback and cells.tolist() == sorted(set(cells.tolist()))
    assert len(cells) == len(set(point_cells(grid_points(518, 32), 37, 518).tolist()))


def test_cue_order_groups_by_clip_and_crop_frame():
    qs = [_query("a:0:1", "a", 5), _query("a:0:2", "a", 9), _query("b:0:1", "b", 5), _query("a:1:1", "a", 5),
          _query("b:1:1", "b", 7), _query("a:1:2", "a", 9)]
    assert cue_order(qs) == ["a:0:1", "a:1:1", "a:0:2", "a:1:2", "b:0:1", "b:1:1"]


class FakeModel(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = SimpleNamespace(model_type="dinov3_vit", patch_size=cfg.feature_patch,
                                      hidden_size=cfg.token_dim, num_register_tokens=4)
        self.cells, self.dim = cfg.patch_grid ** 2, cfg.token_dim

    def forward(self, pixel_values):
        g = torch.Generator().manual_seed(3)
        feats = torch.randn((1, 5 + self.cells, self.dim), generator=g)
        return SimpleNamespace(last_hidden_state=feats.expand(pixel_values.shape[0], -1, -1))


def test_encode_query_unit_mean_over_crop_cells():
    cfg = RegionsConfig(region_input=56, region_patch=14, feature_input=64, feature_patch=16, grid_prompts=4,
                        token_dim=8, query_grid=4)
    enc = FeatureEncoder(FakeModel(cfg), cfg)
    q = _query("c:0:1", "c", 3, x=0.0, y=0.0, width=960.0, height=1080.0)
    frame = np.zeros((6, 8, 3), np.uint8)
    cue = encode_query(frame, q, enc, cfg)
    cells, _ = crop_cells(crop_box(q.visual_crop, 56), cfg)
    feats = enc(torch.from_numpy(frame)[None])[0]
    want = feats[torch.from_numpy(cells)].mean(0)
    assert cue.qid == "c:0:1" and cue.cue.dtype == np.float32 and cue.cue.shape == (8,)
    assert np.isclose(np.linalg.norm(cue.cue), 1.0, atol=1e-6)
    np.testing.assert_allclose(cue.cue, (want / want.norm()).numpy(), rtol=1e-5, atol=1e-6)
    assert cue.n_cells == len(cells) and not cue.fallback
    assert np.array_equal(query_cue(feats, q, cfg).cue, cue.cue)


def test_encode_query_takes_a_tensor_frame():
    cfg = RegionsConfig(region_input=56, region_patch=14, feature_input=64, feature_patch=16, grid_prompts=4,
                        token_dim=8, query_grid=4)
    enc = FeatureEncoder(FakeModel(cfg), cfg)
    q = _query("c:0:1", "c", 3)
    frame = np.random.default_rng(0).integers(0, 256, (6, 8, 3), dtype=np.uint8)
    assert np.array_equal(encode_query(torch.from_numpy(frame), q, enc, cfg).cue, encode_query(frame, q, enc, cfg).cue)
