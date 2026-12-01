import dataclasses

import numpy as np
import pytest
import torch

from retain.config import RegionsConfig
from retain.regions.ren import (
    RegionEncoder,
    backbone_patch_maps,
    grid_points,
    merge_regions,
    positional_encoding,
    propose_regions,
)

TINY = RegionsConfig(region_input=56, region_patch=14, feature_input=64, feature_patch=16, grid_prompts=4,
                     token_dim=8, query_grid=4, backbone_batch=2, region_batch=3)


class FakeBackbone(torch.nn.Module):
    """DINOv2-like: `get_intermediate_layers` -> ((patches [B, N, D], cls),); records the inputs it saw."""

    def __init__(self, dim=16, value=1.0 / 3.0):
        super().__init__()
        self.dim, self.value, self.seen = dim, value, []
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    def get_intermediate_layers(self, x, n, return_class_token):
        self.seen.append((tuple(x.shape), list(n), return_class_token))
        b, _, h, w = x.shape
        cells = (h // 14) * (w // 14)
        base = x.mean(dim=(1, 2, 3))[:, None, None]
        patches = self.value + base + torch.arange(cells * self.dim, dtype=torch.float32).view(1, cells, self.dim)
        return ((patches, torch.zeros(b, self.dim)),)


def test_grid_points_headline_grid():
    pts = grid_points(518, 48)
    c = np.linspace(1, 516, 48, dtype=int)
    assert pts.shape == (2304, 2)
    assert c[:4].tolist() == [1, 11, 22, 33] and c[-2:].tolist() == [505, 516]
    assert pts.tolist() == [[y, x] for y in c for x in c]  # (y, x), row-major
    assert grid_points(518, 32).shape == (1024, 2)


def test_positional_encoding_formula():
    g = torch.randn((2, 3), generator=torch.Generator().manual_seed(0))
    pe = positional_encoding(2, 3, g)
    assert pe.shape == (6, 2, 3)
    y, x = 1, 2
    u = torch.tensor([2 * (x + 0.5) / 3 - 1, 2 * (y + 0.5) / 2 - 1])
    arg = 2 * np.pi * (u @ g)
    assert torch.allclose(pe[:, y, x], torch.cat([torch.sin(arg), torch.cos(arg)]), atol=1e-6)


def test_region_encoder_state_dict_matches_ren_layout():
    enc = RegionEncoder(TINY, hidden=16, layers=2, heads=2)
    keys = set(enc.state_dict())
    assert "feature_embeddings" not in keys  # regenerated from the seed, never stored
    assert {"prompt_proj.weight", "out_norm.weight", "out_proj.bias",
            "region_attention_layers.1.cross_attn.k_norm.weight",
            "region_attention_layers.0.mlp.linear1.weight", "region_attention_layers.0.out_norm.bias"} <= keys
    assert len(keys) == 4 + 2 * 22 + 2
    assert enc.region_attention_layers[0].cross_attn.q_norm.weight.shape == (8,)


def test_region_encoder_embeddings_are_seeded():
    a, b = RegionEncoder(TINY, hidden=16, layers=1, heads=2), RegionEncoder(TINY, hidden=16, layers=1, heads=2)
    assert torch.equal(a.location_embeddings, b.location_embeddings)
    assert a.location_embeddings.shape == (16, 56, 56)
    assert torch.equal(a.feature_embeddings, positional_encoding(4, 4, torch.randn(
        (2, 8), generator=torch.Generator().manual_seed(42))).flatten(-2).permute(1, 0))


def test_region_encoder_returns_last_layer_tokens_without_value_projection():
    torch.manual_seed(0)
    enc = RegionEncoder(TINY, hidden=16, layers=2, heads=2).eval()
    maps = torch.randn(2, 16, 4, 4)
    pts = torch.from_numpy(grid_points(56, 4))
    out = enc(maps, pts)
    assert out.shape == (2, 16, 16) and out.dtype == torch.float32
    with torch.no_grad():
        enc.region_attention_layers[1].cross_attn.v_proj.weight.add_(1.0)
        enc.out_proj.weight.add_(1.0)
    assert torch.equal(enc(maps, pts), out)  # last-layer value projection and output head are unused
    with torch.no_grad():
        enc.region_attention_layers[0].cross_attn.v_proj.weight.add_(1.0)
    assert not torch.equal(enc(maps, pts), out)


def test_region_encoder_rejects_points_outside_input():
    enc = RegionEncoder(TINY, hidden=16, layers=1, heads=2)
    with pytest.raises(ValueError):
        enc(torch.zeros(1, 16, 4, 4), torch.tensor([[0, 56]]))


def test_from_checkpoint_loads_region_encoder_state(tmp_path):
    torch.manual_seed(1)
    src = RegionEncoder(TINY, hidden=16, layers=2, heads=2)
    path = tmp_path / "ren.pth"
    torch.save({"epoch": 1, "region_encoder_state": src.state_dict()}, path)
    loaded = RegionEncoder.from_checkpoint(path, TINY, "cpu", hidden=16, layers=2, heads=2)
    assert not loaded.training
    maps, pts = torch.randn(1, 16, 4, 4), torch.from_numpy(grid_points(56, 4))
    assert torch.equal(loaded(maps, pts), src.eval()(maps, pts))
    with pytest.raises(RuntimeError):  # the default (released) architecture does not fit the tiny weights
        RegionEncoder.from_checkpoint(path, TINY, "cpu")
    torch.save({"weights": {}}, tmp_path / "bad.pth")
    with pytest.raises(ValueError):
        RegionEncoder.from_checkpoint(tmp_path / "bad.pth", TINY, "cpu")


def test_backbone_patch_maps_round_through_float16():
    backbone = FakeBackbone(dim=16)
    frames = torch.full((3, 20, 30, 3), 128, dtype=torch.uint8)
    maps = backbone_patch_maps(frames, backbone, TINY)
    assert backbone.seen == [((3, 3, 56, 56), [23], True)]
    assert maps.shape == (3, 4, 4, 16) and maps.dtype == torch.float32
    assert torch.equal(maps, maps.half().float())
    raw = backbone.get_intermediate_layers(
        torch.zeros(1, 3, 56, 56), [23], True)[0][0]
    assert not torch.equal(raw.half().float(), raw)  # the fake values really are rounded


def test_backbone_patch_maps_fail_on_float16_overflow():
    with pytest.raises(FloatingPointError):
        backbone_patch_maps(torch.zeros((1, 8, 8, 3), dtype=torch.uint8), FakeBackbone(value=1e6), TINY)


def test_backbone_patch_maps_reject_bad_frames():
    with pytest.raises(ValueError):
        backbone_patch_maps(torch.zeros((1, 3, 8, 8), dtype=torch.uint8), FakeBackbone(), TINY)


def _tokens(groups, n):
    """Members of a group share one direction (different norms); every other prompt has its own direction."""
    tokens = torch.zeros(n, n + len(groups))
    for i in range(n):
        tokens[i, len(groups) + i] = 1.0
    for g, members in enumerate(groups):
        for m in members:
            tokens[m] = 0.0
            tokens[m, g] = 1.0 + 0.1 * m
    return tokens


def _cfg(**changes):
    return dataclasses.replace(TINY, **changes)


def test_merge_regions_components_order_and_min_group():
    pts = grid_points(56, 3)  # 9 prompts
    tokens = _tokens([[2, 5, 7], [0, 8], [4]], 9)
    layout = merge_regions(tokens, pts, _cfg(min_group=2))
    # component order = label order (the one holding prompt 0 first); singletons dropped
    assert layout.labels.dtype == np.int16 and layout.labels.tolist() == [0, -1, 1, -1, -1, 1, -1, 1, 0]
    assert layout.sizes.dtype == np.int16 and layout.sizes.tolist() == [2, 3]
    assert layout.points.dtype == np.int16 and layout.points.shape == (2, 2)
    assert merge_regions(tokens, pts, _cfg(min_group=1)).sizes.tolist() \
        == [2, 1, 3, 1, 1, 1]


def test_merge_regions_representative_point_nearest_mean_first_on_tie():
    pts = np.array([[0, 0], [0, 10], [0, 20], [30, 30]])
    tokens = _tokens([[0, 1, 2]], 4)
    layout = merge_regions(tokens, pts, _cfg(min_group=2))
    assert layout.points.tolist() == [[0, 10]]  # the middle member, not the mean
    tie = merge_regions(_tokens([[0, 2]], 4), pts, _cfg(min_group=2))
    assert tie.points.tolist() == [[0, 0]]  # both at distance 10: the first member


def test_merge_regions_threshold_is_inclusive_and_chunking_preserves_groups():
    n = 7
    a = torch.tensor([1.0, 0.0])
    b = torch.tensor([0.975, (1 - 0.975 ** 2) ** 0.5])  # cos(a, b) == 0.975 (to fp32)
    tokens = torch.stack([a, torch.tensor([0.0, -1.0]), b, torch.tensor([-1.0, 0.0]), a, torch.tensor([-1.0, 0.1]),
                          torch.tensor([0.0, -1.0])])
    pts = grid_points(56, 3)[:n]
    cos = float(torch.nn.functional.cosine_similarity(a, b, dim=0))
    whole = merge_regions(tokens, pts, _cfg(min_group=2, similarity_chunk=64))
    for chunk in (1, 2, 3):
        chunked = merge_regions(tokens, pts, _cfg(min_group=2, similarity_chunk=chunk))
        assert chunked.labels.tolist() == whole.labels.tolist()
    if cos >= 0.975:
        assert whole.labels[0] == whole.labels[2] == whole.labels[4]
    assert whole.labels[1] == whole.labels[6] and whole.labels[3] == whole.labels[5]


def test_merge_regions_no_region():
    layout = merge_regions(torch.eye(4), grid_points(56, 2), TINY)
    assert layout.labels.tolist() == [-1] * 4 and layout.points.shape == (0, 2) and layout.sizes.shape == (0,)


def test_propose_regions_batches_and_returns_one_layout_per_frame():
    torch.manual_seed(0)
    backbone = FakeBackbone(dim=16)
    enc = RegionEncoder(TINY, hidden=16, layers=1, heads=2).eval()
    frames = torch.randint(0, 255, (5, 10, 12, 3), dtype=torch.uint8)
    layouts = propose_regions(frames, backbone, enc, TINY)
    assert [s[0][0] for s in backbone.seen] == [2, 2, 1]  # backbone_batch 2
    assert len(layouts) == 5
    assert all(lay.labels.shape == (16,) for lay in layouts)
