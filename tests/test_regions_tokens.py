import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from retain.config import RegionsConfig
from retain.regions.ren import grid_points
from retain.regions.tokens import FeatureEncoder, encode_tokens, point_cells, pool_tokens, token_cells

TINY = RegionsConfig(region_input=56, region_patch=14, feature_input=64, feature_patch=16, grid_prompts=4,
                     token_dim=8, query_grid=4, feature_batch=2)


class FakeFeatureModel(torch.nn.Module):
    """DINOv3-like: `last_hidden_state` = [class, registers..., patches] depending on each image's pixels."""

    def __init__(self, cfg, registers=4, model_type="dinov3_vit"):
        super().__init__()
        self.config = SimpleNamespace(model_type=model_type, patch_size=cfg.feature_patch, hidden_size=cfg.token_dim,
                                      num_register_tokens=registers)
        self.prefix, self.grid, self.dim, self.seen = 1 + registers, cfg.patch_grid, cfg.token_dim, []
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    def forward(self, pixel_values):
        self.seen.append(tuple(pixel_values.shape))
        b = pixel_values.shape[0]
        cells = self.grid * self.grid
        level = pixel_values.mean(dim=(1, 2, 3))[:, None, None]
        patches = level + torch.arange(cells * self.dim, dtype=torch.float32).view(1, cells, self.dim) / 7.0
        prefix = torch.full((b, self.prefix, self.dim), -99.0)
        return SimpleNamespace(last_hidden_state=torch.cat([prefix, patches.expand(b, -1, -1)], dim=1))


def test_point_cells_equals_patch_division_on_the_headline_grid():
    x = np.arange(518)
    pts = np.stack([x, x[::-1]], axis=1)
    cells = point_cells(pts, 37, 518)
    assert cells.tolist() == ((x // 14) * 37 + (x[::-1] // 14)).tolist()
    assert point_cells(np.array([[517, 517]]), 37, 518).tolist() == [36 * 37 + 36]


def test_point_cells_rejects_outside_points():
    with pytest.raises(ValueError):
        point_cells(np.array([[0, 518]]), 37, 518)


def test_token_cells_unique_cells_sorted_by_row():
    cfg = dataclasses.replace(TINY, grid_prompts=8)  # 8 x 8 prompts on a 4 x 4 cell grid
    labels = np.full((2, 64), -1, np.int16)
    labels[0, [0, 1, 9]] = 0  # prompts 0, 1 share a cell (unweighted: counted once)
    labels[0, 63] = 1
    labels[1, [2, 3]] = 0
    offsets = np.array([0, 2, 3], np.int64)
    cells_of = point_cells(grid_points(56, 8), 4, 56)
    assert cells_of[0] == cells_of[1]
    pairs = token_cells(labels, offsets, cfg)
    want = sorted({(0, int(cells_of[i])) for i in (0, 1, 9)} | {(1, int(cells_of[63]))}
                  | {(2, int(cells_of[i])) for i in (2, 3)})
    assert pairs.dtype == np.int64 and [tuple(r) for r in pairs.tolist()] == want
    assert len(pairs) == 3  # six labelled prompts, three unique (token, cell) pairs


def test_token_cells_fails_on_token_without_prompt_or_bad_label():
    labels = np.full((1, 16), -1, np.int16)
    labels[0, 0] = 0
    with pytest.raises(ValueError, match="no prompt"):
        token_cells(labels, np.array([0, 2]), TINY)
    labels[0, 1] = 2
    with pytest.raises(ValueError):
        token_cells(labels, np.array([0, 2]), TINY)
    with pytest.raises(ValueError):
        token_cells(np.zeros((1, 9), np.int16), np.array([0, 1]), TINY)


def test_pool_tokens_unweighted_mean_not_normalised():
    feats = torch.arange(12, dtype=torch.float32).view(4, 3)
    out = pool_tokens(feats, np.array([[0, 0], [0, 2], [1, 3]]), 2)
    assert torch.equal(out, torch.stack([(feats[0] + feats[2]) / 2, feats[3]]))
    with pytest.raises(ValueError):
        pool_tokens(feats, np.array([[0, 0]]), 2)


def test_feature_encoder_checks_config_and_strips_prefix():
    model = FakeFeatureModel(TINY)
    enc = FeatureEncoder(model, TINY)
    out = enc(torch.zeros((3, 20, 30, 3), dtype=torch.uint8))
    assert model.seen == [(3, 3, 64, 64)]  # squash to feature_input, channels first
    assert out.shape == (3, 16, 8) and out.dtype == torch.float32
    assert (out > -99).all()  # class + 4 register tokens removed
    with pytest.raises(ValueError):
        FeatureEncoder(FakeFeatureModel(TINY, model_type="vit"), TINY)


def test_feature_encoder_normalises_pixels():
    enc = FeatureEncoder(FakeFeatureModel(TINY, registers=0), TINY)
    white = enc(torch.full((1, 8, 8, 3), 255, dtype=torch.uint8))
    level = float(np.mean([(1 - m) / s for m, s in zip(TINY.pixel_mean, TINY.pixel_std)]))
    assert torch.allclose(white[0, 0, 0], torch.tensor(level), atol=1e-5)


def test_encode_tokens_matches_direct_mean_over_batches():
    rng = np.random.default_rng(0)
    t, p = 5, 16
    labels = np.full((t, p), -1, np.int16)
    counts = []
    for f in range(t):
        n = 1 + f % 3
        chosen = rng.permutation(p)[:2 * n]
        for k in range(n):
            labels[f, chosen[2 * k:2 * k + 2]] = k
        counts.append(n)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    frames = torch.from_numpy(rng.integers(0, 255, (t, 9, 11, 3), dtype=np.uint8))
    model = FakeFeatureModel(TINY)
    enc = FeatureEncoder(model, TINY)
    tokens = encode_tokens(frames, labels, offsets, enc, TINY)
    assert [s[0] for s in model.seen] == [2, 2, 1]  # feature_batch 2
    assert tokens.dtype == np.float16 and tokens.shape == (int(offsets[-1]), 8)
    feats = enc(frames).numpy()
    cells_of = point_cells(grid_points(56, 4), 4, 56)
    for f in range(t):
        for k in range(counts[f]):
            cells = np.unique(cells_of[labels[f] == k])
            want = feats[f, cells].mean(axis=0).astype(np.float16)
            np.testing.assert_allclose(tokens[offsets[f] + k].astype(np.float32), want.astype(np.float32),
                                       rtol=1e-3, atol=1e-3)


def test_encode_tokens_rejects_frame_count_mismatch():
    enc = FeatureEncoder(FakeFeatureModel(TINY), TINY)
    with pytest.raises(ValueError):
        encode_tokens(torch.zeros((2, 4, 4, 3), dtype=torch.uint8), np.full((1, 16), -1, np.int16),
                      np.array([0, 0]), enc, dataclasses.replace(TINY))
