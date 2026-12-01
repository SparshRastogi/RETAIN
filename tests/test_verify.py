import numpy as np
import pytest
import torch

from retain.config import SelectConfig
from retain.read import verify as vf
from retain.types import CropFeatures, QueryCropFeatures, TrackRecord, TrackStep

D = 6


def _record(forward, backward) -> TrackRecord:
    return TrackRecord(key="k", buffer_floor=0, moment=10, horizon=30, start=forward[0][0], token_row=0,
                       image_wh=(100, 80), forward=tuple(TrackStep(f, b, 1.0) for f, b in forward),
                       backward=tuple(TrackStep(f, b, 2.0) for f, b in backward))


def test_stored_frames_boxed_before_query_with_cap():
    box = (1.0, 1.0, 5.0, 5.0)
    rec = _record([(10, box), (11, None), (12, box), (13, box), (14, box)], [(9, box), (8, box), (7, None)])
    assert vf.stored_frames(rec, 14, 8) == [8, 9, 10, 12, 13]
    assert vf.stored_frames(rec, 14, 3) == [8, 10, 13]
    assert vf.stored_frames(rec, 8, 8) == []
    steps = vf.visited_steps(rec)
    assert steps[9] == (box, 2.0, True) and steps[10][2] is False


def test_box_cells_inside_and_nearest_fallback():
    cells = vf.box_cells((0, 0, 50, 50), (0, 0, 100, 100), 4)
    assert cells.sum() == 4 and cells[:2, :2].all()
    tiny = vf.box_cells((80, 10, 81, 11), (0, 0, 100, 100), 4)
    assert tiny.sum() == 1 and tiny[0, 3]


def _crops(n: int, rng) -> CropFeatures:
    return CropFeatures(frames=np.arange(n, dtype=np.int64), box=np.tile(np.float32([10, 10, 40, 40]), (n, 1)),
                        ctx=np.tile(np.float32([0, 0, 60, 60]), (n, 1)), image_wh=np.tile(np.float32([100, 80]), (n, 1)),
                        score=np.array([np.nan] + [3.0] * (n - 1), np.float32), is_backward=np.arange(n) % 2 == 1,
                        ctx_cls=rng.normal(size=(n, D)).astype(np.float16),
                        grid=rng.normal(size=(n, 16, D)).astype(np.float16),
                        sims=rng.uniform(-1, 1, size=(n, 3, 16, 16)).astype(np.float16))


def test_crop_inputs_columns():
    rng = np.random.default_rng(0)
    crops = _crops(3, rng)
    q = QueryCropFeatures(cls=rng.normal(size=D).astype(np.float32), mean=rng.normal(size=D).astype(np.float32))
    x = vf.crop_inputs(crops, q)
    assert x.shape == (3, 2 * D + len(vf.CROP_SCALARS)) and x.dtype == np.float32
    c = crops.ctx_cls.astype(np.float64)
    cos = (c / np.linalg.norm(c, axis=1, keepdims=True)) @ (q.cls / np.linalg.norm(q.cls))
    assert np.allclose(x[:, 2 * D], cos, atol=1e-6)
    assert x[0, 2 * D + 9] == 0.0 and x[1, 2 * D + 9] == 3.0  # NaN tracker score -> 0
    assert x[:, -1].tolist() == [0.0, 1.0, 0.0]
    assert np.allclose(x[:, 2 * D + 8], 900 / 3600)  # box_frac
    empty = vf.crop_inputs(_crops(0, rng), q)
    assert empty.shape == (0, 2 * D + 11)


def test_verifier_net_padding_does_not_change_logit():
    torch.manual_seed(0)
    net = vf.VerifierNet(4, (5, 3), 0.2).eval()
    x = torch.randn(1, 2, 4)
    padded = torch.cat([x, torch.zeros(1, 1, 4)], 1)
    a = net(x, torch.ones(1, 2, dtype=torch.bool))
    b = net(padded, torch.tensor([[True, True, False]]))
    assert torch.allclose(a, b)


def _bundle(d_in: int = 4) -> dict:
    torch.manual_seed(1)
    net = vf.VerifierNet(d_in, (5, 3), 0.2)
    return {"state": {k: v.numpy() for k, v in net.state_dict().items()}, "mean": np.full(d_in, 0.5, np.float32),
            "std": np.full(d_in, 2.0, np.float32), "d_in": d_in, "cfg": {"h1": 5, "h2": 3, "dropout": 0.2}, "cap": 2}


def test_verifier_logits_match_net_and_skip_empty():
    bundle = _bundle()
    ver = vf.Verifier.from_bundle(bundle, SelectConfig(verify_batch=1))
    rng = np.random.default_rng(0)
    a = rng.normal(size=(3, 4)).astype(np.float32)
    out = ver.logits([a, np.zeros((0, 4), np.float32)])
    x = torch.from_numpy(((a[:2] - 0.5) / 2.0)[None])
    want = ver.net(x, torch.ones(1, 2, dtype=torch.bool)).item()  # capped at 2 crops
    assert out[1] == 0.0 and np.isclose(out[0], want)
    bad = {**bundle, "std": np.zeros(4, np.float32)}
    with pytest.raises(ValueError):
        vf.Verifier.from_bundle(bad)
    with pytest.raises(ValueError):
        vf.Verifier.from_bundle({"state": {}})


def test_verifier_columns_gap_ignores_candidates_without_crops():
    cols = vf.verifier_columns(np.array([1.0, 3.0, 9.0]), np.array([2, 1, 0]))
    assert cols.tolist() == [[1.0, -2.0, 2.0], [3.0, 2.0, 1.0], [0.0, 0.0, 0.0]]
    alone = vf.verifier_columns(np.array([1.5, 0.0]), np.array([4, 0]))
    assert alone.tolist() == [[1.5, 0.0, 4.0], [0.0, 0.0, 0.0]]
    with pytest.raises(ValueError):
        vf.verifier_columns(np.zeros(2), np.zeros(3))
