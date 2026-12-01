import math

import numpy as np
import pytest
import torch

from retain.config import RefineConfig, RefineTrainConfig
from retain.read.refine import RefineHead
from retain.train.refine import (
    box_iou,
    decode_deltas,
    encode_deltas,
    head_loss,
    jitter,
    train_refine_head,
)

DIM, POOL, GRID = 8, 4, 4
CFG = RefineTrainConfig(hidden=16, epochs=3, batch=16)


def _set(seed, n):
    """Samples whose ground-truth box is the input box shifted right by 10 % of its width."""
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(10, 50, n)
    y0 = rng.uniform(10, 50, n)
    box = np.stack([x0, y0, x0 + 20, y0 + 20], 1).astype(np.float32)
    gt = box + np.array([2, 0, 2, 0], np.float32)
    gt[::5] = np.nan  # frames without a ground-truth box
    return {"ctx_cls": rng.standard_normal((n, DIM)).astype(np.float32),
            "grid": rng.standard_normal((n, POOL, DIM)).astype(np.float32),
            "sims": rng.standard_normal((n, 3, GRID, GRID)).astype(np.float32),
            "q_cls": rng.standard_normal((n, DIM)).astype(np.float32),
            "q_mean": rng.standard_normal((n, DIM)).astype(np.float32),
            "box": box, "ctx": np.tile(np.array([0, 0, 100, 100], np.float32), (n, 1)),
            "wh": np.tile(np.array([200, 150], np.float32), (n, 1)), "extra": np.zeros((n, 6), np.float32),
            "gt": gt}


def test_encode_decode_round_trip_and_clip():
    box = torch.tensor([[10.0, 10.0, 30.0, 50.0]])
    gt = torch.tensor([[12.0, 5.0, 40.0, 45.0]])
    d = encode_deltas(box, gt)
    assert torch.allclose(decode_deltas(box, d, None, math.inf), gt, atol=1e-5)
    big = decode_deltas(box, torch.tensor([[0.0, 0.0, 10.0, 0.0]]), torch.tensor([[100.0, 100.0]]), math.log(2))
    assert torch.allclose(big, torch.tensor([[0.0, 10.0, 40.0, 50.0]]))  # width doubled, clipped at 0


def test_box_iou_zero_union():
    a = torch.tensor([[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 5.0, 5.0]])
    b = torch.tensor([[5.0, 0.0, 15.0, 10.0], [5.0, 5.0, 5.0, 5.0]])
    assert box_iou(a, b).tolist() == pytest.approx([1 / 3, 0.0])


def test_jitter_probability_and_proper_boxes():
    box = torch.tensor([[10.0, 10.0, 30.0, 30.0], [10.0, 10.0, 10.5, 30.0]])
    wh = torch.tensor([[100.0, 100.0]] * 2)
    refine = RefineConfig()
    never = RefineTrainConfig(jitter_p=0.0)
    assert torch.equal(jitter(box, wh, never, refine, torch.Generator().manual_seed(0)), box)
    moved = jitter(box, wh, RefineTrainConfig(jitter_p=1.0), refine, torch.Generator().manual_seed(0))
    assert not torch.equal(moved[0], box[0]) and torch.equal(moved[1], box[1])  # an improper box never moves


def test_head_loss_regresses_only_overlapping_ground_truth():
    data = _set(0, 6)
    torch.manual_seed(0)
    head = RefineHead(hidden=8, dim=DIM, pool_cells=POOL, grid=GRID)
    b = {k: torch.from_numpy(v) for k, v in data.items()}
    refine = RefineConfig()
    cfg = RefineTrainConfig()
    out = head(b)
    has = ~torch.isnan(b["gt"][:, 0])
    accept = torch.nn.functional.binary_cross_entropy_with_logits(out[:, 4], has.float())  # IoU 0.82 >= 0.5
    deltas = out[has, :4] * head.dstd
    reg = torch.nn.functional.smooth_l1_loss(deltas / head.dstd,
                                             encode_deltas(b["box"][has], b["gt"][has]) / head.dstd)
    assert torch.allclose(head_loss(head, b, b["box"], cfg, refine), accept + reg)
    far = {**b, "gt": b["gt"] + 500}  # no overlap: accept loss only
    want = torch.nn.functional.binary_cross_entropy_with_logits(out[:, 4], torch.zeros(6))
    assert torch.allclose(head_loss(head, far, b["box"], cfg, refine), want)


def test_train_refine_head_selects_the_best_epoch_and_loads(tmp_path):
    train, hold = _set(1, 96), _set(2, 32)
    ckpt = train_refine_head(train, hold, CFG)
    losses = [h["holdout"] for h in ckpt["history"]]
    assert len(losses) == CFG.epochs and ckpt["selection"]["epoch"] == int(np.argmin(losses))
    assert ckpt["selection"]["holdout_loss"] == min(losses) and ckpt["cfg"]["hidden"] == 16
    path = tmp_path / "head.pt"
    torch.save(ckpt, path)
    head = RefineHead.load(path, grid=GRID)
    for k, v in ckpt["state"].items():
        assert torch.equal(head.state_dict()[k], v)
    again = train_refine_head(train, hold, CFG)
    assert all(torch.equal(again["state"][k], v) for k, v in ckpt["state"].items())


def test_train_refine_head_learns_the_shift():
    train, hold = _set(3, 512), _set(4, 64)
    cfg = RefineTrainConfig(hidden=32, epochs=8, batch=64, jitter_p=0.0)
    ckpt = train_refine_head(train, hold, cfg)
    head = RefineHead(hidden=32, dim=DIM, pool_cells=POOL, grid=GRID)
    head.load_state_dict(ckpt["state"])
    head.eval()
    with torch.no_grad():
        dx = head({k: torch.from_numpy(v) for k, v in hold.items()})[:, 0] * head.dstd[0]
    assert float(dx.mean()) == pytest.approx(0.1, abs=0.05)
    assert ckpt["history"][-1]["holdout"] < ckpt["history"][0]["holdout"]


def test_train_refine_head_rejects_incomplete_sets():
    train = _set(0, 8)
    with pytest.raises(ValueError, match="lacks"):
        train_refine_head({k: v for k, v in train.items() if k != "gt"}, train, CFG)
