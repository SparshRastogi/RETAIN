"""Stored crops of a slot track and box refinement from them (spec read_select_refine_conf 2.5-2.7).

A slot keeps context crops of at most C of its tracked frames (stride doubling over its boxed frames before the
query). Each crop is stored as a small JPEG and re-encoded by a frozen DINOv2 encoder at query time. The refinement
head moves the tracked box of every stored answer frame; every other answer frame takes the box delta interpolated in
frame index between its neighbouring refined frames, decoded on its own tracked box.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from retain.config import RefineConfig, RegionsConfig, SelectConfig
from retain.types import Box, CropFeatures, QueryCropFeatures, VisualCrop

GEOMETRY_INPUTS = 4 + 2 + 4 + 2 + 6
"""Box in crop units, log box size, box in image units, two query cosines, six sample scalars."""
QUERY_MIN_SIDE = 2
"""Smallest side of the visual-crop box in pixels."""


# ----------------------------------------------------------------------------------------------------------------
# Stored frames and crops
# ----------------------------------------------------------------------------------------------------------------

def kept_positions(n: int, cap: int) -> list[int]:
    """Positions of at most `cap` items kept out of `n` by stride doubling.

    Online, a slot keeps every s-th frame (s = 1 at first) and doubles s whenever more than `cap` are kept; the end
    state is 0, s, 2s, ... with s the smallest power of two giving at most `cap` positions.
    """
    if cap < 1:
        raise ValueError(f"crop cap must be >= 1, got {cap}")
    stride = 1
    while -(-n // stride) > cap:
        stride *= 2
    return list(range(0, n, stride))


def context_box(box: Box, image_wh: tuple[int, int], cfg: SelectConfig) -> Box:
    """Square of side clip(context_scale * max(w, h), min_context, short image side) on the box, shifted inside."""
    if cfg.context_scale < 1.0:
        raise ValueError(f"context scale must be >= 1, got {cfg.context_scale}")
    w = max(float(box[2]) - float(box[0]), 1.0)
    h = max(float(box[3]) - float(box[1]), 1.0)
    side = min(max(cfg.context_scale * max(w, h), float(cfg.min_context)), float(min(image_wh)))
    cx, cy = float(box[0]) + w / 2, float(box[1]) + h / 2
    x0 = min(max(cx - side / 2, 0.0), float(image_wh[0]) - side)
    y0 = min(max(cy - side / 2, 0.0), float(image_wh[1]) - side)
    return (x0, y0, x0 + side, y0 + side)


def crop_contexts(frame: np.ndarray, boxes: Sequence[Box], size: int) -> np.ndarray:
    """uint8 [n, size, size, 3] bilinear crops (roi_align, aligned, sampling ratio 2) of boxes of one frame.

    Only the union of the boxes plus 2 px is converted to float, as in the reference; the result depends on that
    union through float32 rounding of the shifted box coordinates, so crops of one frame are taken together.
    """
    from torchvision.ops import roi_align

    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"frame must be uint8 [H, W, 3], got {frame.dtype} {frame.shape}")
    if not len(boxes):
        return np.zeros((0, size, size, 3), dtype=np.uint8)
    h, w = frame.shape[:2]
    x0 = max(int(math.floor(min(b[0] for b in boxes))) - 2, 0)
    y0 = max(int(math.floor(min(b[1] for b in boxes))) - 2, 0)
    x1 = min(int(math.ceil(max(b[2] for b in boxes))) + 2, w)
    y1 = min(int(math.ceil(max(b[3] for b in boxes))) + 2, h)
    image = torch.from_numpy(np.ascontiguousarray(frame)).permute(2, 0, 1)
    x = image[:, y0:y1, x0:x1].float().div_(255.0).unsqueeze(0)
    rois = torch.tensor([[0.0, b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0] for b in boxes], dtype=torch.float32)
    out = roi_align(x, rois, output_size=(size, size), spatial_scale=1.0, sampling_ratio=2, aligned=True)
    out = out.mul_(255.0).round_().clamp_(0, 255).to(torch.uint8)
    return out.permute(0, 2, 3, 1).contiguous().numpy()


def crop_context(frame: np.ndarray, ctx: Box, cfg: SelectConfig) -> np.ndarray:
    """uint8 [crop_size, crop_size, 3] crop with roi_align (aligned, sampling ratio 2)."""
    return crop_contexts(frame, [ctx], cfg.crop_size)[0]


def _span(start: float, length: float, scale: float, size: int) -> tuple[int, int]:
    lo = min(max(0, int(start * scale)), size - QUERY_MIN_SIDE)
    return lo, min(size, max(lo + QUERY_MIN_SIDE, int((start + length) * scale)))


def query_crop_box(crop: VisualCrop, image_wh: tuple[int, int]) -> Box:
    """Integer visual-crop box in the pixels of the frame read, clamped to it, at least 2 px per side."""
    width, height = int(image_wh[0]), int(image_wh[1])
    if width < QUERY_MIN_SIDE or height < QUERY_MIN_SIDE:
        raise ValueError(f"image too small for a visual crop: {width} x {height}")
    y0, y1 = _span(crop.y, crop.height, height / crop.original_height, height)
    x0, x1 = _span(crop.x, crop.width, width / crop.original_width, width)
    return (float(x0), float(y0), float(x1), float(y1))


def crop_query(frame: np.ndarray, crop: VisualCrop, cfg: SelectConfig) -> np.ndarray:
    """uint8 [crop_size, crop_size, 3] visual crop of its frame (kept raw, never JPEG-compressed)."""
    box = query_crop_box(crop, (frame.shape[1], frame.shape[0]))
    return crop_contexts(frame, [box], cfg.crop_size)[0]


def jpeg_encode(crop: np.ndarray, cfg: SelectConfig) -> bytes:
    """Stored bytes of a crop: bilinear resize to crop_store_size, JPEG at crop_jpeg_quality (PIL 4:2:0)."""
    from PIL import Image

    image = Image.fromarray(np.ascontiguousarray(crop))
    side = cfg.crop_store_size
    if image.size != (side, side):
        image = image.resize((side, side), Image.BILINEAR)
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=cfg.crop_jpeg_quality)
    return out.getvalue()


def jpeg_decode(blob: bytes, cfg: SelectConfig) -> np.ndarray:
    """uint8 [crop_size, crop_size, 3] crop decoded from stored bytes and resized back (bilinear)."""
    from PIL import Image

    image = Image.open(io.BytesIO(blob)).convert("RGB")
    side = cfg.crop_size
    if image.size != (side, side):
        image = image.resize((side, side), Image.BILINEAR)
    return np.asarray(image, dtype=np.uint8).copy()


def jpeg_roundtrip(crop: np.ndarray, cfg: SelectConfig) -> np.ndarray:
    """Stored form of a crop: bilinear resize to crop_store_size, JPEG at crop_jpeg_quality, decoded and resized
    back to crop_size."""
    return jpeg_decode(jpeg_encode(crop, cfg), cfg)


# ----------------------------------------------------------------------------------------------------------------
# Crop encoder
# ----------------------------------------------------------------------------------------------------------------

class CropEncoder(nn.Module):
    """DINOv2 ViT-L/14 crop encoder: CLS, 4 x 4 pooled grid and query-similarity maps.

    `backbone` is any module with DINOv2's `get_intermediate_layers(x, n, return_class_token)`.
    """

    def __init__(self, backbone: nn.Module, layer: int, pixel_mean: Sequence[float],
                 pixel_std: Sequence[float]) -> None:
        super().__init__()
        self.backbone = backbone.eval()
        self.layer = int(layer)
        self.register_buffer("pixel_mean", torch.tensor(tuple(pixel_mean), dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("pixel_std", torch.tensor(tuple(pixel_std), dtype=torch.float32).view(1, 3, 1, 1))

    @classmethod
    def load(cls, hub_dir: str | Path | None, device: torch.device | str,
             cfg: SelectConfig | None = None, regions: RegionsConfig | None = None) -> "CropEncoder":
        """Load the encoder from a local torch hub checkout of DINOv2, or from its official repository."""
        cfg = cfg or SelectConfig()
        regions = regions or RegionsConfig()
        if hub_dir is not None:
            backbone = torch.hub.load(str(hub_dir), cfg.crop_encoder, source="local")
        else:
            backbone = torch.hub.load("facebookresearch/dinov2", cfg.crop_encoder)
        return cls(backbone, cfg.crop_encoder_layer, regions.pixel_mean, regions.pixel_std).to(device)

    @property
    def device(self) -> torch.device:
        return self.pixel_mean.device

    @torch.inference_mode()
    def tokens(self, crops: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """(CLS fp32 [n, D], patch tokens fp32 [n, P, D]) of uint8 [n, S, S, 3] crops (bf16 autocast on CUDA)."""
        if crops.dtype != np.uint8 or crops.ndim != 4 or crops.shape[3] != 3:
            raise ValueError(f"crops must be uint8 [n, S, S, 3], got {crops.dtype} {crops.shape}")
        u8 = torch.from_numpy(np.ascontiguousarray(crops)).permute(0, 3, 1, 2).to(self.device)
        x = (u8.float() / 255.0 - self.pixel_mean) / self.pixel_std
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            patches, cls = self.backbone.get_intermediate_layers(x, n=[self.layer], return_class_token=True)[0]
        return cls.float(), patches.float()

    def encode(self, crops: np.ndarray, query: QueryCropFeatures, cfg: SelectConfig) -> dict[str, np.ndarray]:
        """Float16 `ctx_cls` [n, D], `grid` [n, 16, D], `sims` [n, 3, 16, 16]."""
        if query.patches is None:
            raise ValueError("encoding context crops needs the query's patch tokens (QueryCropFeatures.patches)")
        q = {k: torch.as_tensor(np.asarray(v, dtype=np.float32), device=self.device)
             for k, v in (("mean", query.mean), ("cls", query.cls), ("patches", query.patches))}
        outs = []
        for lo in range(0, len(crops), cfg.encode_batch):
            cls, patches = self.tokens(crops[lo:lo + cfg.encode_batch])
            outs.append(_reduce(cls, patches, q, cfg.grid_pool))
        if not outs:
            raise ValueError("no crops to encode")
        return {k: torch.cat([o[k] for o in outs]).numpy() for k in ("ctx_cls", "grid", "sims")}

    def encode_query(self, crop: np.ndarray) -> QueryCropFeatures:
        """Unit CLS and unit mean patch token (float16-rounded, as cached) and the unit patch tokens."""
        cls, patches = self.tokens(crop[None])
        unit_cls = F.normalize(cls[0], dim=-1)
        unit_mean = F.normalize(patches[0].mean(0), dim=-1)
        return QueryCropFeatures(cls=unit_cls.half().float().cpu().numpy(),
                                 mean=unit_mean.half().float().cpu().numpy(),
                                 patches=F.normalize(patches[0], dim=-1).cpu().numpy())


def _reduce(cls: torch.Tensor, patches: torch.Tensor, q: Mapping[str, torch.Tensor], pool: int) -> dict:
    """Stored per-crop features: CLS, pooled grid and the three query-similarity maps, float16 on CPU."""
    n, p2, d = patches.shape
    g = int(round(p2 ** 0.5))
    pn = F.normalize(patches, dim=-1)
    q_mean, q_cls = q["mean"].expand(n, d), q["cls"].expand(n, d)
    q_patches = q["patches"].expand(n, *q["patches"].shape)
    sims = torch.stack([pn @ q_mean.unsqueeze(-1), pn @ q_cls.unsqueeze(-1),
                        torch.einsum("npd,nqd->npq", pn, q_patches).amax(-1, keepdim=True)], 1)
    grid = F.adaptive_avg_pool2d(patches.transpose(1, 2).reshape(n, d, g, g), pool).flatten(2).transpose(1, 2)
    return {"ctx_cls": cls.half().cpu(), "grid": grid.half().cpu(), "sims": sims.reshape(n, 3, g, g).half().cpu()}


# ----------------------------------------------------------------------------------------------------------------
# Refinement head
# ----------------------------------------------------------------------------------------------------------------

def _proper(box: torch.Tensor, min_side: float) -> torch.Tensor:
    return ((box[:, 2] - box[:, 0]) >= min_side) & ((box[:, 3] - box[:, 1]) >= min_side)


def box_mask(rel: torch.Tensor, g: int) -> torch.Tensor:
    """[B, 1, g, g] cell coverage of boxes given in crop units ([0, 1] = the crop)."""
    edges = torch.arange(g, device=rel.device, dtype=rel.dtype) / g

    def cover(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (torch.minimum(b[:, None], edges + 1 / g) - torch.maximum(a[:, None], edges)).clamp(min=0) * g

    return (cover(rel[:, 1], rel[:, 3])[:, :, None] * cover(rel[:, 0], rel[:, 2])[:, None, :]).unsqueeze(1)


class RefineHead(nn.Module):
    """Refinement head: box deltas Delta and an accept logit from crop features and box geometry."""

    def __init__(self, hidden: int = 512, dim: int = 1024, pool_cells: int = 16, grid: int = 16,
                 delta_std: Sequence[float] = RefineConfig().delta_std) -> None:
        super().__init__()
        self.grid = grid
        self.cnn = nn.Sequential(nn.Conv2d(4, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 64, 3, stride=2, padding=1),
                                 nn.ReLU(), nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(), nn.Flatten())
        n_cnn = 64 * math.ceil(grid / 4) ** 2
        self.grid_proj = nn.Linear(dim, 32)
        self.vec = nn.Linear(4 * dim, 512)
        self.mlp = nn.Sequential(nn.Linear(n_cnn + 32 * pool_cells + 512 + GEOMETRY_INPUTS, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 5))
        # part of the checkpoint's state; inference scales by RefineConfig.delta_std (same values)
        self.register_buffer("dstd", torch.tensor(tuple(delta_std), dtype=torch.float32))

    @classmethod
    def load(cls, path: str | Path, grid: int = 16) -> "RefineHead":
        """Load a refinement-head checkpoint ({state, cfg, ...}); `grid` = patch side of the encoded crops."""
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(ckpt, dict) or "state" not in ckpt or "cfg" not in ckpt:
            raise ValueError(f"{path}: not a refinement-head checkpoint (needs 'state' and 'cfg')")
        state = ckpt["state"]
        dim = int(state["grid_proj.weight"].shape[1])
        n_in = int(state["mlp.0.weight"].shape[1])
        rest = n_in - 64 * math.ceil(grid / 4) ** 2 - 512 - GEOMETRY_INPUTS
        if rest <= 0 or rest % 32:
            raise ValueError(f"{path}: input width {n_in} does not fit a {grid} x {grid} patch grid")
        head = cls(hidden=int(ckpt["cfg"]["hidden"]), dim=dim, pool_cells=rest // 32, grid=grid)
        head.load_state_dict(state)
        return head.eval()

    def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """-> [B, 5]: four deltas (before delta_std scaling) and the accept logit, at the boxes `batch["box"]`."""
        box, ctx = batch["box"], batch["ctx"]
        side = (ctx[:, 2] - ctx[:, 0]).clamp(min=1.0)[:, None]
        rel = (box - ctx[:, [0, 1, 0, 1]]) / side
        spatial = self.cnn(torch.cat([batch["sims"], box_mask(rel.clamp(-0.5, 1.5), self.grid)], 1))
        grid = F.relu(self.grid_proj(batch["grid"])).flatten(1)
        c, qc, qm = (F.normalize(batch[k], dim=-1) for k in ("ctx_cls", "q_cls", "q_mean"))
        vec = F.relu(self.vec(torch.cat([c, qc, qm, c * qc], 1)))
        wh = (box[:, 2:] - box[:, :2]).clamp(min=1.0)
        geo = torch.cat([rel, torch.log(wh / side), box / torch.cat([batch["wh"], batch["wh"]], 1),
                         (c * qc).sum(1, keepdim=True), (c * qm).sum(1, keepdim=True), batch["extra"]], 1)
        return self.mlp(torch.cat([spatial, grid, vec, geo], 1))


def decode_box(box: torch.Tensor, deltas: torch.Tensor, image_wh: torch.Tensor, cfg: RefineConfig) -> torch.Tensor:
    """Apply scaled deltas with the log-size clamp and clip to the image."""
    d = deltas * torch.tensor(cfg.delta_std, dtype=deltas.dtype, device=deltas.device)
    w, h = box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]
    cx, cy = box[:, 0] + w / 2 + d[:, 0] * w, box[:, 1] + h / 2 + d[:, 1] * h
    limit = cfg.max_log_size
    nw = w * torch.exp(d[:, 2].clamp(-limit, limit))
    nh = h * torch.exp(d[:, 3].clamp(-limit, limit))
    out = torch.stack([cx - nw / 2, cy - nh / 2, cx + nw / 2, cy + nh / 2], 1)
    return torch.minimum(out.clamp(min=0.0), torch.cat([image_wh, image_wh], 1))


@torch.no_grad()
def refine_boxes(head: RefineHead, batch: Mapping[str, torch.Tensor], cfg: RefineConfig) -> np.ndarray:
    """float32 [S, 4] boxes after `cfg.iterations` steps (CPU float32, batches of `cfg.batch`).

    Boxes with a side below min_side never move; a step that collapses a box keeps the previous box.
    """
    head.eval()
    n = int(batch["box"].shape[0])
    out = []
    for idx in torch.arange(n).split(cfg.batch):
        b = {k: v[idx].float() for k, v in batch.items()}
        cur = b["box"]
        movable = _proper(cur, cfg.min_side)[:, None]
        for _ in range(cfg.iterations):
            prev = cur
            moved = decode_box(cur, head({**b, "box": cur})[:, :4], b["wh"], cfg)
            cur = torch.where(movable, moved, cur)
            cur = torch.where(_proper(cur, cfg.min_side)[:, None], cur, prev)
        out.append(cur)
    return torch.cat(out).numpy() if out else np.zeros((0, 4), dtype=np.float32)


# ----------------------------------------------------------------------------------------------------------------
# Refinement of one answer under the crop cap
# ----------------------------------------------------------------------------------------------------------------

def sample_extras(frames: np.ndarray, score: np.ndarray, is_backward: np.ndarray, start: int, moment: int,
                  query_frame: int, fps: float, cfg: RefineConfig) -> np.ndarray:
    """float32 [n, 6]: tracker score / 10 (NaN -> 0), score missing, time from the track start and from the
    moment (/ 10 s), time to the query (/ 60 s), backward flag."""
    frames = np.asarray(frames, dtype=np.int64)
    score = np.asarray(score, dtype=np.float32)
    return np.stack([np.nan_to_num(score / cfg.score_scale), np.isnan(score).astype(np.float32),
                     (frames - start) / fps / cfg.time_scale_sec, (frames - moment) / fps / cfg.time_scale_sec,
                     (query_frame - 1 - frames) / fps / cfg.query_time_scale_sec,
                     np.asarray(is_backward).astype(np.float32)], 1).astype(np.float32)


def head_batch(crops: CropFeatures, query: QueryCropFeatures, rows: Sequence[int], extra: np.ndarray) -> dict:
    """Float32 input tensors of the head for the given crop rows."""
    rows = np.asarray(rows, dtype=np.int64)
    n = len(rows)

    def tensor(a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.array(a, dtype=np.float32))

    q_cls = np.broadcast_to(np.asarray(query.cls, dtype=np.float32), (n, len(query.cls)))
    q_mean = np.broadcast_to(np.asarray(query.mean, dtype=np.float32), (n, len(query.mean)))
    return {"ctx_cls": tensor(crops.ctx_cls[rows]), "grid": tensor(crops.grid[rows]), "sims": tensor(crops.sims[rows]),
            "q_cls": tensor(q_cls), "q_mean": tensor(q_mean), "box": tensor(crops.box[rows]),
            "ctx": tensor(crops.ctx[rows]), "wh": tensor(crops.image_wh[rows]), "extra": tensor(extra)}


def _proper_np(b: np.ndarray, min_side: float) -> np.ndarray:
    return ((b[:, 2] - b[:, 0]) >= min_side) & ((b[:, 3] - b[:, 1]) >= min_side)


def _encode_np(b0: np.ndarray, bk: np.ndarray) -> np.ndarray:
    w, h = b0[:, 2] - b0[:, 0], b0[:, 3] - b0[:, 1]
    gw, gh = bk[:, 2] - bk[:, 0], bk[:, 3] - bk[:, 1]
    return np.stack([(bk[:, 0] + gw / 2 - b0[:, 0] - w / 2) / w, (bk[:, 1] + gh / 2 - b0[:, 1] - h / 2) / h,
                     np.log(gw / w), np.log(gh / h)], 1)


def _decode_np(b0: np.ndarray, d: np.ndarray, wh: np.ndarray, limit: float) -> np.ndarray:
    w, h = b0[:, 2] - b0[:, 0], b0[:, 3] - b0[:, 1]
    cx, cy = b0[:, 0] + w / 2 + d[:, 0] * w, b0[:, 1] + h / 2 + d[:, 1] * h
    nw = w * np.exp(np.clip(d[:, 2], -limit, limit))
    nh = h * np.exp(np.clip(d[:, 3], -limit, limit))
    out = np.stack([cx - nw / 2, cy - nh / 2, cx + nw / 2, cy + nh / 2], 1)
    return np.minimum(np.maximum(out, 0.0), np.concatenate([wh, wh], 1))


def interpolation_links(frames: Sequence[int], anchors: Sequence[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(lo, hi, w) per sorted frame: the delta is (1 - w) * delta[lo] + w * delta[hi] over the anchor positions.

    Anchors link to themselves; frames before the first anchor take its delta, after the last one the last's.
    """
    pos = {f: i for i, f in enumerate(frames)}
    lo, hi, w = np.zeros(len(frames), np.int64), np.zeros(len(frames), np.int64), np.zeros(len(frames))
    nxt = 0
    for i, f in enumerate(frames):
        while nxt < len(anchors) and anchors[nxt] <= f:
            nxt += 1
        left = anchors[nxt - 1] if nxt else None
        right = anchors[nxt] if nxt < len(anchors) else None
        if left is not None and (left == f or right is None):
            lo[i] = hi[i] = pos[left]
        elif left is None:
            lo[i] = hi[i] = pos[right]
        else:
            lo[i], hi[i] = pos[left], pos[right]
            w[i] = (f - left) / (right - left)
    return lo, hi, w


def _anchor_rows(crops: CropFeatures, samples: Sequence[int], boxes: Mapping[int, Optional[Box]]) -> dict[int, int]:
    """{answer frame: crop row} of the stored crops on answer frames; their boxes must be the tracked ones."""
    rows = {}
    for row, f in enumerate(np.asarray(crops.frames).tolist()):
        if f in rows:
            raise ValueError(f"stored crops hold frame {f} twice")
        rows[int(f)] = row
    anchors = {f: rows[f] for f in samples if f in rows}
    for f, row in anchors.items():
        if not np.allclose(crops.box[row], boxes[f], atol=1e-3):
            raise ValueError(f"frame {f}: stored crop box {crops.box[row].tolist()} != tracked box {boxes[f]}")
    return anchors


def refine_track(head: RefineHead, crops: CropFeatures, query: QueryCropFeatures, answer_frames: Sequence[int],
                 boxes: Mapping[int, Optional[Box]], cfg: RefineConfig, *, start: int, moment: int,
                 query_frame: int, fps: float) -> dict[int, Optional[Box]]:
    """Refined boxes of an answer: kept frames refined by the head, other answer frames get the delta
    interpolated in frame index between neighbouring refined frames, decoded on their own box.

    `crops` are the candidate's stored crops (`retain.read.verify.stored_frames`); `boxes` the tracked boxes of the
    answer in tracker px; `start`, `moment` of its track. Returns per answer frame the refined box (tracker px), or
    None where the tracked box (or the missing box) stays.
    """
    samples = sorted(int(f) for f in answer_frames if boxes.get(int(f)) is not None)
    out: dict[int, Optional[Box]] = {int(f): None for f in answer_frames}
    anchors = _anchor_rows(crops, samples, boxes)
    if not anchors:
        return out
    rows = [anchors[f] for f in sorted(anchors)]
    extra = sample_extras(crops.frames[rows], crops.score[rows], crops.is_backward[rows], start, moment, query_frame,
                          fps, cfg)
    refined = refine_boxes(head, head_batch(crops, query, rows, extra), cfg)
    wh = np.asarray(crops.image_wh[rows[0]], dtype=np.float32)
    box0 = np.asarray([boxes[f] for f in samples], dtype=np.float32)
    final, applied = _cap_apply(samples, sorted(anchors), box0, refined, wh, cfg)
    for f, b, a in zip(samples, final, applied):
        if a:
            out[f] = tuple(float(v) for v in b)
    return out


def _cap_apply(samples: list[int], anchors: list[int], box0: np.ndarray, refined: np.ndarray, wh: np.ndarray,
               cfg: RefineConfig) -> tuple[np.ndarray, np.ndarray]:
    """(float32 boxes [S, 4], applied [S]) of the samples: anchors take their refined box, the others the
    interpolated delta of the anchors' corrections (zero delta: not applied)."""
    b0 = box0.astype(np.float64)
    kept = np.isin(np.asarray(samples), np.asarray(anchors))
    bk = b0.copy()
    bk[kept] = refined.astype(np.float64)
    movable = _proper_np(b0, cfg.min_side)
    ok = kept & movable & _proper_np(bk, cfg.min_side)
    delta = np.zeros((len(b0), 4))
    if ok.any():
        delta[ok] = _encode_np(b0[ok], bk[ok])
    lo, hi, w = interpolation_links(samples, anchors)
    dd = (1.0 - w[:, None]) * delta[lo] + w[:, None] * delta[hi]
    free = ~kept
    move = free & np.any(dd != 0.0, axis=1) & movable
    out = np.where(movable[:, None], bk, b0)
    out[free] = b0[free]
    if move.any():
        dec = _decode_np(b0[move], dd[move], np.broadcast_to(wh.astype(np.float64), (int(move.sum()), 2)),
                         cfg.max_log_size)
        good = _proper_np(dec, cfg.min_side)
        idx = np.flatnonzero(move)
        out[idx[good]] = dec[good]
        move[idx[~good]] = False
    return out.astype(np.float32), np.where(kept, movable, move)
