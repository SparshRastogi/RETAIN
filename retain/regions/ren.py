"""REN region proposals on DINOv2 patch maps and their merge into regions (spec regions 2.2-2.4).

The REN region encoder (github.com/savya08/REN, MIT) is reimplemented here for inference only; its weights are
downloaded from the authors' release. Module and parameter names follow REN so that its checkpoint loads unchanged.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import ContextManager

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from retain.config import RegionsConfig
from retain.types import RegionLayout

# Architecture of the released REN checkpoint (REN visual_query/config.yaml, section `ren`).
REN_HIDDEN = 1024
REN_LAYERS = 4
REN_HEADS = 8
REN_DROPOUT = 0.1
# DINOv2 ViT-L/14 block whose (normed) patch tokens prompt REN: the last of its 24 blocks.
BACKBONE_LAYER = 23
BACKBONE_HUB = "facebookresearch/dinov2"
BACKBONE_HUB_DIR = "facebookresearch_dinov2_main"


def grid_points(size: int, n: int) -> np.ndarray:
    """int [n * n, 2] (y, x) prompt points, `np.linspace(1, size - 2, n, dtype=int)` per axis, row-major."""
    if size < 3 or n < 1:
        raise ValueError(f"grid_points needs size >= 3 and n >= 1, got {size}, {n}")
    c = np.linspace(1, size - 2, n, dtype=int)  # truncation of linspace is part of the grid definition
    ys, xs = np.meshgrid(c, c, indexing="ij")
    return np.stack([ys.ravel(), xs.ravel()], axis=1).astype(np.int64)


def module_device(module: nn.Module) -> torch.device:
    """Device of the first parameter or buffer of `module` (CPU if it has none)."""
    for tensor in (*module.parameters(), *module.buffers()):
        return tensor.device
    return torch.device("cpu")


def squash_normalise(frames: torch.Tensor, size: int, cfg: RegionsConfig, device: torch.device) -> torch.Tensor:
    """uint8 [B, H, W, 3] -> fp32 [B, 3, size, size]: /255, antialiased bilinear squash, per-channel mean/std."""
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != torch.uint8:
        raise ValueError(f"frames must be uint8 [B, H, W, 3], got {frames.dtype} {tuple(frames.shape)}")
    x = frames.permute(0, 3, 1, 2).contiguous().to(device).float().div_(255.0)
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
    mean = torch.tensor(cfg.pixel_mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(cfg.pixel_std, device=device).view(1, 3, 1, 1)
    return (x - mean) / std


def autocast_bf16(device: torch.device) -> ContextManager:
    """bf16 autocast on CUDA (the reference numerics), a no-op elsewhere."""
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


# ----------------------------------------------------------------------------------------------------------------
# REN region encoder
# ----------------------------------------------------------------------------------------------------------------

def positional_encoding(h: int, w: int, gaussian: torch.Tensor) -> torch.Tensor:
    """Random-Fourier positional encoding of an h x w grid of pixel centres -> fp32 [D, h, w] (REN op order)."""
    grid = torch.ones((h, w), dtype=torch.float32)
    y_embed = (grid.cumsum(dim=0) - 0.5) / h
    x_embed = (grid.cumsum(dim=1) - 0.5) / w
    coords = 2 * torch.stack([x_embed, y_embed], dim=-1) - 1
    coords = 2 * np.pi * (coords @ gaussian)
    return torch.cat([torch.sin(coords), torch.cos(coords)], dim=-1).permute(2, 0, 1)


class AttentionLayer(nn.Module):
    """Multi-head cross-attention with per-head LayerNorm on queries and keys."""

    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError(f"hidden size {dim} must be a multiple of the head count {heads}")
        self.dim, self.heads = dim, heads
        self.q_proj, self.k_proj, self.v_proj = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.q_norm, self.k_norm = nn.LayerNorm(dim // heads), nn.LayerNorm(dim // heads)
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(dim, dim)
        self.scale = (dim // heads) ** -0.5

    def forward(self, q: torch.Tensor, kv: torch.Tensor, project_values: bool = True) -> torch.Tensor:
        b, nq, _ = q.shape
        nk = kv.shape[1]
        query = self.q_norm(self.q_proj(q).view(b, nq, self.heads, -1).transpose(1, 2))
        key = self.k_norm(self.k_proj(kv).view(b, nk, self.heads, -1).transpose(1, 2))
        value = (self.v_proj(kv) if project_values else kv).view(b, nk, self.heads, -1).transpose(1, 2)
        weights = self.dropout(F.softmax(torch.matmul(query, key.transpose(-2, -1)) * self.scale, dim=-1))
        out = torch.matmul(weights, value).transpose(1, 2).contiguous().view(b, nq, self.dim)
        return self.out_proj(out)


class MLPBlock(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.linear1, self.gelu, self.linear2 = nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        self.dropout = nn.Dropout(REN_DROPOUT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(self.gelu(self.linear1(x))))


class CrossAttentionBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.cross_attn = AttentionLayer(dim, heads, dropout)
        self.dropout = nn.Dropout(dropout)
        self.mlp_norm = nn.LayerNorm(dim)
        self.mlp = MLPBlock(dim, 2 * dim)
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, query: torch.Tensor, context: torch.Tensor, project_values: bool = True) -> torch.Tensor:
        x = self.dropout(self.cross_attn(self.query_norm(query), context, project_values)) + query
        return self.out_norm(self.mlp(self.mlp_norm(x))) + x


class RegionEncoder(nn.Module):
    """REN region encoder: point prompts cross-attend to a patch map; returns the last layer's prompt tokens."""

    def __init__(self, cfg: RegionsConfig, hidden: int = REN_HIDDEN, layers: int = REN_LAYERS,
                 heads: int = REN_HEADS) -> None:
        super().__init__()
        self.input_size = cfg.region_input
        grid = cfg.region_input // cfg.region_patch
        # The positional encodings are not in the checkpoint: REN draws them from a seeded generator on the CPU.
        generator = torch.Generator().manual_seed(cfg.positional_seed)
        gaussian = torch.randn((2, hidden // 2), generator=generator)
        self.location_embeddings = positional_encoding(cfg.region_input, cfg.region_input, gaussian)
        features = positional_encoding(grid, grid, gaussian).flatten(-2).permute(1, 0)
        self.register_buffer("feature_embeddings", features, persistent=False)
        self.prompt_proj = nn.Linear(hidden, hidden)
        self.region_attention_layers = nn.ModuleList(
            [CrossAttentionBlock(hidden, heads, REN_DROPOUT) for _ in range(layers)])
        # REN's projection head: loaded with the checkpoint, not used for the prompt tokens.
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, hidden)

    @classmethod
    def from_checkpoint(cls, path: str | Path, cfg: RegionsConfig, device: torch.device | str,
                        **architecture: int) -> "RegionEncoder":
        """Load the released REN checkpoint (key `region_encoder_state`); `architecture` overrides hidden/layers/heads."""
        checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or "region_encoder_state" not in checkpoint:
            raise ValueError(f"{path}: not a REN checkpoint (no 'region_encoder_state')")
        encoder = cls(cfg, **architecture)
        encoder.load_state_dict(checkpoint["region_encoder_state"], strict=True)
        return encoder.to(device).eval()

    @torch.inference_mode()
    def forward(self, patch_maps: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        """patch_maps fp32 [B, D, 37, 37], points [P, 2] (y, x) -> prompt tokens fp32 [B, P, D]."""
        b = patch_maps.shape[0]
        device = patch_maps.device
        kv = patch_maps.flatten(-2).permute(0, 2, 1) + self.feature_embeddings[None]
        pts = torch.as_tensor(points, dtype=torch.long).cpu()
        if pts.ndim != 2 or pts.shape[1] != 2 or (pts < 0).any() or (pts >= self.input_size).any():
            raise ValueError(f"points must be (y, x) ints inside the {self.input_size} px input")
        prompt = self.location_embeddings[:, pts[:, 0], pts[:, 1]].permute(1, 0)
        prompt = prompt[None].expand(b, -1, -1).contiguous().to(device)
        q = self.prompt_proj(prompt)
        last = len(self.region_attention_layers) - 1
        for i, layer in enumerate(self.region_attention_layers):
            q = q + prompt
            # The last layer attends to the raw patch features (no value projection): REN's `pred_tokens`.
            q = layer(q, kv, project_values=i != last)
        return q


# ----------------------------------------------------------------------------------------------------------------
# Region backbone (DINOv2 ViT-L/14)
# ----------------------------------------------------------------------------------------------------------------

def load_region_backbone(hub_dir: str | Path | None, device: torch.device | str) -> nn.Module:
    """DINOv2 ViT-L/14 from a local torch hub directory (or the official hub when None).

    `hub_dir` is a torch hub directory holding `facebookresearch_dinov2_main/` and `checkpoints/`.
    """
    if hub_dir is None:
        model = torch.hub.load(BACKBONE_HUB, "dinov2_vitl14")
    else:
        hub_dir = Path(hub_dir)
        repo = hub_dir / BACKBONE_HUB_DIR
        if not repo.is_dir():
            raise FileNotFoundError(f"{repo}: DINOv2 hub repository not found")
        torch.hub.set_dir(str(hub_dir))
        model = torch.hub.load(str(repo), "dinov2_vitl14", source="local")
    return model.eval().to(device)


@torch.inference_mode()
def backbone_patch_maps(frames: torch.Tensor, backbone: nn.Module, cfg: RegionsConfig) -> torch.Tensor:
    """uint8 [B, H, W, 3] -> fp32 [B, 37, 37, D] patch maps, rounded through float16 as stored by the reference."""
    device = module_device(backbone)
    x = squash_normalise(frames, cfg.region_input, cfg, device)
    with autocast_bf16(device):
        patches, _ = backbone.get_intermediate_layers(x, n=[BACKBONE_LAYER], return_class_token=True)[0]
    grid = cfg.region_input // cfg.region_patch
    maps = patches.float().reshape(x.shape[0], grid, grid, -1)
    # The reference stored the patch maps as float16 and REN read them back: the round trip is part of the method.
    half = maps.to(torch.float16)
    if not torch.isfinite(half).all():
        raise FloatingPointError("non-finite region-backbone patch features after the float16 cast")
    return half.float()


# ----------------------------------------------------------------------------------------------------------------
# Merge of prompt tokens into regions
# ----------------------------------------------------------------------------------------------------------------

def similarity_edges(tokens: torch.Tensor, threshold: float, chunk: int) -> tuple[np.ndarray, np.ndarray]:
    """Edges (i, j), i != j, of the graph cos(token_i, token_j) >= threshold, computed in row/column chunks.

    Off-diagonal chunk pairs are computed once (i < j) and mirrored, as in REN.
    """
    n = tokens.shape[0]
    feats = F.normalize(tokens.reshape(n, -1), p=2, dim=1)
    rows, cols = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)]
    for i in range(0, n, chunk):
        block = feats[i:i + chunk]
        for j in range(i, n, chunk):
            r, c = (torch.mm(block, feats[j:j + chunk].t()) >= threshold).nonzero(as_tuple=True)
            if i == j:
                keep = r != c
                r, c = r[keep], c[keep]
            r, c = (r + i).cpu().numpy(), (c + j).cpu().numpy()
            rows.append(r)
            cols.append(c)
            if i != j:
                rows.append(c)
                cols.append(r)
    return np.concatenate(rows), np.concatenate(cols)


def region_groups(tokens: torch.Tensor, cfg: RegionsConfig) -> list[np.ndarray]:
    """Connected components with >= min_group members: components in label order, members ascending."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    n = tokens.shape[0]
    r, c = similarity_edges(tokens, cfg.merge_similarity, cfg.similarity_chunk)
    adjacency = csr_matrix((np.ones(len(r), np.int64), (r, c)), shape=(n, n))
    _, labels = connected_components(csgraph=adjacency, directed=False, return_labels=True)
    order = np.argsort(labels, kind="stable")
    groups = np.split(order, np.cumsum(np.bincount(labels))[:-1])
    return [g for g in groups if len(g) >= cfg.min_group]


def merge_regions(prompt_tokens: torch.Tensor, points: np.ndarray, cfg: RegionsConfig) -> RegionLayout:
    """Join prompts with cosine >= merge_similarity into connected components; keep those with >= min_group.

    Region order = component label order; members ascending; representative point = member nearest (L2) the
    members' mean point (first on ties).
    """
    pts = torch.as_tensor(np.asarray(points), dtype=torch.long).cpu()
    if prompt_tokens.ndim != 2 or pts.shape != (prompt_tokens.shape[0], 2):
        raise ValueError(f"prompt tokens {tuple(prompt_tokens.shape)} do not match points {tuple(pts.shape)}")
    labels = np.full(prompt_tokens.shape[0], -1, dtype=np.int16)
    reps, sizes = [], []
    for g, members in enumerate(region_groups(prompt_tokens, cfg)):
        labels[members] = g
        member_pts = pts[torch.from_numpy(members)]
        spread = member_pts.float()
        nearest = (spread - spread.mean(0, keepdim=True)).norm(dim=1).argmin()  # first index on ties
        reps.append(member_pts[nearest].numpy())
        sizes.append(len(members))
    points_out = np.stack(reps).astype(np.int16) if reps else np.zeros((0, 2), np.int16)
    return RegionLayout(labels=labels, points=points_out, sizes=np.asarray(sizes, dtype=np.int16))


def propose_regions(frames: torch.Tensor, backbone: nn.Module, encoder: RegionEncoder,
                    cfg: RegionsConfig) -> list[RegionLayout]:
    """Regions of a batch of frames (uint8 [B, H, W, 3]).

    Frames are encoded in chunks of `backbone_batch` and prompted in chunks of `region_batch`; for results identical
    to the paper's cache, call it once per sampling phase (first the f % 5 == 0 frames, then the others).
    """
    points = grid_points(cfg.region_input, cfg.grid_prompts)
    maps = torch.cat([backbone_patch_maps(frames[i:i + cfg.backbone_batch], backbone, cfg)
                      for i in range(0, frames.shape[0], cfg.backbone_batch)])
    device = module_device(encoder)
    layouts: list[RegionLayout] = []
    for i in range(0, maps.shape[0], cfg.region_batch):
        tokens = encoder(maps[i:i + cfg.region_batch].to(device).permute(0, 3, 1, 2), torch.from_numpy(points))
        layouts += [merge_regions(t, points, cfg) for t in tokens]
    return layouts
