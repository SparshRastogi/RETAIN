"""Region tokens: DINOv3 patch features mean-pooled over each region's unique cells (spec regions 2.5)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from retain.config import RegionsConfig
from retain.regions.ren import autocast_bf16, grid_points, module_device, squash_normalise

FEATURE_MODEL_TYPE = "dinov3_vit"
MIN_TRANSFORMERS = (4, 56)


def point_cells(points: np.ndarray, grid: int, size: int) -> np.ndarray:
    """Flat cell index `r * grid + c` with `cell = min(floor((p + 0.5) * grid / size), grid - 1)` per axis."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if ((pts < 0) | (pts > size - 1)).any():
        raise ValueError(f"points outside the {size} px frame")
    rc = np.minimum(np.floor((pts + 0.5) * grid / size).astype(np.int64), grid - 1)
    return rc[:, 0] * grid + rc[:, 1]


def token_cells(labels: np.ndarray, offsets: np.ndarray, cfg: RegionsConfig) -> np.ndarray:
    """int64 [n_pairs, 2] unique (token row, cell) pairs of a clip; fails if a token has no prompt.

    Rows are token rows `offsets[t] + label - offsets[0]`, cells are frame-local; pairs are sorted by row, then cell.
    """
    offsets = np.asarray(offsets, dtype=np.int64)
    num_prompts = cfg.grid_prompts * cfg.grid_prompts
    if labels.ndim != 2 or labels.shape != (len(offsets) - 1, num_prompts):
        raise ValueError(f"labels {labels.shape} do not match {len(offsets) - 1} frames x {num_prompts} prompts")
    prompt_cell = point_cells(grid_points(cfg.region_input, cfg.grid_prompts), cfg.patch_grid, cfg.region_input)
    lab = labels.astype(np.int64)
    counts = np.diff(offsets)
    if (counts < 0).any() or (lab < -1).any() or (lab >= counts[:, None]).any():
        raise ValueError("a prompt label points outside its frame's regions")
    t_idx, p_idx = np.nonzero(lab >= 0)
    rows = lab[t_idx, p_idx] + offsets[t_idx] - offsets[0]
    n_cells = cfg.patch_grid * cfg.patch_grid
    key = np.unique(rows * n_cells + prompt_cell[p_idx])
    rows, cells = key // n_cells, key % n_cells
    num_tokens = int(offsets[-1] - offsets[0])
    missing = num_tokens - len(np.unique(rows))
    if missing:
        raise ValueError(f"{missing} region tokens have no prompt")
    return np.stack([rows, cells], axis=1)


def _transformers_version() -> tuple[int, int]:
    import transformers

    major, minor = transformers.__version__.split(".")[:2]
    return int(major), int(minor)


class FeatureEncoder(nn.Module):
    """DINOv3 ViT-L/16 at 592 x 592 (own preprocessing, not the Hub image processor)."""

    def __init__(self, model: nn.Module, cfg: RegionsConfig) -> None:
        super().__init__()
        config = model.config
        got = (getattr(config, "model_type", None), getattr(config, "patch_size", None),
               getattr(config, "hidden_size", None))
        want = (FEATURE_MODEL_TYPE, cfg.feature_patch, cfg.token_dim)
        if got != want:
            raise ValueError(f"feature model (model_type, patch, hidden) {got} != {want}")
        self.model = model
        self.cfg = cfg
        self.num_prefix = 1 + int(getattr(config, "num_register_tokens", 0))  # class + register tokens

    @classmethod
    def load(cls, source: str | Path | None, cfg: RegionsConfig, device: torch.device | str) -> "FeatureEncoder":
        """Load from a local snapshot or the Hub id `cfg.feature_model` (when `source` is None)."""
        if _transformers_version() < MIN_TRANSFORMERS:
            raise RuntimeError(f"the feature encoder needs transformers >= {'.'.join(map(str, MIN_TRANSFORMERS))}")
        from transformers import AutoModel

        model = AutoModel.from_pretrained(str(source or cfg.feature_model), dtype=torch.float32)
        return cls(model.eval(), cfg).to(device)

    @torch.inference_mode()
    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """uint8 [B, H, W, 3] -> fp32 [B, 37 * 37, D] patch features (class and register tokens removed)."""
        device = module_device(self.model)
        x = squash_normalise(frames, self.cfg.feature_input, self.cfg, device)
        with autocast_bf16(device):
            hidden = self.model(pixel_values=x).last_hidden_state
        want = (x.shape[0], self.num_prefix + self.cfg.patch_grid ** 2, self.cfg.token_dim)
        if tuple(hidden.shape) != want:
            raise ValueError(f"feature model output {tuple(hidden.shape)} != {want}")
        return hidden[:, self.num_prefix:].float()


@torch.inference_mode()
def pool_tokens(features: torch.Tensor, pairs: np.ndarray, num_tokens: int) -> torch.Tensor:
    """fp32 mean of `features` (flattened [B * cells, D]) over each token's cells -> [num_tokens, D], not normalised.

    `pairs` = int64 [n, 2] (token row, feature row) with both indices local to this call.
    """
    flat = features.float()
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    rows = torch.from_numpy(np.ascontiguousarray(pairs[:, 0])).to(flat.device)
    cols = torch.from_numpy(np.ascontiguousarray(pairs[:, 1])).to(flat.device)
    out = torch.zeros(num_tokens, flat.shape[1], device=flat.device).index_add_(0, rows, flat[cols])
    count = torch.zeros(num_tokens, device=flat.device).index_add_(0, rows, torch.ones_like(rows, dtype=torch.float32))
    if (count == 0).any():
        raise ValueError(f"{int((count == 0).sum())} tokens have no cell")
    return out / count[:, None]


def encode_tokens(frames: torch.Tensor, labels: np.ndarray, offsets: np.ndarray, encoder: FeatureEncoder,
                  cfg: RegionsConfig) -> np.ndarray:
    """float16 [N, D] region tokens of the given frames (rows follow `offsets`).

    Frames are encoded in chunks of `feature_batch` from the first given frame; for results identical to the paper's
    cache, pass whole clips (or chunks starting at multiples of `feature_batch`).
    """
    offsets = np.asarray(offsets, dtype=np.int64)
    if frames.shape[0] != len(offsets) - 1:
        raise ValueError(f"{frames.shape[0]} frames do not match {len(offsets) - 1} offsets frames")
    local = offsets - offsets[0]
    pairs = token_cells(labels, offsets, cfg)
    pair_frame = np.searchsorted(local, pairs[:, 0], side="right") - 1
    n_cells = cfg.patch_grid * cfg.patch_grid
    out = []
    for f0 in range(0, frames.shape[0], cfg.feature_batch):
        f1 = min(f0 + cfg.feature_batch, frames.shape[0])
        lo, hi = np.searchsorted(pairs[:, 0], [local[f0], local[f1]])
        batch_pairs = np.stack([pairs[lo:hi, 0] - local[f0], (pair_frame[lo:hi] - f0) * n_cells + pairs[lo:hi, 1]],
                               axis=1)
        feats = encoder(frames[f0:f1])
        out.append(pool_tokens(feats.reshape(-1, feats.shape[-1]), batch_pairs, int(local[f1] - local[f0])).half())
    tokens = torch.cat(out).cpu().numpy() if out else np.zeros((0, cfg.token_dim), np.float16)
    if not np.isfinite(tokens).all():
        raise FloatingPointError("non-finite region tokens")
    return tokens
