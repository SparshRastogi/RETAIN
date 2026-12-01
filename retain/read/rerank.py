"""Learned re-ranker and the top-M candidates (spec read_rerank 2.4-2.5)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

from retain.read.features import FEATURE_NAMES

class RerankMLP(nn.Module):
    """Per-candidate MLP with a masked-mean context over the real candidates, then a linear score u_j."""

    def __init__(self, num_features: int, hidden: int, layers: int, dropout: float) -> None:
        super().__init__()
        if min(num_features, hidden, layers) < 1 or not 0 <= dropout < 1:
            raise ValueError(f"bad re-ranker config: num_features={num_features} hidden={hidden} layers={layers} "
                             f"dropout={dropout}")
        dims = [num_features] + [hidden] * layers
        blocks = [m for a, b in zip(dims, dims[1:]) for m in (nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout))]
        self.body = nn.Sequential(*blocks)
        self.head = nn.Linear(2 * hidden, 1)

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """features [B, N, F] standardised, mask bool [B, N] -> scores [B, N]."""
        h = self.body(features)
        m = mask[..., None].to(h.dtype)
        # Context = mean over the real candidates only (not over all N slots of the padded set).
        context = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(torch.cat([h, context[:, None, :].expand_as(h)], dim=-1)).squeeze(-1)


def _model_config(checkpoint: Mapping[str, Any]) -> tuple[int, int, float]:
    """(hidden, layers, dropout) of a re-ranker checkpoint.

    The paper checkpoint's config also records its training recipe (kind, target, loss, ...); only an MLP with the
    candidate context can be loaded.
    """
    config = checkpoint["config"]
    if config.get("kind", "mlp") != "mlp" or not config.get("context", True):
        raise ValueError(f"not a re-ranker MLP with context: {config}")
    missing = [key for key in ("hidden", "layers", "dropout") if key not in config]
    if missing:
        raise ValueError(f"re-ranker checkpoint config lacks {missing}: {config}")
    return int(config["hidden"]), int(config["layers"]), float(config["dropout"])


class Reranker:
    """A re-ranker with its training-set standardiser.

    `std` is as stored: a feature whose training std was below `read.std_floor` has std = inf and standardises to 0.
    """

    def __init__(self, model: RerankMLP, mean: np.ndarray, std: np.ndarray) -> None:
        mean_t = torch.as_tensor(np.asarray(mean), dtype=torch.float32)
        std_t = torch.as_tensor(np.asarray(std), dtype=torch.float32)
        width = model.body[0].in_features
        if mean_t.shape != (width,) or std_t.shape != (width,):
            raise ValueError(f"standardiser shapes {tuple(mean_t.shape)}, {tuple(std_t.shape)} != ({width},)")
        if not bool((std_t > 0).all()) or not bool(torch.isfinite(mean_t).all()):
            raise ValueError("standardiser needs finite means and positive stds (inf = a zeroed feature)")
        self.model = model.eval()
        self.mean = mean_t
        self.std = std_t

    @classmethod
    def load(cls, path: str | Path) -> "Reranker":
        """Load a re-ranker checkpoint ({config, state, mean, std, feature_names, ...})."""
        checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
        names = list(checkpoint["feature_names"])
        if names != list(FEATURE_NAMES):
            raise ValueError(f"{path}: re-ranker feature names differ from FEATURE_NAMES: {names}")
        hidden, layers, dropout = _model_config(checkpoint)
        model = RerankMLP(len(names), hidden, layers, dropout)
        model.load_state_dict(checkpoint["state"])
        return cls(model, torch.as_tensor(checkpoint["mean"]).numpy(), torch.as_tensor(checkpoint["std"]).numpy())

    def _standardise(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        z = (features - self.mean) / self.std
        return z * mask[..., None].to(z.dtype)

    def standardise(self, features: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """(x - mean) / std on real candidates, 0 on padding; an infinite std zeroes the feature (float32)."""
        x = torch.as_tensor(np.asarray(features, dtype=np.float32))
        return self._standardise(x, torch.as_tensor(np.asarray(mask, dtype=bool))).numpy()

    def scores(self, features: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """float64 [N] scores of one query on CPU (eval mode).

        Padding entries carry no meaning; `rerank_order` ignores them.
        """
        x = torch.as_tensor(np.asarray(features, dtype=np.float32))
        m = torch.as_tensor(np.asarray(mask, dtype=bool))
        if x.dim() != 2 or m.shape != x.shape[:1]:
            raise ValueError(f"need features [N, F] and mask [N], got {tuple(x.shape)} and {tuple(m.shape)}")
        with torch.no_grad():
            out = self.model(self._standardise(x, m)[None], m[None])[0]
        return out.double().numpy()


def rerank_order(scores: np.ndarray, mask: np.ndarray) -> list[int]:
    """Real candidate indices by descending score; ties keep the lower read index (stable)."""
    s = torch.as_tensor(np.asarray(scores, dtype=np.float64))
    m = torch.as_tensor(np.asarray(mask, dtype=bool))
    if s.shape != m.shape or s.dim() != 1:
        raise ValueError(f"need scores and mask of one shape [N], got {tuple(s.shape)} and {tuple(m.shape)}")
    order = torch.argsort(s.masked_fill(~m, -math.inf), descending=True, stable=True).tolist()
    return [int(i) for i in order if bool(m[i])]


def top_choices(order: list[int], num_choices: int) -> list[int]:
    """The first M entries of the order (fewer if there are fewer candidates)."""
    if num_choices < 1:
        raise ValueError(f"num_choices must be >= 1, got {num_choices}")
    return list(order[:num_choices])
