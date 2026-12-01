"""Confidence of an answer and the final response (spec read_select_refine_conf 2.4, 2.8).

The confidence is a rank average: each member's score is mapped to its quantile among the member's training scores,
the quantiles are averaged over the members, and a tiny multiple of the mean standardised member score breaks ties.
It scores the chosen answer before refinement; refinement changes boxes only.
"""

from __future__ import annotations

import contextlib
import sys
import types
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence

import numpy as np

from retain.config import ConfidenceConfig
from retain.types import NO_BOX, Box, Response, Window

FAMILIES = ("gbt", "mlp", "lambda_gbt")
BUNDLE_MODULE = "VideoMemory.vq2d.own_conf_rank"
"""Module path pickled in the released confidence bundle (it was written by the research code)."""


class LambdaTrees:
    """Pairwise ranking trees: score = sum over rounds of lr x the leaf value of each tree."""

    def __init__(self, lr: float, trees: Sequence[Any], values: Sequence[np.ndarray]) -> None:
        if len(trees) != len(values):
            raise ValueError("every ranking tree needs its leaf values")
        self.lr = float(lr)
        self.trees = list(trees)
        self.values = [np.asarray(v, dtype=np.float64) for v in values]

    def predict(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=np.float64)
        s = np.zeros(len(x))
        for tree, vals in zip(self.trees, self.values):
            s = s + self.lr * vals[tree.apply(x)]
        return s


def mlp_logit(model: Any, features: np.ndarray) -> np.ndarray:
    """Pre-sigmoid output of a binary MLPClassifier with ReLU hidden layers."""
    if model.activation != "relu" or model.out_activation_ != "logistic":
        raise ValueError(f"needs relu hidden / logistic output, got {model.activation} / {model.out_activation_}")
    a = np.asarray(features, dtype=np.float64)
    for w, b in zip(model.coefs_[:-1], model.intercepts_[:-1]):
        a = np.maximum(a @ w + b, 0.0)
    return (a @ model.coefs_[-1] + model.intercepts_[-1])[:, 0]


def member_scores(model: object, family: str, features: np.ndarray) -> np.ndarray:
    """Raw member score: decision function (gbt), pre-sigmoid logit (mlp) or ranking prediction (lambda_gbt)."""
    if family == "gbt":
        out = model.decision_function(features)
    elif family == "mlp":
        out = mlp_logit(model, features)
    elif family == "lambda_gbt":
        out = model.predict(features)
    else:
        raise ValueError(f"unknown confidence member {family!r} (known {FAMILIES})")
    return np.asarray(out, dtype=np.float64)


def apply_quantiles(knots: np.ndarray, probs: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Mean training quantile of each score (linear between the knots; 0.5 for a single knot)."""
    if len(knots) == 1:
        return np.full(len(scores), 0.5)
    return np.interp(np.asarray(scores, dtype=np.float64), knots, probs)


class _StoredRankAverage:
    """Stand-in for the pickled rank-average class of the released bundle (attributes only)."""


class _StoredLambdaGBT:
    """Stand-in for the pickled ranking-tree class of the released bundle (attributes only)."""


@contextlib.contextmanager
def _bundle_classes() -> Iterator[None]:
    """Resolve the class paths pickled in the released confidence bundle to attribute-only stand-ins.

    This is the one adapter for that file format.
    """
    legacy = BUNDLE_MODULE
    parts = legacy.split(".")
    names = tuple(".".join(parts[:i + 1]) for i in range(len(parts)))
    saved = {n: sys.modules.get(n) for n in names}
    module = types.ModuleType(legacy)
    module.RankAverage, module.LambdaGBT = _StoredRankAverage, _StoredLambdaGBT
    sys.modules.update({n: types.ModuleType(n) for n in names[:-1]})
    sys.modules[legacy] = module
    try:
        yield
    finally:
        for n, m in saved.items():
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m


def _member(family: str, model: Any) -> Any:
    if family == "lambda_gbt":
        if isinstance(model, LambdaTrees):
            return model
        if not isinstance(model, _StoredLambdaGBT):
            raise ValueError("lambda_gbt member is not a stored ranking-tree model")
        return LambdaTrees(model.lr, model.trees, model.values)
    return model


class RankAverage:
    """Mean over members of each member score mapped to its training-score quantile, plus a z-score tie-break."""

    def __init__(self, members: Sequence[tuple[str, Any]], maps: Sequence[tuple], mean: np.ndarray, std: np.ndarray,
                 names: Sequence[str], cfg: ConfidenceConfig) -> None:
        if [f for f, _ in members] != list(cfg.members):
            raise ValueError(f"members {[f for f, _ in members]} differ from the configured {list(cfg.members)}")
        if len(maps) != len(members):
            raise ValueError("every member needs its quantile map")
        for (knots, probs), _ in maps:
            if len(knots) != len(probs) or len(knots) > cfg.quantiles or np.any(np.diff(knots) <= 0):
                raise ValueError("a quantile map must have increasing knots, at most `quantiles` of them")
        self.members = list(members)
        self.maps = [((np.asarray(k, dtype=np.float64), np.asarray(p, dtype=np.float64)), (float(mu), float(sd)))
                     for (k, p), (mu, sd) in maps]
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)
        self._names = tuple(names)
        self.tie_weight = cfg.tie_weight

    @classmethod
    def load(cls, path: str | Path, cfg: ConfidenceConfig) -> "RankAverage":
        """Load the confidence bundle (members, quantile knots, member z-score stats, standardiser): the paper's
        bundle or one written by `retain.train.confidence.train_confidence`."""
        import joblib

        with _bundle_classes():
            bundle = joblib.load(path)
        missing = [k for k in ("model", "mean", "std", "feature_names") if k not in bundle]
        if missing:
            raise ValueError(f"{path}: confidence bundle lacks {missing}")
        model = bundle["model"]
        if isinstance(model, Mapping):  # written by retain.train.confidence
            stored, maps = model["members"], model["maps"]
        elif isinstance(model, _StoredRankAverage):
            stored, maps = model.members, model.maps
        else:
            raise ValueError(f"{path}: the confidence model is not a rank average")
        members = [(f, _member(f, m)) for f, _, m in stored]
        return cls(members, maps, bundle["mean"], bundle["std"], bundle["feature_names"], cfg)

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self._names

    def score(self, features: np.ndarray) -> np.ndarray:
        """float64 [n] confidence of n answers (raw feature rows, standardised inside)."""
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(self._names):
            raise ValueError(f"features {x.shape} do not have {len(self._names)} columns")
        if not len(x):
            return np.zeros(0)
        x = (x - self.mean) / self.std
        scores = [member_scores(m, f, x) for f, m in self.members]
        q = np.mean([apply_quantiles(k, p, s) for ((k, p), _), s in zip(self.maps, scores)], axis=0)
        z = np.mean([(s - mu) / sd for (_, (mu, sd)), s in zip(self.maps, scores)], axis=0)
        return q + self.tie_weight * z


def assemble_response(qid: str, boxes: dict[int, Optional[Box]], scale: tuple[float, float], score: float,
                      window: Window | None = None) -> Response:
    """Response over every frame of the answer window, boxes scaled to annotation px, NO_BOX where missing.

    The window is the first..last frame of `boxes` unless given (an answer without a kept box keeps its
    observation window); no boxes and no window give an empty track.
    """
    if window is None and not boxes:
        return Response(qid=qid, track=(), score=float(score))
    lo, hi = (window.lo, window.hi) if window is not None else (min(boxes), max(boxes))
    if lo > hi:
        raise ValueError(f"empty answer window [{lo}, {hi}]")
    sx, sy = float(scale[0]), float(scale[1])
    track = []
    for f in range(int(lo), int(hi) + 1):
        b = boxes.get(f)
        track.append((f, *((b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy) if b is not None else NO_BOX)))
    return Response(qid=qid, track=tuple(track), score=float(score))
