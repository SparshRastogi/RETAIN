"""Locations of data, caches and weights, read from `configs/paths.yaml` (template `configs/paths.example.yaml`)."""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml

PATHS_ENV = "RETAIN_PATHS"
"""Environment variable that may point at the paths file."""
DEFAULT_PATHS = Path("configs") / "paths.yaml"
"""Paths file looked up relative to the working directory when nothing else is given."""


class PathsError(ValueError):
    """Raised when the paths file is invalid or a required location is not set."""


@dataclass(frozen=True)
class DataPaths:
    annotations: Path | None = None
    """Directory with `vq_train.json` and `vq_val.json`."""
    frames_train: Path | None = None
    """Frame tree `<clip_uid>/frame_%07d.jpg` of the training clips."""
    frames_val: Path | None = None
    """Frame tree of the validation clips."""
    split: Path | None = None
    """Train / held-out split file."""


@dataclass(frozen=True)
class CachePaths:
    regions_train: Path | None = None
    regions_val: Path | None = None
    queries_train: Path | None = None
    queries_val: Path | None = None
    crops_train: Path | None = None
    crops_val: Path | None = None
    tracks_val: Path | None = None


@dataclass(frozen=True)
class WeightPaths:
    region_encoder: Path | None = None
    region_backbone: Path | None = None
    feature_encoder: Path | None = None
    tracker: Path | None = None
    reranker: Path | None = None
    chooser: Path | None = None
    refine_head: Path | None = None
    confidence: Path | None = None


@dataclass(frozen=True)
class Paths:
    data: DataPaths = field(default_factory=DataPaths)
    cache: CachePaths = field(default_factory=CachePaths)
    weights: WeightPaths = field(default_factory=WeightPaths)
    outputs: Path | None = None

    def require(self, dotted: str) -> Path:
        """Return a location such as `"weights.tracker"`, raising if it is not set."""
        value: Any = self
        for part in dotted.split("."):
            if not dataclasses.is_dataclass(value) or part not in {f.name for f in dataclasses.fields(value)}:
                raise PathsError(f"unknown path entry {dotted!r}")
            value = getattr(value, part)
        if dataclasses.is_dataclass(value):
            raise PathsError(f"{dotted!r} is a section, not a path")
        if value is None:
            raise PathsError(f"path {dotted!r} is not set; add it to configs/paths.yaml")
        return value


def _resolve(value: Any, base: Path, where: str) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise PathsError(f"{where}: expected a non-empty string or null, got {value!r}")
    path = Path(os.path.expandvars(value)).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def _section(cls: type, data: Any, base: Path, where: str) -> Any:
    if data is None:
        return cls()
    if not isinstance(data, Mapping):
        raise PathsError(f"{where}: expected a mapping, got {type(data).__name__}")
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:
        raise PathsError(f"{where}: unknown keys {unknown}")
    return cls(**{key: _resolve(value, base, f"{where}.{key}") for key, value in data.items()})


def paths_from_dict(data: Mapping[str, Any] | None, base: Path) -> Paths:
    """Build `Paths` from a mapping; relative entries are resolved against `base`."""
    data = {} if data is None else data
    if not isinstance(data, Mapping):
        raise PathsError(f"paths: expected a mapping, got {type(data).__name__}")
    unknown = sorted(set(data) - {"data", "cache", "weights", "outputs"})
    if unknown:
        raise PathsError(f"paths: unknown keys {unknown}")
    return Paths(
        data=_section(DataPaths, data.get("data"), base, "data"),
        cache=_section(CachePaths, data.get("cache"), base, "cache"),
        weights=_section(WeightPaths, data.get("weights"), base, "weights"),
        outputs=_resolve(data.get("outputs"), base, "outputs"),
    )


def find_paths_file(path: str | Path | None = None) -> Path:
    """The paths file: the argument, else `$RETAIN_PATHS`, else `configs/paths.yaml` in the working directory."""
    candidate = Path(path) if path is not None else Path(os.environ.get(PATHS_ENV, DEFAULT_PATHS))
    if not candidate.is_file():
        raise PathsError(f"paths file {candidate} not found; copy configs/paths.example.yaml to configs/paths.yaml")
    return candidate


def load_paths(path: str | Path | None = None) -> Paths:
    """Load the paths file (see `find_paths_file`)."""
    file = find_paths_file(path)
    try:
        data = yaml.safe_load(file.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise PathsError(f"{file}: invalid YAML: {error}") from None
    return paths_from_dict(data, file.resolve().parent)


__all__ = ["PATHS_ENV", "DEFAULT_PATHS", "PathsError", "DataPaths", "CachePaths", "WeightPaths", "Paths",
           "paths_from_dict", "find_paths_file", "load_paths"]
