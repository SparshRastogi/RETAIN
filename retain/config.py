"""Configuration of RETAIN: frozen dataclasses for every knob plus a validating YAML loader.

The defaults are the values behind the paper's headline result (K = 2048); `configs/retain_k2048.yaml` lists the
same values explicitly. Paper symbols are given in the field docstrings.
"""

from __future__ import annotations

import dataclasses
import math
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml


class ConfigError(ValueError):
    """Raised when a configuration file or mapping is invalid."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


@dataclass(frozen=True)
class FramesConfig:
    """Frame indexing and the write-frame rule."""

    source_fps: float = 5.0
    """Frame rate of the annotation frame index (frames per second)."""
    write_period: int = 5
    """Period of the write rule: a frame f is written iff `f % write_period in write_phases`."""
    write_phases: tuple[int, ...] = (0, 2)
    """Phases of the write rule; (0, 2) with period 5 gives exactly 2 writes per second."""
    jpeg_quality: int = 95
    """JPEG quality of extracted frames."""

    def __post_init__(self) -> None:
        _check(self.source_fps > 0, "frames.source_fps must be > 0")
        _check(self.write_period >= 1, "frames.write_period must be >= 1")
        _check(len(self.write_phases) > 0, "frames.write_phases must not be empty")
        _check(all(0 <= p < self.write_period for p in self.write_phases),
               "frames.write_phases must lie in [0, write_period)")
        _check(len(set(self.write_phases)) == len(self.write_phases), "frames.write_phases must be distinct")
        _check(1 <= self.jpeg_quality <= 100, "frames.jpeg_quality must be in [1, 100]")

    @property
    def write_fps(self) -> float:
        """Write rate in frames per second."""
        return self.source_fps * len(self.write_phases) / self.write_period


@dataclass(frozen=True)
class RegionsConfig:
    """Object regions (REN on DINOv2) and region tokens (DINOv3 mean over each region)."""

    region_backbone: str = "dinov2_vitl14"
    """Backbone whose patch maps prompt the REN region encoder."""
    region_input: int = 518
    """Square input size of the region backbone (pixels, anisotropic resize)."""
    region_patch: int = 14
    """Patch size of the region backbone."""
    grid_prompts: int = 48
    """Side of the point-prompt grid (48 x 48 prompts per frame)."""
    merge_similarity: float = 0.975
    """Cosine threshold above which prompt tokens are joined into one region."""
    min_group: int = 2
    """Minimum number of prompts in a kept region."""
    similarity_chunk: int = 2048
    """Row chunk of the prompt similarity graph (part of the exact merge definition)."""
    backbone_batch: int = 32
    """Frames per batch of the region backbone."""
    region_batch: int = 16
    """Frames per batch of the REN region encoder."""
    positional_seed: int = 42
    """Seed of the REN positional-embedding Gaussian matrix (not stored in the checkpoint)."""
    feature_model: str = "facebook/dinov3-vitl16-pretrain-lvd1689m"
    """Feature encoder of the region tokens x_i."""
    feature_input: int = 592
    """Square input size of the feature encoder (pixels, anisotropic resize)."""
    feature_patch: int = 16
    """Patch size of the feature encoder."""
    feature_batch: int = 32
    """Frames per batch of the feature encoder."""
    token_dim: int = 1024
    """Dimension D of region tokens and query vectors."""
    query_grid: int = 32
    """Side of the point grid sampled inside the visual-crop box."""
    pixel_mean: tuple[float, ...] = (0.485, 0.456, 0.406)
    """Per-channel normalisation mean (RGB)."""
    pixel_std: tuple[float, ...] = (0.229, 0.224, 0.225)
    """Per-channel normalisation standard deviation (RGB)."""

    def __post_init__(self) -> None:
        _check(self.region_input % self.region_patch == 0, "regions.region_input must be a multiple of region_patch")
        _check(self.feature_input % self.feature_patch == 0,
               "regions.feature_input must be a multiple of feature_patch")
        _check(self.region_input // self.region_patch == self.feature_input // self.feature_patch,
               "regions: region and feature patch grids must have the same side")
        _check(0.0 < self.merge_similarity <= 1.0, "regions.merge_similarity must be in (0, 1]")
        for name in ("grid_prompts", "min_group", "similarity_chunk", "backbone_batch", "region_batch",
                     "feature_batch", "token_dim", "query_grid"):
            _check(getattr(self, name) >= 1, f"regions.{name} must be >= 1")
        _check(len(self.pixel_mean) == 3 and len(self.pixel_std) == 3, "regions.pixel_mean/std need 3 values")
        _check(all(s > 0 for s in self.pixel_std), "regions.pixel_std must be > 0")

    @property
    def patch_grid(self) -> int:
        """Side of the shared patch grid (37 for the headline)."""
        return self.feature_input // self.feature_patch


@dataclass(frozen=True)
class MemoryConfig:
    """Slot memory write rule and frame buffer."""

    num_slots: int = 2048
    """K, number of object slots."""
    theta: float = 0.725
    """theta, cosine threshold at or above which a token updates its best-matching slot."""
    merge_rate: float = 0.5
    """mu, update rate of a slot appearance: a <- normalise((1 - mu) a + mu x)."""
    observation_gap_sec: float = 1.0
    """g, a write more than g seconds after the previous one starts a new observation."""
    buffer_sec: float = 20.0
    """B, length of the rolling frame buffer in seconds."""
    store_dtype: str = "float16"
    """Storage dtype of region tokens before they are written."""
    bank_dtype: str = "float32"
    """Dtype of the slot appearances and of the similarity computation."""

    def __post_init__(self) -> None:
        _check(self.num_slots >= 1, "memory.num_slots must be >= 1")
        _check(0.0 < self.theta <= 1.0, "memory.theta must be in (0, 1]")
        _check(0.0 < self.merge_rate < 1.0, "memory.merge_rate must be in (0, 1)")
        _check(self.observation_gap_sec > 0, "memory.observation_gap_sec must be > 0")
        _check(self.buffer_sec > 0, "memory.buffer_sec must be > 0")
        _check(self.store_dtype in ("float16", "float32"), "memory.store_dtype must be float16 or float32")
        _check(self.bank_dtype in ("float32", "float64"), "memory.bank_dtype must be float32 or float64")


@dataclass(frozen=True)
class ReadConfig:
    """Retrieval, observation windows and re-ranking."""

    num_candidates: int = 10
    """N, number of retrieved slots after temporal suppression."""
    nms_sec: float = 2.0
    """Temporal suppression radius on slot last-update times (strict >, seconds)."""
    end_pad_frames: int = 4
    """delta, window end extension in native frames (4 frames = 0.8 s at 5 fps)."""
    window_gap_sec: float = 1.0
    """Observation gap used for the emitted windows (equals g)."""
    num_choices: int = 3
    """M, number of re-ranked candidates passed to verification and choice."""
    same_object_similarity: float = 0.7
    """Slot-to-slot cosine at or above which a later candidate counts as similar (re-ranker feature)."""
    dropped_features: tuple[str, ...] = ("frame_max_cos", "frame_log_n_above", "frame_frac_above",
                                         "frame_minus_slot")
    """Re-ranker feature columns held at zero (they would re-read stored video tokens)."""
    std_floor: float = 1e-6
    """Standardiser floor: a feature with train std below it is zeroed."""

    def __post_init__(self) -> None:
        _check(self.num_candidates >= 1, "read.num_candidates must be >= 1")
        _check(1 <= self.num_choices <= self.num_candidates, "read.num_choices must be in [1, num_candidates]")
        _check(self.nms_sec >= 0, "read.nms_sec must be >= 0")
        _check(self.end_pad_frames >= 0, "read.end_pad_frames must be >= 0")
        _check(self.window_gap_sec > 0, "read.window_gap_sec must be > 0")
        _check(-1.0 <= self.same_object_similarity <= 1.0, "read.same_object_similarity must be in [-1, 1]")
        _check(self.std_floor >= 0, "read.std_floor must be >= 0")


@dataclass(frozen=True)
class TrackConfig:
    """SAM 3 tracking of an ended observation over the frame buffer."""

    lost_limit_forward: int = 8
    """Forward tracking stops after this many consecutive lost frames."""
    lost_limit_backward: int = 2
    """Backward tracking stops after this many consecutive lost frames."""
    lost_score: float = 0.0
    """A frame is lost if its mask is empty or its object score is below this value."""
    image_size: int = 1008
    """Square input size of the tracker."""
    max_objects: int = 64
    """Maximum number of objects tracked together in one group."""
    min_writes: int = 1
    """Minimum number of writes of a candidate for it to be tracked."""
    frame_cache: int = 256
    """Number of preprocessed frames cached per clip."""
    offload_object_frames: int = 6000
    """Tracker state is offloaded to CPU when objects x frames exceeds this."""

    def __post_init__(self) -> None:
        _check(self.lost_limit_forward >= 1, "track.lost_limit_forward must be >= 1")
        _check(self.lost_limit_backward >= 1, "track.lost_limit_backward must be >= 1")
        for name in ("image_size", "max_objects", "min_writes", "frame_cache", "offload_object_frames"):
            _check(getattr(self, name) >= 1, f"track.{name} must be >= 1")


@dataclass(frozen=True)
class SelectConfig:
    """Stored crops, verification and choice among the M candidates."""

    crop_cap: int = 8
    """C, maximum number of stored crops per slot track."""
    crop_store_size: int = 112
    """Side of a stored JPEG crop (pixels)."""
    crop_jpeg_quality: int = 90
    """JPEG quality of stored crops."""
    crop_size: int = 224
    """Side of a context crop at extraction and encoding (pixels)."""
    context_scale: float = 2.0
    """Context crop side as a multiple of the longer box side."""
    min_context: int = 32
    """Minimum context crop side (pixels)."""
    grid_pool: int = 4
    """Side of the pooled patch-token grid of a crop."""
    choose_margin: float = 0.0
    """The chooser switches away from the top re-ranked candidate only if its score is higher by more than this."""
    crop_encoder: str = "dinov2_vitl14"
    """Encoder of the stored crops and the visual crop (torch hub name)."""
    crop_encoder_layer: int = 23
    """Encoder block whose tokens are read (0-based)."""
    encode_batch: int = 512
    """Crops per encoder batch."""
    verify_batch: int = 1024
    """Candidates per verifier batch."""

    def __post_init__(self) -> None:
        for name in ("crop_cap", "crop_store_size", "crop_size", "min_context", "grid_pool", "encode_batch",
                     "verify_batch"):
            _check(getattr(self, name) >= 1, f"select.{name} must be >= 1")
        _check(1 <= self.crop_jpeg_quality <= 100, "select.crop_jpeg_quality must be in [1, 100]")
        _check(self.context_scale > 0, "select.context_scale must be > 0")
        _check(self.choose_margin >= 0, "select.choose_margin must be >= 0")
        _check(self.crop_encoder_layer >= 0, "select.crop_encoder_layer must be >= 0")


@dataclass(frozen=True)
class RefineConfig:
    """Box refinement head at inference."""

    iterations: int = 1
    """Number of refinement steps applied to each box."""
    delta_std: tuple[float, ...] = (0.1, 0.1, 0.2, 0.2)
    """Scale of the predicted box deltas (dx, dy, dw, dh)."""
    max_size_ratio: float = 62.5
    """Clamp of the log-size delta: log(max_size_ratio) = log(1000 / 16)."""
    min_side: float = 1.0
    """Boxes with a side below this (pixels) are not refined."""
    score_scale: float = 10.0
    """Tracker score input divisor."""
    time_scale_sec: float = 10.0
    """Divisor of the frame offsets from the track start and moment (seconds)."""
    query_time_scale_sec: float = 60.0
    """Divisor of the frame offset to the query (seconds)."""
    batch: int = 4096
    """Samples per inference batch."""

    def __post_init__(self) -> None:
        _check(self.iterations >= 1, "refine.iterations must be >= 1")
        _check(len(self.delta_std) == 4 and all(s > 0 for s in self.delta_std),
               "refine.delta_std needs 4 positive values")
        _check(self.max_size_ratio > 1, "refine.max_size_ratio must be > 1")
        for name in ("min_side", "score_scale", "time_scale_sec", "query_time_scale_sec"):
            _check(getattr(self, name) > 0, f"refine.{name} must be > 0")
        _check(self.batch >= 1, "refine.batch must be >= 1")

    @property
    def max_log_size(self) -> float:
        """Clamp of the log-size delta."""
        return math.log(self.max_size_ratio)


@dataclass(frozen=True)
class ConfidenceConfig:
    """Rank average of the confidence members."""

    members: tuple[str, ...] = ("gbt", "mlp", "lambda_gbt")
    """Member models whose rank-normalised scores are averaged."""
    quantiles: int = 1001
    """Number of quantile knots of each member's training scores."""
    tie_weight: float = 1e-6
    """Weight of the mean member z-score added to break rank ties."""

    def __post_init__(self) -> None:
        known = {"gbt", "mlp", "lambda_gbt"}
        _check(len(self.members) >= 1, "confidence.members must not be empty")
        _check(set(self.members) <= known, f"confidence.members must be a subset of {sorted(known)}")
        _check(self.quantiles >= 2, "confidence.quantiles must be >= 2")
        _check(self.tie_weight >= 0, "confidence.tie_weight must be >= 0")


@dataclass(frozen=True)
class EvalConfig:
    """Scoring with the official Ego4D VQ2D metrics."""

    floor_offset: float = 1.0
    """An unanswered query gets an empty track scored min(real scores) - floor_offset."""
    zero_union_guard: bool = True
    """Score a 0/0 spatial IoU as 0 instead of raising."""

    def __post_init__(self) -> None:
        _check(self.floor_offset > 0, "eval.floor_offset must be > 0")


@dataclass(frozen=True)
class SplitConfig:
    """Train / held-out split of the training clips, grouped by video."""

    holdout_fraction: float = 0.05
    """Fraction of training clips held out for model selection."""
    seed: int = 0
    """Seed of the video ordering."""

    def __post_init__(self) -> None:
        _check(0.0 < self.holdout_fraction < 1.0, "split.holdout_fraction must be in (0, 1)")


@dataclass(frozen=True)
class RerankTrainConfig:
    """Re-ranker training (expected-cost objective)."""

    hidden: int = 64
    layers: int = 2
    dropout: float = 0.1
    epochs: int = 100
    patience: int = 15
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch: int = 256
    seed: int = 0
    cost_gap_sec: float = 3.0
    """Observation gap of the candidate windows in the training cost."""
    cost_end_pad_frames: int = 4
    """Window end extension of the candidate windows in the training cost."""
    hit_tolerance_frames: int = 5
    """A candidate is a hit for model selection if its frame is within this many frames of the ground truth."""

    def __post_init__(self) -> None:
        _check(0.0 <= self.dropout < 1.0, "train.rerank.dropout must be in [0, 1)")
        for name in ("hidden", "layers", "epochs", "patience", "batch"):
            _check(getattr(self, name) >= 1, f"train.rerank.{name} must be >= 1")
        _check(self.lr > 0 and self.weight_decay >= 0, "train.rerank.lr must be > 0, weight_decay >= 0")


@dataclass(frozen=True)
class VerifierTrainConfig:
    """Verifier training (binary cross-entropy on crop-bearing candidates)."""

    hidden: tuple[int, ...] = (128, 64)
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 1e-2
    batch: int = 128
    max_epochs: int = 15
    inner_folds: int = 10
    """Video-grouped folds of the inner split that chooses the epoch count (one fold is held out)."""
    crossfit_folds: int = 5
    """Video-grouped folds of the out-of-fold logits used to train the chooser."""
    success_stiou: float = 0.05
    """Label threshold: a candidate is positive if its stIoU is at least this."""
    seed: int = 0

    def __post_init__(self) -> None:
        _check(len(self.hidden) >= 1 and all(h >= 1 for h in self.hidden), "train.verifier.hidden must be >= 1")
        _check(0.0 <= self.dropout < 1.0, "train.verifier.dropout must be in [0, 1)")
        for name in ("batch", "max_epochs"):
            _check(getattr(self, name) >= 1, f"train.verifier.{name} must be >= 1")
        _check(self.inner_folds >= 2 and self.crossfit_folds >= 2, "train.verifier folds must be >= 2")


@dataclass(frozen=True)
class ChooserTrainConfig:
    """Chooser gradient-boosted classifier."""

    learning_rate: float = 0.1
    max_depth: int = 6
    max_iter: int = 200
    success_stiou: float = 0.05
    """Target: the candidate answer has stIoU at least this."""
    seed: int = 0

    def __post_init__(self) -> None:
        _check(self.learning_rate > 0, "train.chooser.learning_rate must be > 0")
        _check(self.max_depth >= 1 and self.max_iter >= 1, "train.chooser.max_depth/max_iter must be >= 1")


@dataclass(frozen=True)
class RefineTrainConfig:
    """Box refinement head training."""

    hidden: int = 512
    epochs: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch: int = 1024
    jitter_p: float = 0.5
    jitter_sigma: float = 0.15
    reg_min_iou: float = 0.1
    """Box regression is trained on samples whose input box has IoU above this with the ground truth."""
    accept_iou: float = 0.5
    """Accept target: the input box has IoU at least this with the ground truth."""
    giou_weight: float = 0.0
    seed: int = 0

    def __post_init__(self) -> None:
        for name in ("hidden", "epochs", "batch"):
            _check(getattr(self, name) >= 1, f"train.refine.{name} must be >= 1")
        _check(0.0 <= self.jitter_p <= 1.0, "train.refine.jitter_p must be in [0, 1]")


@dataclass(frozen=True)
class ConfidenceTrainConfig:
    """Confidence members, fitted by video-grouped cross-validation on train + held-out answers."""

    cv_folds: int = 5
    gbt_learning_rate: float = 0.05
    gbt_max_depth: int = 6
    gbt_max_iter: int = 200
    mlp_hidden: tuple[int, ...] = (32,)
    mlp_alpha: float = 1.0
    mlp_max_iter: int = 300
    lambda_learning_rate: float = 0.1
    lambda_max_depth: int = 6
    lambda_rounds: int = 200
    lambda_min_leaf: int = 20
    lambda_l2: float = 1.0
    lambda_max_pairs: int = 100000
    lambda_pairs_per_row: int = 20
    classifier_stiou: float = 0.25
    """Target of the classifier members: the answer has stIoU at least this."""
    seed: int = 0

    def __post_init__(self) -> None:
        _check(self.cv_folds >= 2, "train.confidence.cv_folds must be >= 2")
        _check(all(h >= 1 for h in self.mlp_hidden), "train.confidence.mlp_hidden must be >= 1")


@dataclass(frozen=True)
class CalibrateConfig:
    """Calibration of theta by matching the slot creation rate of a reference token type."""

    reference_theta: float = 0.6
    """Threshold of the reference token type whose creation rate is matched."""
    grid: int = 400
    """Number of candidate thresholds."""
    reference_index: int = 240
    """Grid index of the reference threshold."""
    num_clips: int = 200
    """Number of training clips used (held-out clips excluded)."""
    num_slots: int = 1024
    """K used during calibration."""
    seed: int = 0

    def __post_init__(self) -> None:
        _check(self.grid >= 2, "train.calibrate.grid must be >= 2")
        _check(0 <= self.reference_index < self.grid, "train.calibrate.reference_index must be in [0, grid)")
        _check(self.num_clips >= 1 and self.num_slots >= 1, "train.calibrate.num_clips/num_slots must be >= 1")


@dataclass(frozen=True)
class TrainConfig:
    """Training recipes of the learned heads."""

    rerank: RerankTrainConfig = field(default_factory=RerankTrainConfig)
    verifier: VerifierTrainConfig = field(default_factory=VerifierTrainConfig)
    chooser: ChooserTrainConfig = field(default_factory=ChooserTrainConfig)
    refine: RefineTrainConfig = field(default_factory=RefineTrainConfig)
    confidence: ConfidenceTrainConfig = field(default_factory=ConfidenceTrainConfig)
    calibrate: CalibrateConfig = field(default_factory=CalibrateConfig)


@dataclass(frozen=True)
class RetainConfig:
    """All knobs of RETAIN."""

    frames: FramesConfig = field(default_factory=FramesConfig)
    regions: RegionsConfig = field(default_factory=RegionsConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    read: ReadConfig = field(default_factory=ReadConfig)
    track: TrackConfig = field(default_factory=TrackConfig)
    select: SelectConfig = field(default_factory=SelectConfig)
    refine: RefineConfig = field(default_factory=RefineConfig)
    confidence: ConfidenceConfig = field(default_factory=ConfidenceConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @property
    def gap_frames(self) -> int:
        """g in native frames."""
        return round(self.memory.observation_gap_sec * self.frames.source_fps)

    @property
    def buffer_frames(self) -> int:
        """B in native frames."""
        return round(self.memory.buffer_sec * self.frames.source_fps)


def _convert(value: Any, hint: Any, where: str) -> Any:
    """Convert a YAML value to the annotated field type, failing loud on a mismatch."""
    if dataclasses.is_dataclass(hint):
        return _build(hint, value, where)
    origin = typing.get_origin(hint)
    if origin is tuple:
        item_hint = typing.get_args(hint)[0]
        _check(isinstance(value, (list, tuple)), f"{where}: expected a list, got {type(value).__name__}")
        return tuple(_convert(v, item_hint, f"{where}[{i}]") for i, v in enumerate(value))
    if hint is bool:
        _check(isinstance(value, bool), f"{where}: expected a boolean, got {value!r}")
        return value
    if hint is int:
        _check(isinstance(value, int) and not isinstance(value, bool), f"{where}: expected an integer, got {value!r}")
        return value
    if hint is float:
        _check(isinstance(value, (int, float)) and not isinstance(value, bool),
               f"{where}: expected a number, got {value!r}")
        _check(math.isfinite(value), f"{where}: expected a finite number, got {value!r}")
        return float(value)
    if hint is str:
        _check(isinstance(value, str), f"{where}: expected a string, got {value!r}")
        return value
    raise ConfigError(f"{where}: unsupported field type {hint!r}")


def _build(cls: type, data: Any, where: str) -> Any:
    _check(isinstance(data, Mapping), f"{where}: expected a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - names)
    _check(not unknown, f"{where}: unknown keys {unknown}")
    kwargs = {key: _convert(value, hints[key], f"{where}.{key}") for key, value in data.items()}
    try:
        return cls(**kwargs)
    except ConfigError as error:
        raise ConfigError(f"{where}: {error}") from None


def config_from_dict(data: Mapping[str, Any] | None) -> RetainConfig:
    """Build a config from a nested mapping; missing keys keep their defaults, unknown keys raise."""
    return _build(RetainConfig, {} if data is None else data, "config")


def _plain(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return {f.name: _plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, tuple):
        return [_plain(v) for v in value]
    return value


def config_to_dict(config: RetainConfig) -> dict[str, Any]:
    """Nested plain mapping of a config (tuples become lists)."""
    return _plain(config)


def load_config(path: str | Path) -> RetainConfig:
    """Load and validate a YAML config file."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise ConfigError(f"{path}: invalid YAML: {error}") from None
    return config_from_dict(data)


def dump_config(config: RetainConfig, path: str | Path) -> None:
    """Write a config as YAML."""
    Path(path).write_text(yaml.safe_dump(config_to_dict(config), sort_keys=False), encoding="utf-8")


__all__ = [
    "ConfigError", "FramesConfig", "RegionsConfig", "MemoryConfig", "ReadConfig", "TrackConfig", "SelectConfig",
    "RefineConfig", "ConfidenceConfig", "EvalConfig", "SplitConfig", "RerankTrainConfig", "VerifierTrainConfig",
    "ChooserTrainConfig", "RefineTrainConfig", "ConfidenceTrainConfig", "CalibrateConfig", "TrainConfig",
    "RetainConfig", "config_from_dict", "config_to_dict", "load_config", "dump_config",
]
