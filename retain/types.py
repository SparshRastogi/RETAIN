"""Records passed between the stages of RETAIN.

Array dtypes and shapes match the on-disk formats of the region cache, query cues and track records, so that cached
data loads without conversion loss. Conventions:

- Frame numbers are integer indices of the 5 fps annotation frame index ("native frames").
- Times are seconds, stored as float32 where the reference stores float32 (`timestamps_sec`, slot times).
- `Box` = (x0, y0, x1, y1) in pixels; the coordinate frame (tracker image or annotation) is stated per field.
- Region points are (y, x) int16 in the 518 x 518 squash of the frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

Box = tuple[float, float, float, float]
"""(x0, y0, x1, y1) in pixels."""

SKIP, UPDATE, ADD = 0, 1, 2
"""Write actions of a region token."""


# ----------------------------------------------------------------------------------------------------------------
# Annotations and queries (spec data_eval 2a, 2d; regions 2.6)
# ----------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class VisualCrop:
    """The visual query: a box on one frame, in annotation pixels."""

    frame_number: int
    x: float
    y: float
    width: float
    height: float
    original_width: int
    original_height: int


@dataclass(frozen=True)
class GroundTruth:
    """Ground-truth response track of one query of the official universe.

    `boxes` = ((frame, x0, y0, x1, y1), ...) in annotation pixels, sorted by frame and contiguous.
    `clip_uid` is None for the null-clip queries, which no method can answer.
    """

    qid: str
    clip_uid: Optional[str]
    video_uid: str
    boxes: tuple[tuple[int, float, float, float, float], ...]


@dataclass(frozen=True)
class Query:
    """An answerable query. `qid` = "<clip_uid>:<annotation_index>:<query_set_key>"."""

    qid: str
    clip_uid: str
    video_uid: str
    annotation_index: int
    query_set_key: str
    query_frame: int
    """Native frame at which the query is asked; only frames before it may be used."""
    visual_crop: VisualCrop
    object_title: str = ""
    image_wh: tuple[int, int] = (0, 0)
    """(original_width, original_height) of the first ground-truth box: the annotation pixel frame."""


@dataclass(frozen=True)
class QueryCue:
    """Encoded query: unit-norm float32 vector `cue` [D]."""

    qid: str
    cue: np.ndarray
    n_cells: int = 0
    fallback: bool = False
    """True if no grid point fell inside the crop box and the point nearest its centre was used."""


@dataclass(frozen=True)
class Split:
    """Clip uids of the training and held-out parts (each sorted), and the held-out videos."""

    train_clips: tuple[str, ...]
    holdout_clips: tuple[str, ...]
    holdout_videos: tuple[str, ...]
    fraction: float
    seed: int


# ----------------------------------------------------------------------------------------------------------------
# Regions and region tokens (spec regions 2.4-2.5, 3)
# ----------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class RegionLayout:
    """Regions of one frame.

    labels: int16 [P] (P = 48 * 48, row-major prompt grid), region index of each prompt, -1 = dropped.
    points: int16 [n, 2], (y, x) representative prompt point of each region in the 518 squash.
    sizes:  int16 [n], number of prompts of each region (>= min_group).
    """

    labels: np.ndarray
    points: np.ndarray
    sizes: np.ndarray


@dataclass(frozen=True)
class ClipRegions:
    """Region-token cache of one clip (one row per region token, frames in increasing frame number).

    frame_numbers:  int64 [T], written native frames (sorted).
    timestamps_sec: float32 [T], frame_numbers / 5.
    tokens:  float16 [N, D], DINOv3 mean over each region's unique patch cells, NOT normalised.
    points:  int16 [N, 2], (y, x) in the 518 squash.
    sizes:   int16 [N].
    offsets: int64 [T + 1], frame t owns rows offsets[t]:offsets[t + 1].
    labels:  int16 [T, P], per prompt the region index within its frame, -1 = dropped.
    image_hw: (H, W) of the source frames.
    """

    clip_uid: str
    frame_numbers: np.ndarray
    timestamps_sec: np.ndarray
    tokens: np.ndarray
    points: np.ndarray
    sizes: np.ndarray
    offsets: np.ndarray
    labels: np.ndarray
    image_hw: tuple[int, int]
    meta: dict = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return int(self.frame_numbers.shape[0])

    def frame_rows(self, t: int) -> slice:
        """Token rows of the t-th written frame."""
        return slice(int(self.offsets[t]), int(self.offsets[t + 1]))


# ----------------------------------------------------------------------------------------------------------------
# Slot memory (spec memory_write 2.2-2.7)
# ----------------------------------------------------------------------------------------------------------------

@dataclass
class SlotBank:
    """State of the K slots (mutable; owned by `retain.memory.slots.SlotMemory`).

    a:      bank dtype (float32) [K, D], slot appearance (unit norm after an update; an ADD stores the
            fp16-rounded unit token without renormalising).
    t_last: float32 [K], time of the last write (seconds).
    f_last: int64 [K], native frame of the last write.
    t_add:  float32 [K], time the slot was (re)created.
    n_upd:  float32 [K], number of tokens written since the slot was created.
    used:   bool [K].
    c_last: float32 [K, 2], (cx, cy) in [0, 1] of the tokens of the last write.
    """

    a: torch.Tensor
    t_last: torch.Tensor
    f_last: torch.Tensor
    t_add: torch.Tensor
    n_upd: torch.Tensor
    used: torch.Tensor
    c_last: torch.Tensor


@dataclass(frozen=True)
class WriteRecord:
    """One write of a slot's current observation (an entry of H_j).

    post_cos: cosine (float64) of the written token to the slot appearance after the write.
    pre_cos:  cosine before the write; None for an ADD.
    """

    frame: int
    token_row: int
    """Global row of the written token in the clip's region cache."""
    post_cos: float
    pre_cos: Optional[float]


@dataclass(frozen=True)
class Observation:
    """Current observation of a slot: started at `start_frame` (s_j), last written at `last_frame`."""

    slot: int
    start_frame: int
    start_sec: float
    last_frame: int
    last_sec: float
    writes: tuple[WriteRecord, ...]
    """Writes within the buffer horizon before `last_frame`, in frame order."""
    n_writes: int
    """Number of writes of the observation, including pruned ones."""


@dataclass(frozen=True)
class FrameWrite:
    """Outcome of writing one frame.

    actions: int8 [n] per token, SKIP / UPDATE / ADD.
    slots:   int64 [n] per token, written slot (-1 for SKIP).
    evicted: slots that were evicted to make room for ADDs, in eviction order.
    """

    frame_number: int
    time_sec: float
    actions: np.ndarray
    slots: np.ndarray
    evicted: tuple[int, ...]


# ----------------------------------------------------------------------------------------------------------------
# Read (spec read_rerank 2.1-2.5)
# ----------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Candidate:
    """A retrieved slot (one of J_N), with what the re-ranker and the tracker need.

    `index` is the 0-based position in the suppressed read; `score` is the read cosine as float64 of a float32
    product; `t_last` is the float32 slot time widened to float64.
    """

    index: int
    slot: int
    frame: int
    t_last: float
    score: float
    t_add: float
    n_upd: float
    center: tuple[float, float]
    observation: Observation


@dataclass(frozen=True)
class Window:
    """Inclusive native-frame interval [lo, hi]."""

    lo: int
    hi: int


# ----------------------------------------------------------------------------------------------------------------
# Tracking (spec tracking 2.3-2.7)
# ----------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class TrackPlan:
    """How to track one candidate observation.

    moment: native frame the observation ends at (first written frame > f_last + g frames, or query - 1).
    lo, hi: window of the observation inside the buffer.
    buffer_floor: first frame of the buffer held at `moment` (backward limit).
    horizon: last frame that may be tracked live (query frame - 1).
    start, token_row, start_cos: the best-matching write used as prompt.
    """

    qid: str
    candidate: int
    slot: int
    moment: int
    closed: bool
    lo: int
    hi: int
    buffer_floor: int
    horizon: int
    start: int
    token_row: int
    start_cos: float

    @property
    def key(self) -> str:
        """Plans with the same key share one track (the horizon is not part of the key)."""
        return f"L{self.buffer_floor}:{self.moment}:{self.start}:{self.token_row}"


@dataclass(frozen=True)
class TrackStep:
    """One tracked frame: integer pixel box (x1, y1 exclusive) in tracker image pixels, or None if empty."""

    frame: int
    box: Optional[Box]
    score: float


@dataclass(frozen=True)
class TrackRecord:
    """Track of one plan key. `forward` increases in frame (start included); `backward` decreases (start excluded)."""

    key: str
    buffer_floor: int
    moment: int
    horizon: int
    start: int
    token_row: int
    image_wh: tuple[int, int]
    forward: tuple[TrackStep, ...]
    backward: tuple[TrackStep, ...]


# ----------------------------------------------------------------------------------------------------------------
# Crops, verification, refinement (spec read_select_refine_conf 2.2-2.7)
# ----------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class CropFeatures:
    """Encoded context crops of one candidate track (n crops).

    ctx_cls: float16 [n, D]; grid: float16 [n, 16, D] (4 x 4 pooled patch tokens);
    sims: float16 [n, 3, 16, 16]; box, ctx: float32 [n, 4] tracker image px; image_wh: float32 [n, 2];
    frames: int64 [n]; score: float32 [n] tracker score; is_backward: bool [n].
    """

    frames: np.ndarray
    box: np.ndarray
    ctx: np.ndarray
    image_wh: np.ndarray
    score: np.ndarray
    is_backward: np.ndarray
    ctx_cls: np.ndarray
    grid: np.ndarray
    sims: np.ndarray


@dataclass(frozen=True)
class QueryCropFeatures:
    """Encoded visual crop: unit CLS `cls` and unit mean patch token `mean`, float32 [D] each, holding the
    float16-rounded values the crop cache stores; `patches`: unit patch tokens float32 [P, D] (needed only to encode
    context crops, None when read from the cache)."""

    cls: np.ndarray
    mean: np.ndarray
    patches: Optional[np.ndarray] = None


# ----------------------------------------------------------------------------------------------------------------
# Answers and scores (spec data_eval 2e-2f)
# ----------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Response:
    """Answer to one query: a box on every native frame of its window (NO_BOX where none), in annotation px.

    track = ((frame, x0, y0, x1, y1), ...) contiguous in frame, or empty for an unanswered query.
    """

    qid: str
    track: tuple[tuple[int, float, float, float, float], ...]
    score: float


NO_BOX: Box = (0.0, 0.0, 0.0, 0.0)
"""Box of a response frame where the track has no box."""


@dataclass(frozen=True)
class Metrics:
    """Official VQ2D metrics. AP values are fractions in [0, 1]; success and recovery are percentages."""

    tap: float
    tap25: float
    stap: float
    stap25: float
    success: float
    recovery: float
    queries: int


__all__ = [
    "Box", "SKIP", "UPDATE", "ADD", "VisualCrop", "GroundTruth", "Query", "QueryCue", "Split", "RegionLayout",
    "ClipRegions", "SlotBank", "WriteRecord", "Observation", "FrameWrite", "Candidate", "Window", "TrackPlan",
    "TrackStep", "TrackRecord", "CropFeatures", "QueryCropFeatures", "Response", "NO_BOX", "Metrics",
]
