"""RetainStream: the online interface (write each frame, answer queries from memory).

A stream holds the bounded memory of one video: K slots with their current observations, the run starts and region
boxes of the writes the read can still use, and a rolling buffer of the last B seconds of frames.

Tracking happens when a query arrives, for its M re-ranked candidates only. A track depends only on its own
observation (its buffered frames, prompt write and end), so this gives the same answers as tracking every
observation when it ends; it needs the frames from B seconds before an observation's end up to the query. Frames
older than the buffer are read through `FrameStore(past=...)`, for instance from the extracted frames on disk.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Optional, Protocol, Sequence, TypeVar

import numpy as np
import torch

from retain.answer import (Answer, CropSource, Heads, LiveCrops, LiveTracks, Read, ReadState, RunStarts, TokenStore,
                           TrackSource, Tracker, answer_query, load_heads, read_memory, token_boxes)
from retain.config import RegionsConfig, RetainConfig
from retain.data.frames import frame_batch, timestamps
from retain.memory.buffer import FrameBuffer
from retain.memory.slots import DTYPES, SlotMemory, prepare_tokens, token_centers
from retain.paths import Paths
from retain.read.refine import CropEncoder
from retain.regions.query import encode_query
from retain.regions.ren import RegionEncoder, load_region_backbone, propose_regions
from retain.regions.tokens import FeatureEncoder, encode_tokens
from retain.track.tracker import ClipFrames, Sam3Tracker
from retain.types import ClipRegions, FrameWrite, Query, QueryCue, RegionLayout, Response

PRUNE_EVERY = 50
"""Written frames between two clean-ups of the token store (tokens no observation refers to are dropped)."""
T = TypeVar("T")


class RegionSource(Protocol):
    def __call__(self, image: np.ndarray,
                 features_image: Optional[np.ndarray | torch.Tensor] = None) -> tuple[RegionLayout, np.ndarray]:
        """Regions of one frame and their float16 [n, D] region tokens (encoded from `features_image` if given)."""


class RegionExtractor:
    """REN regions on DINOv2 and DINOv3 region tokens of single frames.

    The paper encoded the regions from libjpeg-decoded frames and the tokens from nvJPEG-decoded frames; passing the
    nvJPEG decode as `features_image` (`retain.data.frames.read_frames_gpu`) gives tokens close to the paper's.
    """

    def __init__(self, backbone: torch.nn.Module, encoder: RegionEncoder, features: FeatureEncoder,
                 cfg: RegionsConfig) -> None:
        self.backbone, self.encoder, self.features, self.cfg = backbone, encoder, features, cfg

    def __call__(self, image: np.ndarray,
                 features_image: Optional[np.ndarray | torch.Tensor] = None) -> tuple[RegionLayout, np.ndarray]:
        frames = frame_batch(image)
        layout = propose_regions(frames, self.backbone, self.encoder, self.cfg)[0]
        offsets = np.asarray([0, len(layout.points)], dtype=np.int64)
        features = frames if features_image is None else frame_batch(features_image)
        if tuple(features.shape[1:3]) != tuple(frames.shape[1:3]):
            raise ValueError(f"image and features_image differ in size: {tuple(frames.shape[1:3])} vs "
                             f"{tuple(features.shape[1:3])}")
        return layout, encode_tokens(features, layout.labels[None], offsets, self.features, self.cfg)


@dataclass
class Components:
    """Models a stream runs: the learned heads and the frozen region, feature, tracking and crop encoders.

    A component may be None when the stream does not need it (regions written from a cache, stored tracks, ...).
    """

    heads: Heads
    regions: Optional[RegionSource] = None
    features: Optional[FeatureEncoder] = None
    tracker: Optional[Tracker] = None
    crop_encoder: Optional[CropEncoder] = None


def load_components(cfg: RetainConfig, paths: Paths, device: str, *, regions: bool = True, tracker: bool = True,
                    crops: bool = True) -> Components:
    """Load the heads and the frozen models that are asked for (from the locations in `paths`)."""
    backbone = None
    if regions or (crops and cfg.select.crop_encoder == cfg.regions.region_backbone):
        backbone = load_region_backbone(paths.weights.region_backbone, device)
    features = FeatureEncoder.load(paths.weights.feature_encoder, cfg.regions, device) if regions else None
    extractor = None
    if regions:
        encoder = RegionEncoder.from_checkpoint(paths.require("weights.region_encoder"), cfg.regions, device)
        extractor = RegionExtractor(backbone, encoder, features, cfg.regions)
    crop_encoder = None
    if crops and cfg.select.crop_encoder == cfg.regions.region_backbone:
        # the crop encoder is the same DINOv2 ViT-L/14 as the region backbone: load it once
        crop_encoder = CropEncoder(backbone, cfg.select.crop_encoder_layer, cfg.regions.pixel_mean,
                                   cfg.regions.pixel_std).to(device)
    elif crops:
        crop_encoder = CropEncoder.load(None, device, cfg.select, cfg.regions)
    sam3 = Sam3Tracker.load(paths.require("weights.tracker"), cfg.track, device) if tracker else None
    return Components(heads=load_heads(cfg, paths), regions=extractor, features=features, tracker=sam3,
                      crop_encoder=crop_encoder)


class FrameStore:
    """Frames the read may need: the rolling buffer of the last B seconds, plus an optional source of older frames.

    present: frames that exist (pushed frames by default; give the list when frames are only read from `past`).
    """

    def __init__(self, length: int, past: Optional[Callable[[int], np.ndarray]] = None,
                 present: Optional[Sequence[int]] = None) -> None:
        self.buffer = FrameBuffer(length)
        self.past = past
        self._present = sorted(int(f) for f in present) if present is not None else []
        self._listed = present is not None

    def push(self, frame_number: int, image: np.ndarray) -> None:
        self.buffer.push(frame_number, image)
        if not self._listed:
            self._present.append(int(frame_number))

    @property
    def present(self) -> list[int]:
        return list(self._present)

    def read(self, frame_number: int) -> np.ndarray:
        image = self.buffer.get(frame_number)
        if image is None and self.past is not None:
            image = self.past(int(frame_number))
        if image is None:
            raise RuntimeError(f"frame {frame_number} has left the {self.buffer.length}-frame buffer; give the "
                               f"stream a FrameStore with a `past` frame source")
        return image


class RetainStream:
    """One video stream: frames go in through `step`, queries are answered by `answer` from the memory alone.

    `components` defaults to `load_components(cfg, paths, device)`. `tracks`, `verify_crops` and `refine_crops`
    replace live tracking and live crop encoding (for instance with stored tracks and crop caches).
    """

    def __init__(self, cfg: RetainConfig, paths: Paths, device: str = "cuda", *,
                 components: Optional[Components] = None, frames: Optional[FrameStore] = None,
                 tracks: Optional[TrackSource] = None, verify_crops: Optional[CropSource] = None,
                 refine_crops: Optional[CropSource] = None) -> None:
        self.cfg, self.device = cfg, torch.device(device)
        self.components = components if components is not None else load_components(cfg, paths, device)
        self.frames = frames if frames is not None else FrameStore(cfg.buffer_frames)
        heads = self.components.heads
        self._memory = SlotMemory(cfg, cfg.regions.token_dim, self.device)
        self._state = ReadState(memory=self._memory, run_starts=RunStarts(heads.run_gaps, cfg.memory.num_slots,
                                                                         cfg.frames.source_fps),
                                tokens=TokenStore(), written=[])
        self._clip_frames = ClipFrames([], self.frames.read, cfg.track.image_size, cfg.track.frame_cache)
        self._tracks, self._verify_crops, self._refine_crops = tracks, verify_crops, refine_crops
        self._next_row, self._last_frame = 0, -1

    @property
    def memory(self) -> SlotMemory:
        return self._memory

    @property
    def written_frames(self) -> list[int]:
        return list(self._state.written)

    def is_write_frame(self, frame_number: int) -> bool:
        return int(frame_number) % self.cfg.frames.write_period in self.cfg.frames.write_phases

    def step(self, frame_number: int, image: np.ndarray,
             features_image: Optional[np.ndarray | torch.Tensor] = None) -> FrameWrite | None:
        """Buffer the frame and, if it is a write frame, encode its regions and write them to memory.

        `features_image` is the same frame for the region tokens when it is decoded differently (see
        `RegionExtractor`); it is used only on write frames.
        """
        frame = int(frame_number)
        if frame <= self._last_frame:
            raise ValueError(f"frame {frame} after frame {self._last_frame}: frames must increase")
        self._last_frame = frame
        self.frames.push(frame, image)
        if not self.is_write_frame(frame):
            return None
        if self.components.regions is None:
            raise RuntimeError("the stream has no region extractor; write cached regions with write_regions")
        layout, tokens = self.components.regions(image, features_image=features_image)
        return self.write_regions(frame, tokens, layout.points, layout.labels)

    def write_regions(self, frame_number: int, tokens: np.ndarray, points: np.ndarray, labels: np.ndarray,
                      time_sec: Optional[float] = None, rows: Optional[np.ndarray] = None) -> FrameWrite:
        """Write the region tokens of one frame (float16 [n, D], points int16 [n, 2], prompt labels int16 [P]).

        `time_sec` defaults to frame / fps in float32; `rows` (global token rows) default to a running count.
        """
        frame, n = int(frame_number), int(tokens.shape[0])
        rows = np.arange(self._next_row, self._next_row + n, dtype=np.int64) if rows is None else np.asarray(rows)
        t = float(timestamps([frame], self.cfg.frames)[0]) if time_sec is None else float(time_sec)
        boxes = token_boxes(np.asarray(labels)[None], np.asarray([0, n]), self.cfg.regions)
        x = prepare_tokens(np.asarray(tokens), self.device, DTYPES[self.cfg.memory.store_dtype])
        write = self._memory.write(x, token_centers(np.asarray(points), self.cfg.regions.region_input), frame, t,
                                   rows)
        state = self._state
        state.run_starts.update(write)
        state.tokens.add(rows, np.asarray(points), boxes)
        state.written.append(frame)
        self._next_row = int(rows[-1]) + 1 if n else self._next_row
        if len(state.written) % PRUNE_EVERY == 0:
            self._prune()
        return write

    def _prune(self) -> None:
        used = self._memory.bank.used.nonzero().flatten().tolist()
        self._state.tokens.keep_only({w.token_row for s in used for w in self._memory.observation(s).writes})

    def query_cue(self, query: Query, crop_frame: np.ndarray | torch.Tensor) -> QueryCue:
        """Query cue from the frame holding the visual crop."""
        if self.components.features is None:
            raise RuntimeError("the stream has no feature encoder; pass the query cue")
        return encode_query(crop_frame, query, self.components.features, self.cfg.regions)

    def candidates(self, query: Query, cue: QueryCue) -> Optional[Read]:
        """Retrieval, re-ranking and track plans of a query, without tracking (None if the memory is empty)."""
        return read_memory(self._state, query, cue, self.components.heads, self.cfg)

    def read(self, query: Query, crop_frame: Optional[np.ndarray] = None,
             cue: Optional[QueryCue] = None) -> Optional[Answer]:
        """The full read of a query (see `answer`): response, re-ranked candidates, chosen candidate and plans."""
        need_frame = cue is None or self._verify_crops is None or self._refine_crops is None
        if crop_frame is None and need_frame:
            crop_frame = self.frames.read(query.visual_crop.frame_number)
        cue = cue if cue is not None else self.query_cue(query, crop_frame)
        self._clip_frames.present = self.frames.present
        tracks = self._tracks or self._live_tracks()
        live = self._live_crops() if self._verify_crops is None or self._refine_crops is None else None
        return answer_query(self._state, query, cue, self.components.heads, tracks, self._verify_crops or live,
                            self._refine_crops or live, self.cfg, crop_frame=crop_frame)

    def answer(self, query: Query, crop_frame: Optional[np.ndarray] = None,
               cue: Optional[QueryCue] = None) -> Response | None:
        """Retrieve, re-rank, track, verify, choose, refine and score from the memory as of `query.query_frame`.

        Frames at or after the query frame must not have been written. `crop_frame` is the frame holding the visual
        crop (read from the frame store when not given); `cue` a precomputed query cue. None if the memory holds no
        candidate.
        """
        answer = self.read(query, crop_frame, cue)
        return None if answer is None else answer.response

    def _live_tracks(self) -> LiveTracks:
        if self.components.tracker is None:
            raise RuntimeError("the stream has no tracker; pass stored tracks")
        return LiveTracks(self.components.tracker, self._clip_frames, self._state.tokens, self.cfg.track.max_objects)

    def _live_crops(self) -> LiveCrops:
        if self.components.crop_encoder is None:
            raise RuntimeError("the stream has no crop encoder; pass stored crops")
        return LiveCrops(self.components.crop_encoder, self.frames.read, self.cfg.select)


def replay_clip(stream: RetainStream, regions: ClipRegions, queries: Sequence[Query],
                on_query: Callable[[Query], T]) -> dict[str, T]:
    """Write a clip's cached region tokens into the stream, calling `on_query(query)` for each query before its
    query frame is written (read before write); writing stops once every query is read. Returns {query id: result}.
    """
    pending = sorted(queries, key=lambda q: int(q.query_frame))
    out: dict[str, T] = {}

    def due(limit: Optional[int]) -> None:
        while pending and (limit is None or int(pending[0].query_frame) <= limit):
            q = pending.pop(0)
            out[q.qid] = on_query(q)

    for t, frame in enumerate(regions.frame_numbers.tolist()):
        due(int(frame))
        if not pending:
            break
        rows = regions.frame_rows(t)
        stream.write_regions(int(frame), regions.tokens[rows], regions.points[rows], regions.labels[t],
                             time_sec=float(regions.timestamps_sec[t]), rows=np.arange(rows.start, rows.stop))
    due(None)
    return out


def answer_clip(stream: RetainStream, regions: ClipRegions, queries: Sequence[Query],
                cues: Mapping[str, QueryCue],
                crop_frame: Optional[Callable[[Query], np.ndarray]] = None) -> dict[str, Optional[Answer]]:
    """Answer a clip's queries from its cached region tokens: {query id: answer or None}.

    `crop_frame(query)` gives the frame of the visual crop when live crops need it.
    """
    return replay_clip(stream, regions, queries,
                       lambda q: stream.read(q, None if crop_frame is None else crop_frame(q), cues[q.qid]))


__all__ = ["PRUNE_EVERY", "RegionSource", "RegionExtractor", "Components", "load_components", "FrameStore",
           "RetainStream", "replay_clip", "answer_clip"]
