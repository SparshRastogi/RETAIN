"""Tracking of an ended observation over the frame buffer with SAM 3 (spec tracking 2.3-2.7).

The planning and answer rules are pure functions; `Sam3Tracker` runs the tracker. SAM 3 (facebookresearch/sam3) is
an optional dependency: `pip install retain[track]`.
"""

from __future__ import annotations

import bisect
import contextlib
import dataclasses
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Sequence

import numpy as np
import torch

from retain.config import RetainConfig, TrackConfig
from retain.types import NO_BOX, Box, Candidate, TrackPlan, TrackRecord, TrackStep, WriteRecord

INPUT_MEAN = 0.5
INPUT_STD = 0.5
"""SAM 3 input normalisation, (x - mean) / std on [0, 1] pixels."""
POINT_SQUASH = 518
"""Side of the square squash that region points are given in (the region backbone's input size)."""


# ----------------------------------------------------------------------------------------------------------------
# Plans (spec tracking 2.3-2.4)
# ----------------------------------------------------------------------------------------------------------------

def track_moment(f_last: int, written_frames: Sequence[int], gap_frames: int, query_frame: int) -> tuple[int, bool]:
    """(moment, closed): the first written frame > f_last + gap_frames if it is before the query, else query - 1."""
    i = bisect.bisect_right(written_frames, int(f_last) + int(gap_frames))
    if i < len(written_frames) and int(written_frames[i]) < int(query_frame):
        return int(written_frames[i]), True
    return int(query_frame) - 1, False


def best_write(writes: Sequence[WriteRecord], lo: int, hi: int) -> Optional[WriteRecord]:
    """Write in [lo, hi] with the highest (post_cos, frame): ties go to the later frame."""
    inside = [w for w in writes if lo <= int(w.frame) <= hi]
    if not inside:
        return None
    return max(inside, key=lambda w: (float(w.post_cos), int(w.frame)))


def _buffer_floor(moment: int, length: int) -> int:
    return max(0, int(moment) - int(length) + 1)


def plan_track(qid: str, candidate: Candidate, query_frame: int, written_frames: Sequence[int],
               cfg: RetainConfig) -> Optional[TrackPlan]:
    """Plan of a candidate: moment, window lo = max(s_j, moment - B + 1), hi = min(f_last + delta, moment),
    buffer floor, horizon = query - 1 and the start write. None if it has fewer than `min_writes` writes or no
    write inside the window."""
    obs, f_last = candidate.observation, int(candidate.frame)
    writes, run_start = obs.writes, int(obs.start_frame)
    if not writes or int(writes[-1].frame) != f_last or int(writes[0].frame) < run_start:
        raise ValueError(f"{qid}: writes {[w.frame for w in writes]} do not end at f_last {f_last} "
                         f"inside the observation starting at {run_start}")
    if obs.n_writes < len(writes):
        raise ValueError(f"{qid}: n_writes {obs.n_writes} < kept writes {len(writes)}")
    if obs.n_writes < cfg.track.min_writes:
        return None
    gap = round(cfg.read.window_gap_sec * cfg.frames.source_fps)
    buf = cfg.buffer_frames
    moment, closed = track_moment(f_last, written_frames, gap, query_frame)
    lo, hi = max(run_start, moment - buf + 1), min(f_last + cfg.read.end_pad_frames, moment)
    best = best_write(writes, lo, hi) if lo <= hi else None
    if best is None:
        return None
    if not lo <= best.frame <= hi <= moment < int(query_frame):
        raise ValueError(f"{qid}: plan {lo}..{hi} start {best.frame} moment {moment} query {query_frame}")
    return TrackPlan(qid=qid, candidate=int(candidate.index), slot=int(candidate.slot), moment=moment, closed=closed,
                     lo=lo, hi=hi, buffer_floor=_buffer_floor(moment, buf), horizon=int(query_frame) - 1,
                     start=int(best.frame), token_row=int(best.token_row), start_cos=float(best.post_cos))


def group_plans(plans: Sequence[TrackPlan], max_objects: int) -> list[list[TrackPlan]]:
    """Unique plan keys grouped by (buffer_floor, moment, start), at most `max_objects` per group.

    One plan per key; it carries the largest horizon of the plans sharing the key (each query is cut at its own
    horizon when answered). Groups and the plans inside them are in (buffer_floor, moment, start, token_row) order.
    """
    if max_objects < 1:
        raise ValueError(f"max_objects must be >= 1, got {max_objects}")
    unique: dict[str, TrackPlan] = {}
    for p in plans:
        kept = unique.get(p.key)
        if kept is None or p.horizon > kept.horizon:
            unique[p.key] = p if kept is None else dataclasses.replace(kept, horizon=p.horizon)
    by: dict[tuple[int, int, int], list[TrackPlan]] = {}
    for p in sorted(unique.values(), key=lambda p: (p.buffer_floor, p.moment, p.start, p.token_row)):
        by.setdefault((p.buffer_floor, p.moment, p.start), []).append(p)
    return [objs[i:i + max_objects] for _, objs in sorted(by.items()) for i in range(0, len(objs), max_objects)]


# ----------------------------------------------------------------------------------------------------------------
# Prompts, boxes and the lost rule (spec tracking 2.5)
# ----------------------------------------------------------------------------------------------------------------

def prompt_point(point_yx: np.ndarray, size: int,
                 image_wh: Optional[tuple[int, int]] = None) -> tuple[float, float]:
    """Relative (x, y) prompt from an int16 (y, x) region point in the `size` squash: (x / size, y / size).

    With `image_wh` the value goes through image pixels first, x_px = x * W / size and x_px / W, which is how the
    reference tracks were prompted (the result can differ from x / size in the last bit).
    """
    y, x = float(point_yx[0]), float(point_yx[1])
    if image_wh is None:
        return x / size, y / size
    w, h = float(image_wh[0]), float(image_wh[1])
    return (x * w / size) / w, (y * h / size) / h


def mask_box(mask: torch.Tensor) -> Optional[Box]:
    """Integer corner box of `mask > 0` with exclusive x1, y1; None if the mask is empty.

    `mask` is [H, W] or one object's [1, ..., 1, H, W] logits (or a boolean mask).
    """
    h, w = int(mask.shape[-2]), int(mask.shape[-1])
    if mask.numel() != h * w:
        raise ValueError(f"mask_box takes one object's mask, got shape {tuple(mask.shape)}")
    m = mask.reshape(h, w) > 0
    rows, cols = m.any(dim=1), m.any(dim=0)
    if not bool(rows.any()):
        return None
    y0 = int(rows.float().argmax())
    y1 = h - int(rows.flip(0).float().argmax())
    x0 = int(cols.float().argmax())
    x1 = w - int(cols.flip(0).float().argmax())
    return float(x0), float(y0), float(x1), float(y1)


def is_lost(step: TrackStep, cfg: TrackConfig) -> bool:
    """A step is lost if it has no box or its score is below `lost_score`."""
    return step.box is None or float(step.score) < float(cfg.lost_score)


def cut_lost(steps: Sequence[TrackStep], limit: int, cfg: TrackConfig) -> tuple[TrackStep, ...]:
    """Steps up to and including the `limit`-th consecutive lost step (all steps if there is none).

    This is what a tracker with patience `limit` records; cutting a record of a larger patience is exact because
    the buffered passes always run their full range.
    """
    if limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")
    run = 0
    for i, step in enumerate(steps):
        run = run + 1 if is_lost(step, cfg) else 0
        if run >= limit:
            return tuple(steps[:i + 1])
    return tuple(steps)


def span(steps: Sequence[TrackStep], limit: int, cfg: TrackConfig,
         beyond: Callable[[int], bool] | None = None) -> dict[int, Optional[Box]]:
    """Frame -> box of a recorded direction: stop at the `limit`-th consecutive lost step or when `beyond(frame)`;
    trailing lost steps dropped; shorter lost runs inside kept as None."""
    out: dict[int, Optional[Box]] = {}
    pending: list[int] = []
    for step in steps:
        f = int(step.frame)
        if beyond is not None and beyond(f):
            break
        if is_lost(step, cfg):
            pending.append(f)
            if len(pending) >= limit:
                break
            continue
        out.update({p: None for p in pending})
        out[f] = step.box
        pending = []
    return out


def answer_boxes(record: TrackRecord, query_frame: int, cfg: TrackConfig) -> dict[int, Optional[Box]]:
    """Boxes of a track answering a query (backward then forward, forward wins), tracker image px, frames < query."""
    upper = int(query_frame) - 1
    if upper > record.horizon:
        raise ValueError(f"track {record.key} was tracked up to {record.horizon}, the query needs {upper}")
    forward = span(record.forward, cfg.lost_limit_forward, cfg, beyond=lambda f: f > upper)
    backward = span(record.backward, cfg.lost_limit_backward, cfg)
    boxes = {**backward, **forward}
    if boxes and (max(boxes) > upper or min(boxes) < record.buffer_floor):
        raise RuntimeError(f"track {record.key} answers frames {min(boxes)}..{max(boxes)} outside the buffer "
                           f"floor {record.buffer_floor} / query {query_frame}")
    return boxes


def annotation_scale(image_wh: tuple[int, int], annotation_wh: tuple[int, int]) -> tuple[float, float]:
    """(sx, sy) taking tracker image px to annotation px: (W_ann / W_img, H_ann / H_img)."""
    return float(annotation_wh[0]) / image_wh[0], float(annotation_wh[1]) / image_wh[1]


def response_track(boxes: dict[int, Optional[Box]], scale: tuple[float, float]
                   ) -> tuple[tuple[int, float, float, float, float], ...]:
    """Every frame of [min, max] of `boxes`, scaled to annotation px by (sx, sy); NO_BOX where there is no box."""
    if not boxes:
        return ()
    sx, sy = scale
    out = []
    for f in range(min(boxes), max(boxes) + 1):
        b = boxes.get(f)
        box = NO_BOX if b is None else (float(b[0] * sx), float(b[1] * sy), float(b[2] * sx), float(b[3] * sy))
        out.append((f, *box))
    return tuple(out)


# ----------------------------------------------------------------------------------------------------------------
# Frames (spec tracking 2.5.1-2.5.2)
# ----------------------------------------------------------------------------------------------------------------

def to_input(image: np.ndarray, size: int) -> torch.Tensor:
    """float16 [3, size, size] tracker input of a uint8 RGB image: PIL bilinear resize, [0, 1], (x - 0.5) / 0.5."""
    import torchvision.transforms.functional as F
    from PIL import Image

    t = F.to_tensor(F.resize(Image.fromarray(image), [size, size])).to(torch.float16)
    mean = torch.full((3, 1, 1), INPUT_MEAN, dtype=torch.float16)
    std = torch.full((3, 1, 1), INPUT_STD, dtype=torch.float16)
    return (t - mean) / std


class ClipFrames:
    """The frames of one clip that exist, read on demand as tracker inputs (LRU of `keep` inputs).

    frame_numbers: existing native frames; read(frame) -> uint8 RGB [H, W, 3]. Missing frames are not frames: they
    are skipped by the tracker and appear as NO_BOX inside a response window.
    """

    def __init__(self, frame_numbers: Sequence[int], read: Callable[[int], np.ndarray], size: int,
                 keep: int = 256) -> None:
        self.present = sorted(int(f) for f in frame_numbers)
        self.read, self.size, self.keep = read, int(size), int(keep)
        self.image_hw: Optional[tuple[int, int]] = None
        self._cache: OrderedDict[int, torch.Tensor] = OrderedDict()

    def frames_in(self, lo: int, hi: int) -> list[int]:
        """Existing frames of [lo, hi], increasing."""
        return self.present[bisect.bisect_left(self.present, int(lo)):bisect.bisect_right(self.present, int(hi))]

    def input(self, frame: int) -> torch.Tensor:
        frame = int(frame)
        if frame in self._cache:
            self._cache.move_to_end(frame)
            return self._cache[frame]
        image = self.read(frame)
        hw = (int(image.shape[0]), int(image.shape[1]))
        if self.image_hw is not None and hw != self.image_hw:
            raise ValueError(f"frame {frame} has size {hw}, the clip's frames are {self.image_hw}")
        self.image_hw = hw
        self._cache[frame] = to_input(image, self.size)
        while len(self._cache) > self.keep:
            self._cache.popitem(last=False)
        return self._cache[frame]


class _SequenceView:
    """The `images` sequence of a tracker state: local index -> input of the group's k-th frame."""

    def __init__(self, frames: ClipFrames, seq: Sequence[int]) -> None:
        self.frames, self.seq = frames, list(seq)

    def __len__(self) -> int:
        return len(self.seq)

    def __getitem__(self, k: int) -> torch.Tensor:
        return self.frames.input(self.seq[k])


# ----------------------------------------------------------------------------------------------------------------
# SAM 3 (spec tracking 2.5, pitfalls 1, 2, 8, 9)
# ----------------------------------------------------------------------------------------------------------------

def tracker_state_dict(checkpoint: dict) -> dict:
    """Tracker weights of a SAM 3 checkpoint: `tracker.*` -> `*`, `detector.backbone.vision_backbone.*` ->
    `backbone.vision_backbone.*` (the key names of the official sam3.pt); everything else dropped."""
    remap = {"tracker.": "", "detector.backbone.vision_backbone.": "backbone.vision_backbone."}
    absent = [old for old in remap if not any(k.startswith(old) for k in checkpoint)]
    if absent:
        raise ValueError(f"SAM 3 checkpoint has no {absent} keys")
    return {new + k[len(old):]: v for k, v in checkpoint.items() for old, new in remap.items() if k.startswith(old)}


@contextlib.contextmanager
def _keep_tf32() -> Iterator[None]:
    """Importing sam3 switches TF32 on; restore the flags so the rest of the process is unchanged."""
    old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old


def _build_model() -> Any:
    """SAM 3 tracker with its own vision backbone, no weights, on the CPU."""
    from sam3.model_builder import build_tracker

    model = build_tracker(apply_temporal_disambiguation=True, with_backbone=True)
    # The builder enables this for interactive clicks; here it would erase the forward pass's memory at the start
    # of the backward pass.
    model.clear_non_cond_mem_around_input = False
    # The predictor enters a process-wide bf16 autocast in __init__; leave it so only tracking runs in bf16.
    ctx = getattr(model, "bf16_context", None)
    if ctx is not None:
        ctx.__exit__(None, None, None)
        model.bf16_context = None
    return model


class _Directions:
    """Per object the recorded steps of one direction, its consecutive-lost count and whether it is done."""

    def __init__(self, n: int, limit: int, cfg: TrackConfig) -> None:
        self.steps: list[list[TrackStep]] = [[] for _ in range(n)]
        self.run, self.done = [0] * n, [False] * n
        self.limit, self.cfg = limit, cfg

    def record(self, o: int, step: TrackStep) -> None:
        self.steps[o].append(step)
        self.run[o] = self.run[o] + 1 if is_lost(step, self.cfg) else 0
        self.done[o] = self.run[o] >= self.limit


class Sam3Tracker:
    """SAM 3 video tracker, one inference state per object, bf16 autocast for tracking only.

    The states of a group advance in lockstep and share one backbone pass per frame. A batched SAM 3 state would
    change the tracks, so objects never share a state.
    """

    def __init__(self, model: Any, cfg: TrackConfig, device: torch.device | str) -> None:
        self.model, self.cfg, self.device = model, cfg, torch.device(device)
        self._cached: tuple[Any, Any, Any] = (None, None, None)
        model._get_image_feature = self._feature  # instance attribute: the class method stays untouched

    @classmethod
    def load(cls, checkpoint: str | Path, cfg: TrackConfig, device: torch.device | str) -> "Sam3Tracker":
        """Build the tracker and load `tracker.*` / `detector.backbone.vision_backbone.*` weights strictly."""
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError(f"the SAM 3 tracker runs on CUDA only, got device {device}")
        path = Path(checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f"SAM 3 checkpoint missing: {path}")
        with _keep_tf32():
            model = _build_model()
        if int(getattr(model, "image_size", cfg.image_size)) != cfg.image_size:
            raise ValueError(f"SAM 3 input size {model.image_size} != track.image_size {cfg.image_size}")
        state = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
        state = state["model"] if isinstance(state.get("model"), dict) else state
        missing, unexpected = model.load_state_dict(tracker_state_dict(state), strict=False)
        if missing or unexpected:
            raise RuntimeError(f"{path}: {len(missing)} missing keys {missing[:5]}, "
                               f"{len(unexpected)} unexpected keys {unexpected[:5]}")
        return cls(model.to(device).eval(), cfg, device)

    def _autocast(self) -> Any:
        if self.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return torch.autocast("cpu", enabled=False)

    def _feature(self, inference_state: dict, frame_idx: int, batch_size: int) -> tuple:
        """The tracker's per-frame image features, computed once per (frame sequence, frame) for all states."""
        if int(batch_size) != 1:
            raise ValueError(f"one object per SAM 3 state, got batch size {batch_size}")
        key = (id(inference_state["images"]), int(frame_idx))
        if self._cached[0] != key:
            image = inference_state["images"][frame_idx].to(self.device).float().unsqueeze(0)
            self._cached = (key, image, self.model.forward_image(image))
        return (self._cached[1],) + tuple(self.model._prepare_backbone_features(self._cached[2]))

    def _states(self, view: _SequenceView, hw: tuple[int, int], n: int) -> list[dict]:
        offload = n * len(view) > self.cfg.offload_object_frames
        return [{**self.model.init_state(video_height=hw[0], video_width=hw[1], num_frames=len(view),
                                         offload_state_to_cpu=offload), "images": view} for _ in range(n)]

    def _prompt(self, states: list[dict], points: Sequence[np.ndarray], k0: int, hw: tuple[int, int]) -> None:
        """One positive click per state at local frame k0, then the prompt frame's memory."""
        for state, point in zip(states, points):
            x, y = prompt_point(point, POINT_SQUASH, image_wh=(hw[1], hw[0]))
            self.model.add_new_points_or_box(
                inference_state=state, frame_idx=k0, obj_id=0, clear_old_points=True, rel_coordinates=True,
                points=torch.tensor([[x, y]], dtype=torch.float32), labels=torch.tensor([1], dtype=torch.int32))
            self.model.propagate_in_video_preflight(state, run_mem_encoder=True)

    def _pass(self, states: list[dict], seq: Sequence[int], k_from: int, n_max: int, reverse: bool,
              acc: _Directions, skip: Optional[int] = None, live: bool = False) -> None:
        """One propagation over all states in lockstep. Buffered passes (live=False) run their full range and only
        stop recording; the live pass does not run objects already done and closes each once it is done."""
        gens = {o: self.model.propagate_in_video(state, start_frame_idx=k_from, max_frame_num_to_track=n_max,
                                                 reverse=reverse, tqdm_disable=True)
                for o, state in enumerate(states) if not (live and acc.done[o])}
        while gens:
            for o in list(gens):
                got = next(gens[o], None)
                if got is None:
                    del gens[o]
                    continue
                kk, _, _, video_res_masks, scores = got
                if kk == skip or acc.done[o]:
                    continue
                score = float(scores.float().reshape(-1)[0])
                acc.record(o, TrackStep(frame=int(seq[kk]), box=mask_box(video_res_masks), score=score))
                if live and acc.done[o]:
                    gens.pop(o).close()

    def track_group(self, plans: Sequence[TrackPlan], points: Sequence[np.ndarray],
                    frames: ClipFrames) -> list[TrackRecord]:
        """Track one group: forward from start to moment, backward from start to the buffer floor (start
        skipped), then live forward to the horizon with the forward lost counter carried over.

        plans: one group of `group_plans`; points: per plan the int16 (y, x) region point of its start token;
        frames: the clip's frames. The group's frames are the existing frames of [buffer_floor, max horizon].
        """
        if not plans or len(points) != len(plans):
            raise ValueError(f"need one point per plan, got {len(points)} points for {len(plans)} plans")
        floor, moment, start = plans[0].buffer_floor, plans[0].moment, plans[0].start
        if any((p.buffer_floor, p.moment, p.start) != (floor, moment, start) for p in plans):
            raise ValueError("a group shares (buffer_floor, moment, start)")
        horizon = max(p.horizon for p in plans)
        seq = frames.frames_in(floor, horizon)
        if start not in seq:
            raise ValueError(f"start frame {start} of {plans[0].key} is missing")
        frames.input(start)
        hw = frames.image_hw
        k0, kc, n = seq.index(start), bisect.bisect_right(seq, int(moment)) - 1, len(plans)
        fwd = _Directions(n, self.cfg.lost_limit_forward, self.cfg)
        bwd = _Directions(n, self.cfg.lost_limit_backward, self.cfg)
        view = _SequenceView(frames, seq)
        try:
            with torch.inference_mode(), self._autocast():
                states = self._states(view, hw, n)
                self._prompt(states, points, k0, hw)
                self._pass(states, seq, k0, kc - k0, False, fwd)
                if k0 > 0:
                    self._pass(states, seq, k0, k0, True, bwd, skip=k0)
                if kc + 1 < len(seq) and not all(fwd.done):
                    self._pass(states, seq, kc + 1, len(seq) - 1 - (kc + 1), False, fwd, live=True)
        finally:
            self._cached = (None, None, None)  # no backbone output outlives the group
        return [TrackRecord(key=p.key, buffer_floor=floor, moment=moment, horizon=horizon, start=start,
                            token_row=p.token_row, image_wh=(hw[1], hw[0]), forward=tuple(fwd.steps[o]),
                            backward=tuple(bwd.steps[o])) for o, p in enumerate(plans)]
