"""Small synthetic slot banks and candidates shared by the read tests."""

from __future__ import annotations

import numpy as np
import torch

from retain.types import Candidate, Observation, Query, SlotBank, VisualCrop


def make_bank(a: np.ndarray, t_last, used=None, f_last=None, t_add=None, n_upd=None, c_last=None) -> SlotBank:
    """A bank from per-slot arrays; times are stored as float32 like the reference."""
    a = np.asarray(a, dtype=np.float32)
    k = a.shape[0]
    t_last = np.asarray(t_last, dtype=np.float32)
    return SlotBank(
        a=torch.from_numpy(a),
        t_last=torch.from_numpy(t_last),
        f_last=torch.as_tensor(np.rint(t_last * 5) if f_last is None else f_last, dtype=torch.int64),
        t_add=torch.as_tensor(np.zeros(k) if t_add is None else t_add, dtype=torch.float32),
        n_upd=torch.as_tensor(np.ones(k) if n_upd is None else n_upd, dtype=torch.float32),
        used=torch.as_tensor(np.ones(k, dtype=bool) if used is None else used, dtype=torch.bool),
        c_last=torch.as_tensor(np.full((k, 2), 0.5) if c_last is None else c_last, dtype=torch.float32),
    )


def unit_rows(rng: np.random.Generator, k: int, d: int) -> np.ndarray:
    x = rng.standard_normal((k, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


class FakeMemory:
    """The two members of `SlotMemory` that the read uses."""

    def __init__(self, bank: SlotBank, starts: dict[int, int] | None = None) -> None:
        self.bank = bank
        self.starts = starts or {}

    def observation(self, slot: int) -> Observation:
        last = int(self.bank.f_last[slot])
        start = self.starts.get(slot, last)
        return Observation(slot=slot, start_frame=start, start_sec=start / 5, last_frame=last,
                           last_sec=float(self.bank.t_last[slot]), writes=(), n_writes=1)


def make_query(query_frame: int, crop: VisualCrop | None = None) -> Query:
    crop = crop or VisualCrop(frame_number=0, x=0.0, y=0.0, width=40.0, height=20.0, original_width=400,
                              original_height=200)
    return Query(qid=f"clip:0:{query_frame}", clip_uid="clip", video_uid="video", annotation_index=0,
                 query_set_key="1", query_frame=query_frame, visual_crop=crop)


def make_candidate(index: int, slot: int, frame: int, score: float, t_add: float = 0.0, n_upd: float = 1.0,
                   center=(0.5, 0.5), start: int | None = None) -> Candidate:
    obs = Observation(slot=slot, start_frame=frame if start is None else start, start_sec=0.0, last_frame=frame,
                      last_sec=frame / 5, writes=(), n_writes=1)
    return Candidate(index=index, slot=slot, frame=frame, t_last=float(np.float32(frame / 5)), score=score,
                     t_add=t_add, n_upd=n_upd, center=center, observation=obs)
