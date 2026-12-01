"""Candidate retrieval with temporal suppression, and observation windows (spec read_rerank 2.1, 2.3)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from retain.config import RetainConfig
from retain.memory.slots import SlotMemory
from retain.types import Candidate, SlotBank, Window


def _unit_cue(bank: SlotBank, cue: torch.Tensor | np.ndarray) -> torch.Tensor:
    """The cue cast to the bank dtype and device, then L2-normalised (in that dtype)."""
    q = torch.as_tensor(cue).to(device=bank.a.device, dtype=bank.a.dtype)
    if q.dim() != 1 or q.shape[0] != bank.a.shape[1]:
        raise ValueError(f"cue must be a vector of length {bank.a.shape[1]}, got shape {tuple(q.shape)}")
    return F.normalize(q, dim=0)


def read_slots(bank: SlotBank, cue: torch.Tensor, nms_sec: float) -> list[tuple[int, float, float]]:
    """Full suppressed read: (slot, t_last, score) of used slots ordered by (-score, -t_last), then ascending slot;
    a slot is kept iff |t_last - t_kept| > nms_sec for every kept slot (float32 times compared in float64)."""
    if nms_sec < 0:
        raise ValueError(f"nms_sec must be >= 0, got {nms_sec}")
    q = _unit_cue(bank, cue)
    # Cosines in the bank dtype, then widened; the keep/suppress decision at exactly nms_sec depends on it.
    scores = (bank.a @ q).detach().double().cpu().tolist()
    times = bank.t_last.detach().double().cpu().tolist()
    used = bank.used.detach().cpu().nonzero().flatten().tolist()
    ordered = sorted(used, key=lambda i: (-scores[i], -times[i]))
    kept: list[int] = []
    for i in ordered:
        if all(abs(times[i] - times[j]) > nms_sec for j in kept):
            kept.append(i)
    return [(int(i), float(times[i]), float(scores[i])) for i in kept]


def retrieve(memory: SlotMemory, cue: torch.Tensor, cfg: RetainConfig) -> list[Candidate]:
    """The first N suppressed slots as candidates, with their current observations."""
    bank = memory.bank
    top = read_slots(bank, cue, cfg.read.nms_sec)[:cfg.read.num_candidates]
    if not top:
        return []
    slots = [slot for slot, _, _ in top]
    frames = bank.f_last[slots].detach().cpu().tolist()
    t_add = bank.t_add[slots].detach().double().cpu().tolist()
    n_upd = bank.n_upd[slots].detach().double().cpu().tolist()
    centers = bank.c_last[slots].detach().double().cpu().tolist()
    return [Candidate(index=i, slot=slot, frame=int(frames[i]), t_last=t_last, score=score, t_add=t_add[i],
                      n_upd=n_upd[i], center=(centers[i][0], centers[i][1]), observation=memory.observation(slot))
            for i, (slot, t_last, score) in enumerate(top)]


def observation_window(candidate: Candidate, query_frame: int, end_pad_frames: int) -> Window:
    """[s_j, f_last + delta] clipped to [0, query_frame - 1]; fails if it starts at or after the query."""
    lo, f_last = int(candidate.observation.start_frame), int(candidate.frame)
    if end_pad_frames < 0 or lo > f_last:
        raise ValueError(f"need end_pad_frames >= 0 and start <= f_last, got {end_pad_frames}, {lo} > {f_last}")
    hi = f_last + int(end_pad_frames)
    if query_frame < 1 or lo >= query_frame:
        raise ValueError(f"window [{lo}, {hi}] cannot precede query frame {query_frame}")
    return Window(lo=max(0, lo), hi=min(hi, int(query_frame) - 1))
