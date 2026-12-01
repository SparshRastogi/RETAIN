"""Slot memory write: association at theta, merge with mu, observations with gap g, LRU eviction
(spec memory_write 2.1-2.7).

The numerics follow the reference exactly: tokens are L2-normalised in float32 and stored in float16, the bank and
all similarities are float32, and the batched einsum shapes of the reference are kept so that the reductions run in
the same order. Decisions at a cosine close to theta cascade through every later frame.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass, replace
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from retain.config import RetainConfig
from retain.types import ADD, UPDATE, FrameWrite, Observation, SlotBank, WriteRecord

EVICT_AGE_SCALE = 5.0
"""Scale of the eviction key 5 * log1p(age) of the reference rule (spec memory_write 2.4.4)."""

DTYPES = {"float16": torch.float16, "float32": torch.float32, "float64": torch.float64}
"""Config dtype names."""

_COS_EPS = 1e-12


def new_bank(num_slots: int, dim: int, device: torch.device | str, dtype: torch.dtype = torch.float32) -> SlotBank:
    """An empty bank (all fields zero, no slot used)."""
    if num_slots < 1 or dim < 1:
        raise ValueError(f"a bank needs num_slots, dim >= 1, got {(num_slots, dim)}")
    zeros = torch.zeros(num_slots, device=device, dtype=dtype)
    return SlotBank(a=torch.zeros(num_slots, dim, device=device, dtype=dtype), t_last=zeros,
                    f_last=torch.zeros(num_slots, device=device, dtype=torch.long), t_add=zeros.clone(),
                    n_upd=zeros.clone(), used=torch.zeros(num_slots, device=device, dtype=torch.bool),
                    c_last=torch.zeros(num_slots, 2, device=device, dtype=dtype))


def prepare_tokens(tokens: np.ndarray, device: torch.device | str, store_dtype: torch.dtype) -> torch.Tensor:
    """L2-normalise float16 cache tokens in float32 on the CPU, then move them to `device` in the store dtype.

    The norm is reduced on the CPU, as in the reference, because a device reduction can differ in the last bit and
    flip the float16 rounding of a stored token (spec memory_write 2.1.2).
    """
    if tokens.ndim != 2:
        raise ValueError(f"tokens must be [n, D], got shape {tokens.shape}")
    x = torch.from_numpy(np.ascontiguousarray(tokens))
    if not bool(torch.isfinite(x).all()):
        raise ValueError("non-finite region tokens")
    work = torch.promote_types(x.dtype, torch.float32)
    return F.normalize(x.to(work), dim=-1).to(device=device, dtype=store_dtype)


def token_centers(points: np.ndarray, size: int) -> np.ndarray:
    """(cx, cy) float32 [n, 2] in [0, 1] of int16 (y, x) region points in the `size` x `size` squash."""
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"points must be [n, 2], got shape {points.shape}")
    return (points.astype(np.float64) / float(size))[:, ::-1].astype(np.float32)


def frames_before(frame_numbers: Sequence[int], query_frame: int) -> int:
    """Number of written frames a query at `query_frame` sees: those with frame number < query_frame.

    The memory is read before the first frame with frame number >= query_frame is written (spec memory_write 2.3).
    """
    return bisect_left(list(frame_numbers), int(query_frame))


def _check_tokens(bank: SlotBank, tokens: torch.Tensor) -> None:
    if tokens.ndim != 2 or tokens.shape[1] != bank.a.shape[1]:
        raise ValueError(f"tokens must be [n, {bank.a.shape[1]}], got {tuple(tokens.shape)}")


def similarity(bank: SlotBank, tokens: torch.Tensor) -> torch.Tensor:
    """[n, K] cosine of unit tokens with the slots, in the bank dtype; -inf on unused slots."""
    _check_tokens(bank, tokens)
    # batched form of the reference (one rollout), so the matmul reduces in the same order
    sim = torch.einsum("nd,gkd->gnk", tokens.to(bank.a.dtype), bank.a[None])[0]
    return sim.masked_fill(~bank.used[None, :], -math.inf)


def decide(bank: SlotBank, tokens: torch.Tensor, theta: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per token (action, nearest slot, best cosine) against the bank as it was before this frame.

    Best cosine >= theta -> UPDATE of the nearest slot (equality counts as UPDATE); otherwise ADD; empty bank -> ADD.
    Similarities are computed in the bank dtype.
    """
    sim = similarity(bank, tokens)
    n = sim.shape[0]
    if n == 0 or not bool(bank.used.any()):
        zero = torch.zeros(n, dtype=torch.long, device=sim.device)
        return torch.full_like(zero, ADD), zero, torch.zeros(n, dtype=sim.dtype, device=sim.device)
    # top-2 as in the reference: its first index decides the nearest slot on equal cosines
    top = sim.topk(min(2, sim.shape[1]), dim=-1)
    best, nearest = top.values[:, 0], top.indices[:, 0]
    # theta is compared in the bank dtype, like the reference's sharp * (c1 - theta) logits
    is_update = best >= torch.tensor(theta, dtype=best.dtype, device=best.device)
    actions = torch.where(is_update, torch.full_like(nearest, UPDATE), torch.full_like(nearest, ADD))
    return actions, nearest, best


def eviction_order(bank: SlotBank, protected: torch.Tensor, need: int, time_sec: float) -> torch.Tensor:
    """`need` slots to evict, least recently updated first, among used slots not updated in this frame.

    Order is `torch.topk(key, need).indices` with key = `5 * log1p(max(0, time_sec - t_last))` on eligible slots
    and -inf elsewhere (the reference behaviour, ties included). Fails if fewer slots are eligible.
    """
    if need <= 0:
        return torch.zeros(0, dtype=torch.long, device=bank.used.device)
    eligible = bank.used & ~protected
    if need > int(eligible.sum()):
        raise RuntimeError(f"{need} evictions needed but only {int(eligible.sum())} slots are eligible")
    age = (float(time_sec) - bank.t_last).clamp(min=0).log1p()
    key = (EVICT_AGE_SCALE * age).masked_fill(~eligible, -math.inf)
    return key[None].topk(need, dim=1).indices[0]


def _check_write(bank: SlotBank, actions: torch.Tensor, nearest: torch.Tensor, evict: torch.Tensor,
                 updated: torch.Tensor) -> None:
    upd = actions == UPDATE
    if bool((upd & ~bank.used[nearest]).any()):
        raise ValueError("an UPDATE token targets an unused slot")
    need = max(0, int((actions == ADD).sum()) - int((~bank.used).sum()))
    if evict.numel() != need:
        raise ValueError(f"eviction order must list exactly {need} slots, got {evict.numel()}")
    if need and (bool((~(bank.used & ~updated)[evict]).any()) or evict.unique().numel() != need):
        raise ValueError("eviction order names a repeated, unused or just-updated slot")


def _merge_updates(bank: SlotBank, x: torch.Tensor, cxcy: torch.Tensor, frame_number: int, time_sec: float,
                   actions: torch.Tensor, nearest: torch.Tensor, merge_rate: float) -> tuple[SlotBank, torch.Tensor]:
    """UPDATE tokens: a <- normalise((1 - mu) a + mu mean(x)), c_last <- mean centre; -> (bank, updated [K])."""
    k = bank.used.shape[0]
    onehot = (F.one_hot(nearest, k).to(x.dtype) * (actions == UPDATE)[:, None].to(x.dtype))[None]
    cnt = onehot.sum(1)[0]
    hit = cnt > 0
    mean = torch.einsum("gnk,nd->gkd", onehot, x)[0] / cnt.clamp(min=1)[:, None]
    merged = F.normalize((1 - merge_rate) * bank.a + merge_rate * mean, dim=-1)
    c_mean = torch.einsum("gnk,nc->gkc", onehot, cxcy)[0] / cnt.clamp(min=1)[:, None]
    out = SlotBank(a=torch.where(hit[:, None], merged, bank.a), t_last=bank.t_last.masked_fill(hit, time_sec),
                   f_last=bank.f_last.masked_fill(hit, frame_number), t_add=bank.t_add, n_upd=bank.n_upd + cnt,
                   used=bank.used, c_last=torch.where(hit[:, None], c_mean, bank.c_last))
    return out, hit


def apply_write(bank: SlotBank, tokens: torch.Tensor, centers: torch.Tensor, frame_number: int, time_sec: float,
                actions: torch.Tensor, nearest: torch.Tensor, evict: torch.Tensor,
                merge_rate: float) -> tuple[SlotBank, torch.Tensor]:
    """Write one frame into a new bank: UPDATEs first, then ADDs into free slots (ascending index) and then the
    evicted slots (in `evict` order); ADD tokens take targets in row order.

    An ADD stores the token cast to the bank dtype without renormalising. -> (bank, slot of each token, -1 = SKIP).
    """
    _check_tokens(bank, tokens)
    n, k = tokens.shape[0], bank.used.shape[0]
    if n > k:
        raise ValueError(f"{n} tokens in one frame > K = {k} slots")
    x = tokens.to(bank.a.dtype)
    cxcy = centers.to(device=bank.a.device, dtype=bank.a.dtype)
    mid, updated = _merge_updates(bank, x, cxcy, int(frame_number), float(time_sec), actions, nearest, merge_rate)
    _check_write(bank, actions, nearest, evict, updated)
    rows = (actions == ADD).nonzero().flatten()
    targets = torch.cat([(~bank.used).nonzero().flatten(), evict.to(bank.used.device)])[: rows.numel()]
    a, t_last, f_last, t_add = mid.a.clone(), mid.t_last.clone(), mid.f_last.clone(), mid.t_add.clone()
    n_upd, used, c_last = mid.n_upd.clone(), mid.used.clone(), mid.c_last.clone()
    a[targets] = x[rows]
    t_last[targets], t_add[targets], f_last[targets] = float(time_sec), float(time_sec), int(frame_number)
    n_upd[targets], used[targets], c_last[targets] = 1.0, True, cxcy[rows]
    slots = torch.where(actions == UPDATE, nearest, torch.full_like(nearest, -1))
    slots[rows] = targets
    return SlotBank(a, t_last, f_last, t_add, n_upd, used, c_last), slots


def _cos(a: torch.Tensor, xs: torch.Tensor) -> list[float]:
    """Row-wise cosine in float64 on the CPU."""
    return ((a * xs).sum(1) / (a.norm(dim=1) * xs.norm(dim=1)).clamp_min(_COS_EPS)).tolist()


def frame_writers(bank: SlotBank, tokens: torch.Tensor, actions: torch.Tensor, nearest: torch.Tensor,
                  slots: torch.Tensor) -> dict[int, tuple[int, bool]]:
    """{slot: (writing token row in the frame, is ADD)} for the slots written this frame, ascending slot order.

    ADD -> the first ADD token holding the same vector as the slot; UPDATE -> among the tokens merged into the slot,
    the one with the largest cosine to the slot after the write (first row on ties, and among identical tokens). `bank` is the bank after the
    write. Computed on the CPU in the bank dtype, as in the reference.
    """
    written = slots[slots >= 0].unique().cpu()
    if written.numel() == 0:
        return {}
    a = bank.a[written.to(bank.a.device)].cpu()
    xs = tokens.to(bank.a.dtype).cpu()
    acts, near, added = actions.cpu(), nearest.cpu(), set(slots[actions == ADD].cpu().tolist())
    cos = a @ xs.T
    out: dict[int, tuple[int, bool]] = {}
    for w, slot in enumerate(written.tolist()):
        if slot in added:
            cand = (acts == ADD) & (xs == a[w]).all(dim=1)
            out[slot] = (int(cand.nonzero()[0, 0]), True)
        else:
            out[slot] = (update_writer(cos[w], (acts == UPDATE) & (near == slot), xs), False)
    return out


def update_writer(cos: torch.Tensor, cand: torch.Tensor, xs: torch.Tensor) -> int:
    """Row of the UPDATE token that writes a slot: the largest cosine among the candidate rows, first row on ties.

    Identical tokens tie in exact arithmetic, but fp32 matrix products can order them by one ULP depending on the
    hardware; the first of the identical rows is taken, which is what the reference run did in every such case.
    """
    best = int(cos.masked_fill(~cand, -math.inf).argmax())
    same = cand & (xs == xs[best]).all(dim=1)
    return int(same.nonzero()[0, 0])


@dataclass(frozen=True)
class _SlotHistory:
    """Current observation of one slot: start s_j and its writes H_j (pruned) with their total count."""

    start_frame: int
    start_sec: float
    writes: tuple[WriteRecord, ...]
    n_writes: int


def _next_history(old: Optional[_SlotHistory], record: WriteRecord, is_add: bool, prev_frame: int,
                  time_sec: float, gap_frames: int, horizon: int) -> _SlotHistory:
    """An UPDATE within g native frames of the previous write continues the observation; anything else starts one.

    Continuing writes keep the entries with frame > frame - horizon (the buffer cannot hold older frames).
    """
    frame = record.frame
    if old is None or is_add or frame - prev_frame > gap_frames:
        return _SlotHistory(frame, time_sec, (record,), 1)
    kept = tuple(w for w in old.writes if w.frame > frame - horizon)
    return replace(old, writes=kept + (record,), n_writes=old.n_writes + 1)


class SlotMemory:
    """K object slots written frame by frame; tracks each slot's current observation and its writes H_j."""

    def __init__(self, cfg: RetainConfig, dim: int, device: torch.device | str) -> None:
        mem = cfg.memory
        self._theta, self._merge_rate = mem.theta, mem.merge_rate
        self._gap_frames, self._horizon = cfg.gap_frames, cfg.buffer_frames
        self._store_dtype = DTYPES[mem.store_dtype]
        self._bank = new_bank(mem.num_slots, dim, device, DTYPES[mem.bank_dtype])
        self._history: tuple[Optional[_SlotHistory], ...] = (None,) * mem.num_slots
        self._last_frame: Optional[int] = None

    @property
    def bank(self) -> SlotBank:
        return self._bank

    def write(self, tokens: torch.Tensor, centers: np.ndarray, frame_number: int, time_sec: float,
              token_rows: np.ndarray) -> FrameWrite:
        """Write one frame: UPDATEs first (mean of the tokens per slot, then merge), then ADDs into free slots
        (ascending index) and evicted slots (eviction order).

        tokens: store dtype [n, D] unit rows; centers: float [n, 2] (cx, cy) in [0, 1]; time_sec: float32 value;
        token_rows: int64 [n] global rows of the tokens in the clip cache.
        """
        frame, n = int(frame_number), int(tokens.shape[0])
        self._check_frame(tokens, centers, frame, token_rows)
        t = float(np.float32(time_sec))
        if n == 0:
            return FrameWrite(frame, t, np.zeros(0, np.int8), np.zeros(0, np.int64), ())
        prev = self._bank
        actions, nearest, _ = decide(prev, tokens, self._theta)
        updated = torch.zeros_like(prev.used)
        updated[nearest[actions == UPDATE]] = True
        need = max(0, int((actions == ADD).sum()) - int((~prev.used).sum()))
        evict = eviction_order(prev, updated, need, t)
        bank, slots = apply_write(prev, tokens, torch.from_numpy(np.ascontiguousarray(centers)), frame, t,
                                  actions, nearest, evict, self._merge_rate)
        self._record_writes(prev, bank, tokens, actions, nearest, slots, frame, t, token_rows)
        self._bank, self._last_frame = bank, frame
        return FrameWrite(frame, t, actions.cpu().numpy().astype(np.int8), slots.cpu().numpy().astype(np.int64),
                          tuple(int(s) for s in evict.tolist()))

    def _check_frame(self, tokens: torch.Tensor, centers: np.ndarray, frame: int, token_rows: np.ndarray) -> None:
        n = int(tokens.shape[0])
        if tokens.dtype != self._store_dtype:
            raise ValueError(f"tokens must be {self._store_dtype} (see prepare_tokens), got {tokens.dtype}")
        if n > self._bank.used.shape[0]:
            raise ValueError(f"{n} tokens in one frame > K = {self._bank.used.shape[0]} slots")
        if tuple(centers.shape) != (n, 2) or tuple(np.shape(token_rows)) != (n,):
            raise ValueError(f"centers must be [{n}, 2] and token_rows [{n}]")
        if self._last_frame is not None and frame <= self._last_frame:
            raise ValueError(f"frame {frame} written after frame {self._last_frame}: frames must increase")

    def _record_writes(self, prev: SlotBank, bank: SlotBank, tokens: torch.Tensor, actions: torch.Tensor,
                       nearest: torch.Tensor, slots: torch.Tensor, frame: int, time_sec: float,
                       token_rows: np.ndarray) -> None:
        writers = frame_writers(bank, tokens, actions, nearest, slots)
        if not writers:
            return
        index = list(writers)
        rows = [writers[s][0] for s in index]
        xs = tokens[rows].double().cpu()
        post = _cos(bank.a[index].double().cpu(), xs)
        pre = _cos(prev.a[index].double().cpu(), xs)
        prev_frames = prev.f_last[index].cpu().tolist()
        history = list(self._history)
        for i, slot in enumerate(index):
            is_add = writers[slot][1]
            record = WriteRecord(frame, int(token_rows[rows[i]]), float(post[i]), None if is_add else float(pre[i]))
            history[slot] = _next_history(history[slot], record, is_add, prev_frames[i], time_sec,
                                          self._gap_frames, self._horizon)
        self._history = tuple(history)

    def observation(self, slot: int) -> Observation:
        """Current observation of a used slot, with its writes inside the buffer horizon."""
        hist = self._history[slot]
        if hist is None or not bool(self._bank.used[slot]):
            raise ValueError(f"slot {slot} holds no observation")
        return Observation(slot=int(slot), start_frame=hist.start_frame, start_sec=hist.start_sec,
                           last_frame=int(self._bank.f_last[slot]), last_sec=float(self._bank.t_last[slot]),
                           writes=hist.writes, n_writes=hist.n_writes)

    def slots_used(self) -> int:
        return int(self._bank.used.sum())


__all__ = ["EVICT_AGE_SCALE", "DTYPES", "new_bank", "prepare_tokens", "token_centers", "frames_before",
           "similarity", "decide", "eviction_order", "apply_write", "frame_writers", "SlotMemory"]
