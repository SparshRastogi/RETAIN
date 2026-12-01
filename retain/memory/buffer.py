"""Rolling frame buffer of the last B seconds (spec tracking 2.3-2.4, memory_write 2.7)."""

from __future__ import annotations

from collections import deque
from typing import Iterator, Optional

import numpy as np


def buffer_frames(buffer_sec: float, fps: float) -> int:
    """Buffer length in native frames, round(buffer_sec * fps)."""
    n = int(round(float(buffer_sec) * float(fps)))
    if n < 1:
        raise ValueError(f"a buffer must hold >= 1 native frame, got {buffer_sec} s at {fps} fps")
    return n


def buffer_floor(moment: int, length: int) -> int:
    """First frame of the buffer held at `moment`: max(0, moment - length + 1)."""
    if length < 1:
        raise ValueError(f"buffer length must be >= 1, got {length}")
    return max(0, int(moment) - int(length) + 1)


class FrameBuffer:
    """Keeps the frames of the last `length` native frames; older frames are dropped."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError(f"buffer length must be >= 1, got {length}")
        self._length = int(length)
        self._frames: deque[tuple[int, np.ndarray]] = deque()

    @property
    def length(self) -> int:
        return self._length

    def push(self, frame_number: int, image: np.ndarray) -> None:
        """Add a frame (frame numbers must increase)."""
        frame = int(frame_number)
        if self._frames and frame <= self._frames[-1][0]:
            raise ValueError(f"frame {frame} pushed after frame {self._frames[-1][0]}: frames must increase")
        self._frames.append((frame, image))
        low = buffer_floor(frame, self._length)
        while self._frames[0][0] < low:
            self._frames.popleft()

    def get(self, frame_number: int) -> Optional[np.ndarray]:
        for frame, image in self._frames:
            if frame == frame_number:
                return image
        return None

    def frames_in(self, lo: int, hi: int) -> Iterator[tuple[int, np.ndarray]]:
        """Buffered frames with lo <= frame <= hi, increasing."""
        return ((f, image) for f, image in list(self._frames) if lo <= f <= hi)

    @property
    def floor(self) -> int:
        """Oldest frame number still held."""
        if not self._frames:
            raise RuntimeError("the frame buffer is empty")
        return self._frames[0][0]

    def __len__(self) -> int:
        return len(self._frames)
