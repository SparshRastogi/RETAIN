import numpy as np
import pytest

from retain.config import RetainConfig
from retain.memory.buffer import FrameBuffer, buffer_floor, buffer_frames


def test_buffer_frames_rounds_and_matches_config():
    assert buffer_frames(20.0, 5.0) == 100 == RetainConfig().buffer_frames
    assert buffer_frames(0.3, 5.0) == 2
    with pytest.raises(ValueError):
        buffer_frames(0.05, 5.0)


def test_buffer_floor():
    assert buffer_floor(150, 100) == 51
    assert buffer_floor(40, 100) == 0
    assert buffer_floor(99, 100) == 0


def test_buffer_keeps_the_last_length_frames():
    buf = FrameBuffer(3)
    for f in range(6):
        buf.push(f, np.full((1,), f))
    assert len(buf) == 3 and buf.floor == 3 == buffer_floor(5, 3)
    assert buf.get(2) is None and int(buf.get(4)[0]) == 4
    assert [f for f, _ in buf.frames_in(0, 4)] == [3, 4]


def test_buffer_with_missing_frames():
    buf = FrameBuffer(5)
    for f in (0, 1, 4, 9):
        buf.push(f, np.zeros(1))
    assert buf.floor == 9  # frames <= 9 - 5 are dropped
    buf.push(10, np.zeros(1))
    assert [f for f, _ in buf.frames_in(0, 100)] == [9, 10]


def test_buffer_rejects_non_increasing_frames_and_empty_floor():
    buf = FrameBuffer(2)
    with pytest.raises(RuntimeError):
        buf.floor
    buf.push(3, np.zeros(1))
    with pytest.raises(ValueError):
        buf.push(3, np.zeros(1))
    with pytest.raises(ValueError):
        FrameBuffer(0)
