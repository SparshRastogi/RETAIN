import random

import numpy as np
import pytest

from train_fixtures import make_clip
from retain.config import CalibrateConfig, MemoryConfig
from retain.regions.cache import write_clip_regions
from retain.train import calibrate
from retain.train.calibrate import add_rate, calibrate_theta, calibration_clips

FRAMES = [0, 2, 5, 7, 10]
OBJECTS = [[0, 1], [0, 1, 2], [2], [0, 3], [1, 3]]


def _clips(tmp_path):
    dirs = []
    for i, uid in enumerate(("c1", "c2")):
        write_clip_regions(tmp_path / uid, make_clip(uid, OBJECTS, FRAMES, seed=i))
        dirs.append(tmp_path / uid)
    return dirs


def test_add_rate_counts_adds_over_written_tokens(tmp_path):
    dirs = _clips(tmp_path)
    tokens_per_clip = sum(len(o) for o in OBJECTS)
    # theta 1.0: noisy repeats never reach it, so every token adds a slot
    assert add_rate(dirs, 1.0, 64) == 1.0
    # a low theta: only the first token of the first frame adds (others update it or a slot of their frame)
    low = add_rate(dirs, 0.05, 64, memory=MemoryConfig(store_dtype="float32"))
    assert 0 < low < 1
    # objects are distinct: at a mid theta each object adds once per clip
    assert add_rate(dirs, 0.9, 64) == pytest.approx(8 / (2 * tokens_per_clip))


def test_add_rate_stops_at_the_last_query_frame(tmp_path):
    dirs = _clips(tmp_path)
    # writes before frame 5 only: frames 0 and 2 (objects 0, 1, 2 -> 3 adds over 5 tokens per clip)
    assert add_rate(dirs, 0.9, 64, last_query_frames={"c1": 5, "c2": 5}) == pytest.approx(3 / 5)
    with pytest.raises(KeyError):
        add_rate(dirs, 0.9, 64, last_query_frames={"c1": 5})


def _monotone(monkeypatch, curve):
    calls = []

    def fake(clip_dirs, theta, num_slots, **_):
        calls.append(theta)
        return curve(theta)

    monkeypatch.setattr(calibrate, "add_rate", fake)
    return calls


def test_calibrate_theta_bisects_to_the_closest_rate(monkeypatch):
    calls = _monotone(monkeypatch, lambda t: t ** 2)
    cfg = CalibrateConfig()
    theta, rates = calibrate_theta([], 0.5, cfg)
    grid = np.arange(cfg.grid + 1) / cfg.grid
    assert theta == grid[np.argmin(np.abs(grid ** 2 - 0.5))]  # 283 / 400
    assert rates.shape == (cfg.grid + 1,) and np.isfinite(rates).sum() == len(set(calls)) < 15
    assert calls[0] == cfg.reference_theta


def test_calibrate_theta_exact_reference_and_lower_bracket(monkeypatch):
    _monotone(monkeypatch, lambda t: t)
    cfg = CalibrateConfig()
    assert calibrate_theta([], 0.6, cfg)[0] == 0.6
    theta, _ = calibrate_theta([], 0.30125, cfg)
    assert theta in (0.3, 0.3025)  # equal distance: the one closer to the reference
    assert theta == 0.3025


def test_calibrate_theta_fails_without_a_match(monkeypatch):
    _monotone(monkeypatch, lambda t: 0.1 * t)
    with pytest.raises(ValueError, match="no theta"):
        calibrate_theta([], 0.5, CalibrateConfig())
    with pytest.raises(ValueError):
        calibrate_theta([], 1.5, CalibrateConfig())


def test_calibration_clips_shuffle_the_full_pool_then_filter():
    candidates = [f"u{i:02d}" for i in range(20)]
    cfg = CalibrateConfig(num_clips=4, seed=3)
    complete = lambda u: int(u[1:]) % 2 == 0  # noqa: E731
    got = calibration_clips(candidates, ["u00", "u02"], complete, cfg)
    pool = sorted(u for u in candidates if u not in ("u00", "u02"))
    random.Random(3).shuffle(pool)
    assert got == sorted([u for u in pool if complete(u)][:4])
    with pytest.raises(ValueError, match="complete"):
        calibration_clips(candidates, [], lambda u: False, cfg)
