import importlib
import pkgutil

import numpy as np
import pytest

import retain
from retain.types import ClipRegions, TrackPlan

MODULES = sorted(m.name for m in pkgutil.walk_packages(retain.__path__, "retain."))


def test_package_has_modules():
    assert len(MODULES) >= 30


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    importlib.import_module(name)


def test_clip_regions_frame_rows():
    regions = ClipRegions(
        clip_uid="c", frame_numbers=np.array([0, 2], np.int64), timestamps_sec=np.array([0.0, 0.4], np.float32),
        tokens=np.zeros((5, 4), np.float16), points=np.zeros((5, 2), np.int16), sizes=np.full(5, 2, np.int16),
        offsets=np.array([0, 3, 5], np.int64), labels=np.full((2, 4), -1, np.int16), image_hw=(10, 20))
    assert regions.num_frames == 2
    assert regions.frame_rows(1) == slice(3, 5)


def test_track_plan_key_omits_horizon():
    plan = TrackPlan(qid="q", candidate=0, slot=3, moment=50, closed=True, lo=20, hi=49, buffer_floor=0,
                     horizon=99, start=40, token_row=1234, start_cos=0.9)
    assert plan.key == "L0:50:40:1234"
