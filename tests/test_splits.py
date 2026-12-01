import hashlib
import json
import math

import pytest

from retain.config import SplitConfig
from retain.data.splits import holdout_split, load_split, save_split


def toy_clips(n_videos=40, seed_clips=3):
    """Video i owns 1 + i % seed_clips clips."""
    return {f"c{i:02d}_{k}": f"v{i:02d}" for i in range(n_videos) for k in range(1 + i % seed_clips)}


def expected_holdout(clips, fraction, seed):
    by_video = {}
    for clip, video in clips.items():
        by_video.setdefault(video, []).append(clip)
    order = sorted(by_video, key=lambda v: (hashlib.sha1(f"{seed}:{v}".encode()).hexdigest(), v))
    want, held = math.ceil(fraction * len(clips)), []
    for video in order:
        if sum(len(by_video[v]) for v in held) >= want:
            break
        held.append(video)
    return sorted(held)


@pytest.mark.parametrize("seed", [0, 1])
def test_holdout_takes_whole_videos_in_hash_order(seed):
    clips = toy_clips()
    split = holdout_split(clips, SplitConfig(holdout_fraction=0.2, seed=seed))
    assert list(split.holdout_videos) == expected_holdout(clips, 0.2, seed)
    assert set(split.holdout_clips) == {c for c, v in clips.items() if v in split.holdout_videos}
    assert set(split.train_clips) == set(clips) - set(split.holdout_clips)
    assert not {clips[c] for c in split.train_clips} & set(split.holdout_videos)
    assert list(split.train_clips) == sorted(split.train_clips)
    assert (split.fraction, split.seed) == (0.2, seed)


def test_stop_rule_is_checked_before_each_video():
    # 1 + 3 clips: want = ceil(0.3 * 4) = 2; the first video (1 clip) is short of it, so the second is added whole.
    clips = {"a0": "va", "b0": "vb", "b1": "vb", "b2": "vb"}
    first = min(["va", "vb"], key=lambda v: hashlib.sha1(f"0:{v}".encode()).hexdigest())
    split = holdout_split(clips, SplitConfig(holdout_fraction=0.3, seed=0))
    if first == "va":
        assert split.holdout_videos == ("va", "vb") and split.train_clips == ()
    else:
        assert split.holdout_videos == ("vb",) and len(split.holdout_clips) == 3


def test_result_does_not_depend_on_input_order():
    clips = toy_clips()
    reversed_clips = dict(reversed(list(clips.items())))
    cfg = SplitConfig()
    assert holdout_split(clips, cfg) == holdout_split(reversed_clips, cfg)


def test_save_load_round_trip(tmp_path):
    split = holdout_split(toy_clips(), SplitConfig())
    path = tmp_path / "split.json"
    save_split(split, path)
    assert load_split(path) == split


def test_load_refuses_overlap_and_unknown_files(tmp_path):
    split = holdout_split(toy_clips(), SplitConfig())
    path = tmp_path / "split.json"
    save_split(split, path)
    record = json.loads(path.read_text())
    record["train"]["clips"] = sorted(record["train"]["clips"] + record["holdout"]["clips"][:1])
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="both parts"):
        load_split(path)
    path.write_text(json.dumps({"version": 9}))
    with pytest.raises(ValueError):
        load_split(path)


def test_empty_input_fails():
    with pytest.raises(ValueError):
        holdout_split({}, SplitConfig())
