import dataclasses
import math
from pathlib import Path

import pytest
import yaml

from retain.config import (
    ConfigError,
    RetainConfig,
    config_from_dict,
    config_to_dict,
    dump_config,
    load_config,
)

HEADLINE = Path(__file__).resolve().parents[1] / "configs" / "retain_k2048.yaml"


def test_headline_yaml_equals_dataclass_defaults():
    assert load_config(HEADLINE) == RetainConfig()


def test_headline_yaml_lists_every_field():
    def keys(data, prefix=""):
        out = set()
        for key, value in data.items():
            name = f"{prefix}{key}"
            out |= keys(value, name + ".") if isinstance(value, dict) else {name}
        return out

    written = keys(yaml.safe_load(HEADLINE.read_text()))
    assert written == keys(config_to_dict(RetainConfig()))


def test_headline_values():
    cfg = RetainConfig()
    assert cfg.memory.num_slots == 2048
    assert cfg.memory.theta == 0.725
    assert cfg.memory.merge_rate == 0.5
    assert cfg.memory.observation_gap_sec == 1.0
    assert cfg.memory.buffer_sec == 20.0
    assert cfg.read.num_candidates == 10
    assert cfg.read.nms_sec == 2.0
    assert cfg.read.end_pad_frames == 4
    assert cfg.read.num_choices == 3
    assert cfg.select.crop_cap == 8
    assert (cfg.track.lost_limit_forward, cfg.track.lost_limit_backward) == (8, 2)
    assert cfg.regions.grid_prompts == 48 and cfg.regions.min_group == 2


def test_derived_values():
    cfg = RetainConfig()
    assert cfg.frames.write_fps == 2.0
    assert cfg.gap_frames == 5
    assert cfg.buffer_frames == 100
    assert cfg.regions.patch_grid == 37
    assert cfg.refine.max_log_size == pytest.approx(math.log(1000 / 16), abs=0)
    assert cfg.read.end_pad_frames / cfg.frames.source_fps == pytest.approx(0.8)


def test_round_trip_through_yaml(tmp_path):
    cfg = config_from_dict({"memory": {"num_slots": 1024, "theta": 0.7}, "read": {"num_choices": 2}})
    path = tmp_path / "cfg.yaml"
    dump_config(cfg, path)
    assert load_config(path) == cfg


def test_to_dict_is_plain_and_lists_tuples():
    data = config_to_dict(RetainConfig())
    assert data["frames"]["write_phases"] == [0, 2]
    assert isinstance(data["train"]["rerank"], dict)
    assert config_from_dict(data) == RetainConfig()


def test_partial_override_keeps_defaults():
    cfg = config_from_dict({"memory": {"theta": 0.8}})
    assert cfg.memory.theta == 0.8
    assert cfg.memory.num_slots == 2048
    assert cfg.read == RetainConfig().read


def test_int_is_accepted_for_float_and_converted():
    cfg = config_from_dict({"memory": {"buffer_sec": 10}})
    assert cfg.memory.buffer_sec == 10.0 and isinstance(cfg.memory.buffer_sec, float)


@pytest.mark.parametrize("data", [None, {}])
def test_empty_gives_defaults(data):
    assert config_from_dict(data) == RetainConfig()


def test_empty_yaml_file_gives_defaults(tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text("")
    assert load_config(path) == RetainConfig()


def test_config_is_frozen():
    cfg = RetainConfig()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.memory.theta = 0.5


@pytest.mark.parametrize("data, match", [
    ({"memry": {}}, r"unknown keys \['memry'\]"),
    ({"memory": {"tehta": 0.7}}, r"config\.memory: unknown keys \['tehta'\]"),
    ({"train": {"rerank": {"epoch": 3}}}, r"config\.train\.rerank: unknown keys"),
])
def test_unknown_keys_raise(data, match):
    with pytest.raises(ConfigError, match=match):
        config_from_dict(data)


@pytest.mark.parametrize("data, match", [
    ({"memory": {"theta": "high"}}, r"config\.memory\.theta: expected a number"),
    ({"memory": {"num_slots": 2.5}}, r"config\.memory\.num_slots: expected an integer"),
    ({"memory": {"num_slots": True}}, r"expected an integer"),
    ({"memory": {"theta": True}}, r"expected a number"),
    ({"memory": {"theta": float("nan")}}, r"expected a finite number"),
    ({"eval": {"zero_union_guard": 1}}, r"expected a boolean"),
    ({"frames": {"write_phases": 0}}, r"config\.frames\.write_phases: expected a list"),
    ({"frames": {"write_phases": [0, "2"]}}, r"config\.frames\.write_phases\[1\]: expected an integer"),
    ({"regions": {"feature_model": 3}}, r"expected a string"),
    ({"memory": 0.7}, r"config\.memory: expected a mapping"),
    ([1, 2], r"config: expected a mapping"),
])
def test_wrong_types_raise(data, match):
    with pytest.raises(ConfigError, match=match):
        config_from_dict(data)


@pytest.mark.parametrize("data, match", [
    ({"memory": {"theta": 1.5}}, r"memory\.theta must be in \(0, 1\]"),
    ({"memory": {"merge_rate": 1.0}}, r"memory\.merge_rate"),
    ({"memory": {"num_slots": 0}}, r"memory\.num_slots"),
    ({"memory": {"store_dtype": "int8"}}, r"memory\.store_dtype"),
    ({"read": {"num_choices": 11}}, r"read\.num_choices"),
    ({"frames": {"write_phases": [0, 5]}}, r"frames\.write_phases must lie"),
    ({"frames": {"write_phases": [2, 2]}}, r"frames\.write_phases must be distinct"),
    ({"regions": {"feature_input": 640}}, r"same side"),
    ({"refine": {"delta_std": [0.1, 0.1]}}, r"refine\.delta_std"),
    ({"confidence": {"members": ["gbt", "svm"]}}, r"confidence\.members"),
    ({"split": {"holdout_fraction": 0.0}}, r"split\.holdout_fraction"),
    ({"train": {"calibrate": {"reference_index": 400}}}, r"reference_index"),
])
def test_invalid_values_raise(data, match):
    with pytest.raises(ConfigError, match=match):
        config_from_dict(data)


def test_invalid_yaml_raises(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("memory: [unclosed\n")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(path)
