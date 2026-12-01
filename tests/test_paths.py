from pathlib import Path

import pytest

from retain.paths import PATHS_ENV, Paths, PathsError, find_paths_file, load_paths, paths_from_dict

EXAMPLE = Path(__file__).resolve().parents[1] / "configs" / "paths.example.yaml"


def test_example_file_loads_and_resolves_relative_to_its_directory():
    paths = load_paths(EXAMPLE)
    repo = EXAMPLE.parent.parent
    assert paths.data.frames_val == repo / "data" / "vq2d_frames" / "val"
    assert paths.weights.tracker == repo / "weights" / "sam3.pt"
    assert paths.weights.feature_encoder is None
    assert paths.outputs == repo / "runs"


def test_absolute_and_home_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    paths = paths_from_dict({"data": {"annotations": "/abs/ann", "frames_val": "~/frames"}}, Path("/base"))
    assert paths.data.annotations == Path("/abs/ann")
    assert paths.data.frames_val == tmp_path / "frames"


def test_missing_sections_are_unset():
    paths = paths_from_dict(None, Path("/base"))
    assert paths == Paths()


def test_require_returns_set_path_and_raises_otherwise():
    paths = paths_from_dict({"weights": {"reranker": "w/reranker.pt"}}, Path("/base"))
    assert paths.require("weights.reranker") == Path("/base/w/reranker.pt")
    with pytest.raises(PathsError, match="not set"):
        paths.require("weights.tracker")
    with pytest.raises(PathsError, match="unknown path entry"):
        paths.require("weights.nothing")
    with pytest.raises(PathsError, match="is a section"):
        paths.require("weights")


@pytest.mark.parametrize("data, match", [
    ({"weight": {}}, r"paths: unknown keys \['weight'\]"),
    ({"data": {"frames": "x"}}, r"data: unknown keys \['frames'\]"),
    ({"data": {"frames_val": 3}}, r"data\.frames_val: expected a non-empty string"),
    ({"data": {"frames_val": ""}}, r"expected a non-empty string"),
    ({"cache": ["x"]}, r"cache: expected a mapping"),
])
def test_invalid_entries_raise(data, match):
    with pytest.raises(PathsError, match=match):
        paths_from_dict(data, Path("/base"))


def test_find_uses_environment_variable(tmp_path, monkeypatch):
    file = tmp_path / "paths.yaml"
    file.write_text("outputs: out\n")
    monkeypatch.setenv(PATHS_ENV, str(file))
    assert find_paths_file() == file
    assert load_paths().outputs == tmp_path / "out"


def test_missing_file_raises(tmp_path, monkeypatch):
    monkeypatch.delenv(PATHS_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(PathsError, match="not found"):
        find_paths_file()


def test_invalid_yaml_raises(tmp_path):
    file = tmp_path / "paths.yaml"
    file.write_text("data: [\n")
    with pytest.raises(PathsError, match="invalid YAML"):
        load_paths(file)
