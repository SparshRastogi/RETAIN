from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from retain.config import FramesConfig
from retain.data.frames import frame_path, list_frames, native_index, read_frame, read_frames_gpu, timestamps
from retain.data.frames import frame_batch, write_frames


def test_frame_path():
    assert frame_path("root", "c1", 42) == Path("root/c1/frame_0000042.jpg")


def test_list_frames_sorted_and_ignores_other_files(tmp_path):
    clip = tmp_path / "c1"
    clip.mkdir()
    for name in ("frame_0000010.jpg", "frame_0000002.jpg", "frame_12.jpg", "notes.txt", "frame_0000003.png"):
        (clip / name).write_bytes(b"")
    assert list_frames(tmp_path, "c1") == [2, 10]
    (tmp_path / "c2").mkdir()
    with pytest.raises(ValueError):
        list_frames(tmp_path, "c2")


def test_write_rule_is_two_phases_of_five_not_a_stride():
    cfg = FramesConfig()
    assert write_frames(range(16), cfg) == [0, 2, 5, 7, 10, 12, 15]
    assert cfg.write_fps == 2.0


def test_write_rule_skips_missing_frames_and_sorts():
    assert write_frames([12, 7, 0, 3, 10], FramesConfig()) == [0, 7, 10, 12]


def test_one_fps_rule():
    assert write_frames(range(16), FramesConfig(write_phases=(0,))) == [0, 5, 10, 15]


def test_timestamps_are_float32_of_the_float64_quotient():
    frames = [0, 2, 7, 2397]
    got = timestamps(frames, FramesConfig())
    assert got.dtype == np.float32
    assert got.tolist() == [float(np.float32(f / 5.0)) for f in frames]


def test_native_index_stride_and_end_clamp():
    assert native_index(3, 30.0, 5.0, 100) == 18
    assert native_index(3, 29.97, 5.0, 100) == 18
    assert native_index(16, 30.0, 5.0, 100) == 96
    assert native_index(17, 30.0, 5.0, 100) == 99  # 102 is within one stride past the end
    assert native_index(18, 30.0, 5.0, 100) is None
    assert native_index(40, 30.0, 5.0, 0) == 240  # unknown length: unchecked


def test_native_index_needs_a_multiple_fps():
    with pytest.raises(ValueError):
        native_index(1, 24.0, 5.0, 100)
    with pytest.raises(ValueError):
        native_index(1, 30.0, 0.0, 100)


def test_read_frame_rgb_uint8(tmp_path):
    pixels = np.zeros((8, 12, 3), np.uint8)
    pixels[..., 0] = 200
    Image.fromarray(pixels).save(tmp_path / "rgb.jpg", quality=95)
    Image.fromarray(pixels[..., 0]).save(tmp_path / "gray.jpg", quality=95)
    rgb = read_frame(tmp_path / "rgb.jpg")
    assert rgb.shape == (8, 12, 3) and rgb.dtype == np.uint8
    assert abs(int(rgb[..., 0].mean()) - 200) <= 2 and int(rgb[..., 2].max()) <= 3
    assert read_frame(tmp_path / "gray.jpg").shape == (8, 12, 3)


def test_read_frames_gpu_refuses_without_cuda(tmp_path):
    Image.fromarray(np.zeros((8, 12, 3), np.uint8)).save(tmp_path / "a.jpg")
    with pytest.raises(RuntimeError):
        read_frames_gpu([tmp_path / "a.jpg"], device="cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_read_frames_gpu_matches_cpu_decode_closely(tmp_path):
    y, x = np.mgrid[0:16, 0:24]
    for i in range(2):  # smooth images: on noise the decoders' chroma upsampling differs far more
        smooth = np.stack([x * 10 + i, y * 15, (x + y) * 6], axis=-1).astype(np.uint8)
        Image.fromarray(smooth).save(tmp_path / f"{i}.jpg", quality=95)
    paths = [tmp_path / "0.jpg", tmp_path / "1.jpg"]
    gpu = read_frames_gpu(paths).cpu().numpy()
    cpu = np.stack([read_frame(p) for p in paths])
    assert gpu.shape == cpu.shape == (2, 16, 24, 3) and gpu.dtype == np.uint8
    assert np.abs(gpu.astype(int) - cpu.astype(int)).mean() < 3
    Image.fromarray(np.full((16, 24), 128, np.uint8)).save(tmp_path / "gray.jpg")
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(tmp_path / "small.jpg")
    assert read_frames_gpu([tmp_path / "gray.jpg"]).shape == (1, 16, 24, 3)
    with pytest.raises(ValueError):
        read_frames_gpu([tmp_path / "0.jpg", tmp_path / "small.jpg"])


def test_frame_batch_adds_a_batch_axis_without_copying():
    image = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
    batch = frame_batch(image)
    assert batch.shape == (1, 2, 4, 3) and batch.dtype == torch.uint8
    assert np.array_equal(batch[0].numpy(), image)
    tensor = torch.from_numpy(image)
    assert frame_batch(tensor).data_ptr() == tensor.data_ptr()


def test_frame_batch_needs_one_hwc_frame():
    with pytest.raises(ValueError, match="one \\[H, W, 3\\] frame"):
        frame_batch(np.zeros((1, 2, 4, 3), np.uint8))
