"""Frame trees and frame sampling (spec data_eval 2c, regions 2.1).

A frame tree holds `<root>/<clip_uid>/frame_%07d.jpg`, where the number is the annotation frame index of the clip
(5 fps), not the index of the native video. Memory writes use the frames with `f % 5 in {0, 2}` (exactly 2 per
second, gaps of 0.4 s and 0.6 s); tracking reads every frame.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from retain.config import FramesConfig

FRAME_DIGITS = 7
_FRAME_NAME = re.compile(r"^frame_(\d{%d})\.jpg$" % FRAME_DIGITS)


def frame_path(root: str | Path, clip_uid: str, frame_number: int) -> Path:
    """`<root>/<clip_uid>/frame_%07d.jpg`."""
    return Path(root) / clip_uid / f"frame_{int(frame_number):0{FRAME_DIGITS}d}.jpg"


def list_frames(root: str | Path, clip_uid: str) -> list[int]:
    """Sorted frame numbers present on disk for a clip."""
    clip_dir = Path(root) / clip_uid
    frames = sorted(int(m.group(1)) for p in clip_dir.iterdir() if (m := _FRAME_NAME.match(p.name)))
    if not frames:
        raise ValueError(f"no frame_%07d.jpg files in {clip_dir}")
    return frames


def write_frames(frame_numbers: Iterable[int], cfg: FramesConfig) -> list[int]:
    """Frames that are written to memory: `f % write_period in write_phases`, sorted.

    Missing frames are skipped, never replaced.
    """
    phases = set(cfg.write_phases)
    return sorted(int(f) for f in frame_numbers if int(f) % cfg.write_period in phases)


def timestamps(frame_numbers: Iterable[int], cfg: FramesConfig) -> np.ndarray:
    """float32 [T] times in seconds, frame / source_fps."""
    frames = np.asarray(list(frame_numbers), dtype=np.int64)
    # Divided in float64 and then rounded to float32, as the region cache stores `frame / 5` written from Python.
    return (frames / float(cfg.source_fps)).astype(np.float32)


def _stride(video_fps: float, clip_fps: float) -> int:
    native, clip = int(round(float(video_fps))), int(round(float(clip_fps)))
    if native <= 0 or clip <= 0:
        raise ValueError(f"non-positive fps (video {video_fps}, clip {clip_fps})")
    if native % clip:
        raise ValueError(f"video fps {native} is not a multiple of the clip fps {clip}")
    return native // clip


def native_index(frame_number: int, video_fps: float, clip_fps: float, num_video_frames: int) -> Optional[int]:
    """Video frame index of an annotation frame (stride = round(video_fps) // round(clip_fps)).

    An index within one stride past the end clamps to the last frame; further out returns None. A video of
    unknown length (`num_video_frames <= 0`) is not checked.
    """
    stride = _stride(video_fps, clip_fps)
    native = int(frame_number) * stride
    if num_video_frames <= 0 or native < num_video_frames:
        return native
    if native < num_video_frames + stride:
        return num_video_frames - 1
    return None


def read_frame(path: str | Path) -> np.ndarray:
    """Decode a JPEG to uint8 RGB [H, W, 3] with libjpeg on the CPU (the decoder of the REN regions)."""
    from torchvision.io import ImageReadMode, decode_jpeg, read_file

    image = decode_jpeg(read_file(str(path)), mode=ImageReadMode.RGB)
    return image.permute(1, 2, 0).contiguous().numpy()


def frame_batch(image: "np.ndarray | torch.Tensor") -> "torch.Tensor":
    """A batch of one uint8 [H, W, 3] frame, given as an array or a tensor (kept on its device, not copied)."""
    import torch

    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"expected one [H, W, 3] frame, got shape {tuple(image.shape)}")
    frame = image if isinstance(image, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(image))
    return frame[None]


def read_frames_gpu(paths: Iterable[str | Path], device: str = "cuda") -> "torch.Tensor":
    """Decode JPEGs with nvJPEG to a uint8 RGB [B, H, W, 3] tensor on `device` (the decoder of the DINOv3 tokens).

    The paper's region tokens and query cues were computed from GPU-decoded frames. nvJPEG and libjpeg give pixel
    values that differ by a few levels, which changes the tokens slightly, so the cache is matched closely only with
    this decoder. The device is synchronised around the decode.
    """
    import torch
    from torchvision.io import ImageReadMode, decode_jpeg, read_file

    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("read_frames_gpu needs a CUDA device")
    datas = [read_file(str(p)) for p in paths]
    if not datas:
        raise ValueError("no frames to decode")
    torch.cuda.synchronize(device)
    images = decode_jpeg(datas, mode=ImageReadMode.RGB, device=device)
    torch.cuda.synchronize(device)
    sizes = {tuple(image.shape[1:]) for image in images}
    if len(sizes) > 1:
        raise ValueError(f"frames of one batch differ in size: {sorted(sizes)}")
    return torch.stack([image.permute(1, 2, 0) for image in images]).contiguous()
