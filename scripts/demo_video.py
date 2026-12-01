"""Run RETAIN on a video and one visual query (GPU): stream the frames into the memory, then answer the query.

    ffmpeg -i video.mp4 -vf fps=5 -q:v 2 -start_number 0 frames/frame_%07d.jpg
    python scripts/demo_video.py --frames frames --crop-frame 120 --crop-box 410 220 80 60 [--query-frame 600]

The frames are a directory of `frame_%07d.jpg` files sampled at 5 fps (frame numbers count from 0). The visual query
is a box (x, y, width, height, in pixels of the frames) on frame `--crop-frame`; it is asked at `--query-frame`
(default: after the last frame). Every frame before the query frame is streamed through `RetainStream`: write frames
update the memory, and the last B seconds are kept in the frame buffer. The answer (the object's most recent track
and its confidence) is printed and written as JSON to `--out`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

import _cli
from retain.data.frames import frame_path, list_frames, read_frame, read_frames_gpu
from retain.online import FrameStore, RetainStream, load_components
from retain.types import NO_BOX, Query, Response, VisualCrop

DEMO_CLIP = "demo"


def demo_query(crop_frame: int, box: tuple[float, float, float, float], query_frame: int,
               image_hw: tuple[int, int]) -> Query:
    """A query whose annotation pixels are the pixels of the frames."""
    h, w = image_hw
    crop = VisualCrop(int(crop_frame), *(float(v) for v in box), original_width=w, original_height=h)
    return Query(qid=f"{DEMO_CLIP}:0:1", clip_uid=DEMO_CLIP, video_uid=DEMO_CLIP, annotation_index=0,
                 query_set_key="1", query_frame=int(query_frame), visual_crop=crop, image_wh=(w, h))


def response_dict(response: Response | None) -> dict:
    if response is None:
        return {"answered": False}
    track = [{"frame": f, "box": None if (x0, y0, x1, y1) == NO_BOX else [x0, y0, x1, y1]}
             for f, x0, y0, x1, y1 in response.track]
    window = [track[0]["frame"], track[-1]["frame"]] if track else []
    return {"answered": True, "score": response.score, "window": window, "track": track}


def main() -> int:
    p = _cli.parser(__doc__.splitlines()[0])
    p.add_argument("--frames", type=Path, required=True, help="directory of frame_%%07d.jpg files at 5 fps")
    p.add_argument("--crop-frame", type=int, required=True, help="frame holding the visual query")
    p.add_argument("--crop-box", type=float, nargs=4, required=True, metavar=("X", "Y", "W", "H"),
                   help="visual query box in frame pixels")
    p.add_argument("--query-frame", type=int, default=None, help="frame at which the query is asked")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, default=Path("demo_answer.json"))
    args = p.parse_args()
    cfg, paths = _cli.setup(args)
    root = args.frames.resolve()
    frames = list_frames(root.parent, root.name)
    query_frame = frames[-1] + 1 if args.query_frame is None else args.query_frame
    if args.crop_frame not in set(frames):
        p.error(f"--crop-frame {args.crop_frame} is not a frame in {root}")

    def read(frame: int) -> np.ndarray:
        return read_frame(frame_path(root.parent, root.name, frame))

    def read_features(frame: int) -> torch.Tensor | None:
        """The frame for the region tokens and the query cue: decoded on the GPU as in the paper, when on CUDA."""
        if not args.device.startswith("cuda"):
            return None
        return read_frames_gpu([frame_path(root.parent, root.name, frame)], args.device)[0]

    crop_image = read(args.crop_frame)
    query = demo_query(args.crop_frame, tuple(args.crop_box), query_frame, crop_image.shape[:2])
    stream = RetainStream(cfg, paths, args.device, components=load_components(cfg, paths, args.device),
                          frames=FrameStore(cfg.buffer_frames, past=read))
    for f in frames:
        if f >= query_frame:
            break
        stream.step(f, read(f), features_image=read_features(f) if stream.is_write_frame(f) else None)
    crop_features = read_features(args.crop_frame)
    cue = stream.query_cue(query, crop_image if crop_features is None else crop_features)
    result = response_dict(stream.answer(query, crop_frame=crop_image, cue=cue))
    args.out.write_text(json.dumps(result, indent=1))
    if not result["answered"]:
        summary = "no answer (the memory is empty)"
    else:
        boxed = sum(t["box"] is not None for t in result["track"])
        summary = f"score {result['score']:.3f}, frames {result['window']}, {boxed} boxes"
    print(f"{summary} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
