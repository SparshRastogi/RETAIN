# Data preparation

The locations of all data, caches and models are set in `configs/paths.yaml`, which is created by copying
`configs/paths.example.yaml`. Relative entries are resolved against the directory of this file. Every script reads it
through `--paths`; without this argument, the file given by `$RETAIN_PATHS` is used, and otherwise
`configs/paths.yaml`.

## Ego4D VQ2D

The videos and annotations are obtained from Ego4D after accepting its licence at
[ego4d-data.org](https://ego4d-data.org/). With the Ego4D command-line tool (`pip install ego4d`), the clips and
annotations of the episodic memory benchmark are downloaded with

```bash
ego4d --output_directory <ego4d> --datasets clips annotations --benchmarks EM
```

and `data.annotations` is set to the directory containing `vq_train.json` and `vq_val.json` (Ego4D v2 annotations).

A query is evaluated if its annotation has `is_valid` set to true, which gives 4,507 queries on the validation split.
Three of these queries belong to annotations without a clip; they are scored as empty responses, ranked below all
other responses.

## Frames

RETAIN operates on frames sampled at 5 fps. Annotation frame `f` of a clip corresponds to frame `f * stride` of the
clip video, where `stride = round(video_fps) // round(clip_fps)` (see `retain.data.frames.native_index`). The frames
are stored as JPEG files at the native resolution, named by their annotation frame number starting from 0:

```
<data.frames_<split>>/<clip_uid>/frame_%07d.jpg
```

The frames used in the paper were written with OpenCV at JPEG quality 95. For a clip recorded at 30 fps, for example,
they can be extracted with

```bash
ffmpeg -i <clip_uid>.mp4 -vf "select=not(mod(n\,6))" -vsync vfr -q:v 2 -start_number 0 <clip_uid>/frame_%07d.jpg
```

Frames encoded in a different way may differ slightly from those of the paper due to JPEG rounding. As for the
paper's cache, `scripts/extract_regions.py` decodes the frames with libjpeg on the CPU for the region proposals and with
nvJPEG on the GPU for the region tokens and the query cues. The two decoders differ by a few intensity levels, so
the cached tokens are reproduced only with the same decoder. On the validation
split, only the frames that a query can use are needed, namely frames 0 to the query frame and the frame of the visual
crop of each query.

The memory is written on the frames with `f % 5` equal to 0 or 2, which gives two writes per second, while tracking
and the stored crops use every frame at 5 fps.

## Caches

`scripts/extract_regions.py` computes the region tokens and the query cues from the frames and stores them as
follows.

| Location | Contents |
|---|---|
| `cache.regions_<split>/<clip_uid>/` | `tokens.npy` (float16 [T, 1024], region tokens of the written frames), `points.npy` (int16 [T, 2], point (y, x) of each region in the 518 px input), `sizes.npy` (int16 [T]), `offsets.npy` (int64 [frames + 1]; the tokens of written frame t are rows `offsets[t]` to `offsets[t + 1]`), `labels.npy` (int16 [frames, 2304], region of each prompt point), `meta.json` (frame numbers, timestamps, image size) and `_COMPLETE.json` |
| `cache.queries_<split>/` | `cues.npz` (query ids and float32 [Q, 1024] unit-norm query cues) and `index.json` (clip, query frame and visual crop of each query) |

To score responses again without running SAM 3 and the crop encoder (`scripts/answer_queries.py --tracks stored
--crops stored`), the tracks and crop features of a previous run can be stored in addition.

| Location | Contents |
|---|---|
| `cache.tracks_<split>/track/` | tracks of a previous run: `clips/<clip_uid>_plans.jsonl`, `clips/<clip_uid>_jobs.jsonl` and `results/<clip_uid>.json` |
| `cache.crops_<split>/clips/<clip_uid>.npz` | encoded crops of the tracked candidates (indexed by query id, track and frame) and of the visual crops |

## Training split

The learned components are trained on the training clips that contain at least one query. For model selection, 5% of
the clips are held out, grouped by video so that no video appears in both parts (seed 0):

```bash
python scripts/train_heads.py split --out <data.split>
```

This gives 3,356 training clips and 177 held-out clips from 68 videos.
