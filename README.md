<h1 align="center">RETAIN</h1>

<h3 align="center">Online Visual Query Localisation with Bounded Object-Level Memory</h3>

<p align="center">
  Sparsh&nbsp;Rastogi<sup>1</sup>&emsp;&emsp;Toan&nbsp;Nguyen<sup>1</sup>&emsp;&emsp;Chinmaya&nbsp;Panigrahy<sup>2</sup>&emsp;&emsp;Jatin&nbsp;Bedi<sup>2</sup>&emsp;&emsp;Flora&nbsp;D.&nbsp;Salim<sup>1</sup>
</p>

<p align="center">
  <sup>1</sup>University&nbsp;of&nbsp;New&nbsp;South&nbsp;Wales&emsp;&emsp;<sup>2</sup>Thapar&nbsp;Institute&nbsp;of&nbsp;Engineering&nbsp;and&nbsp;Technology
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.00920"><img src="https://img.shields.io/badge/arXiv-2612.00920-b31b1b.svg" alt="arXiv"></a>
  <a href="https://sparshrastogi.github.io/RETAIN/"><img src="https://img.shields.io/badge/Project-Page-c4510a.svg" alt="Project page"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT licence"></a>
</p>

<p align="center">
  <img src="docs/method_overview.png" alt="Overview of RETAIN" width="100%">
</p>

This repository contains the code of RETAIN. Given an image crop of an object, RETAIN localises the most recent
occurrence of the object in an egocentric video observed so far. It processes the video as it streams and keeps a
memory of a fixed number of object slots: each object either updates its slot or occupies a new one, and the least
recently updated slot is evicted when the memory is full. Queries are answered from the memory alone, without
storing or revisiting the video. With 2,048 slots the memory takes 0.37 GB for a video of any length, and on the
[Ego4D](https://ego4d-data.org/) VQ2D validation split RETAIN improves temporal AP25 by 30% (relative) over the strongest offline method, with
a median query time of 0.19 s.

## Abstract

With the growing adoption of smart glasses, wearable cameras and autonomous robots, an increasing amount of egocentric video is becoming available, powering applications such as lost-object retrieval, personalised assistance and robot navigation. Many of these applications rely on visual query localisation (VQL), which involves localising the most recent occurrence of a given object in previously observed video. However, existing VQL methods mostly operate offline, storing the entire recording and searching it for every query, which causes storage and latency to grow with the video length and makes their deployment on edge devices impractical.

To address this, we propose RETAIN, an online, memory-based VQL framework that condenses the stream into a bounded memory containing a fixed number of object slots. As the video streams, each object either updates its existing slot or occupies a new one, thereby maintaining the track of its latest occurrence. At inference time, queries are answered solely from these slots using lightweight learned components, without revisiting the video. On the Ego4D VQ2D benchmark, RETAIN achieves relative gains of 30% in temporal AP<sub>25</sub> and 5% in spatio-temporal AP<sub>25</sub> over the best offline method, while keeping its storage fixed regardless of video length and answering queries 10–44× faster on average.

## Code structure

The package follows the two stages of the paper.

The write stage encodes each written frame into region tokens (`retain.regions`): REN groups a grid of point
prompts into regions, and each token is the average of the DINOv3 features within its region. The memory
(`retain.memory`) matches each token to its most similar slot, updates the slot if their similarity is at least θ
and otherwise adds a new slot, evicting the least recently updated slot when all K slots are in use. A rolling buffer
keeps the frames of the last B = 20 s, over which SAM 3 tracks each observation once it has ended (`retain.track`).

The read stage (`retain.read`) retrieves the N = 10 slots most similar to the query, re-ranks them with a small MLP,
verifies the top M = 3 against their stored crops, selects one, refines its boxes and assigns a confidence score.
`retain.online.RetainStream` combines both stages, `retain.eval` contains the official VQ2D metrics, and
`retain.train` the training code of the learned components. All settings of the paper's main result are in
[`configs/retain_k2048.yaml`](configs/retain_k2048.yaml).

A video is processed frame by frame and queried at any time:

```python
from retain.config import load_config
from retain.online import RetainStream
from retain.paths import load_paths

stream = RetainStream(load_config("configs/retain_k2048.yaml"), load_paths("configs/paths.yaml"), "cuda")
for frame_number, image in frames:          # frames at 5 fps, uint8 [H, W, 3]
    if frame_number >= query.query_frame:
        break
    stream.step(frame_number, image)        # writes the memory on the 2 fps write frames
response = stream.answer(query)             # response track and confidence score
```

Here `query` is a `retain.types.Query`, which holds the visual crop (a box on one frame) and the frame at which the
query is issued.

## Installation

The code requires Python 3.10 or newer and a CUDA GPU; the results of the paper were obtained on an A100.

```bash
git clone --single-branch --branch main https://github.com/SparshRastogi/RETAIN.git
cd RETAIN
pip install -e ".[track]"                          # [train] for training, [dev] for the tests
cp configs/paths.example.yaml configs/paths.yaml   # then set the data and model locations
```

The locations of the models are set in `configs/paths.yaml`. The trained components of RETAIN (re-ranker, verifier
and chooser, refinement head, confidence model) will be released on the Hugging Face Hub together with the paper.
The pretrained models are obtained from their official sources and keep their own licences: the REN region encoder
([savya08/REN](https://github.com/savya08/REN)), DINOv2 ViT-L/14 (torch hub `facebookresearch/dinov2`), DINOv3
ViT-L/16 (`facebook/dinov3-vitl16-pretrain-lvd1689m` on the Hugging Face Hub, access on request) and SAM 3
([facebookresearch/sam3](https://github.com/facebookresearch/sam3), access on request). DINOv2 and DINOv3 are
downloaded automatically when their entries are left empty.

## Running on a video

```bash
ffmpeg -i video.mp4 -vf fps=5 -q:v 2 -start_number 0 frames/frame_%07d.jpg
python scripts/demo_video.py --frames frames --crop-frame 120 --crop-box 410 220 80 60
```

The visual query is the box (x, y, width, height in pixels) on frame 120, and it is issued after the last frame.
The response track and its confidence are written to `demo_answer.json`.

## Reproducing the results

On the 4,507 valid queries of the [Ego4D VQ2D](https://ego4d-data.org/docs/benchmarks/episodic-memory/) validation split, scored with the official evaluation code, RETAIN with
K = 2048 slots obtains a tAP25 of 0.6132, an stAP25 of 0.4409, a success rate of 62.52% and a recovery of 49.79%.
[docs/DATA.md](docs/DATA.md) describes how to prepare the data and [docs/REPRODUCE.md](docs/REPRODUCE.md) gives the
commands for evaluation and training. The unit tests run on the CPU in under a minute (`pip install -e ".[dev]"`,
then `pytest -q`).

## Citation

```bibtex
@misc{rastogi2026retain,
  title         = {{RETAIN}: Online Visual Query Localisation with Bounded Object-Level Memory},
  author        = {Rastogi, Sparsh and Nguyen, Toan and Panigrahy, Chinmaya and Bedi, Jatin and Salim, Flora D.},
  year          = {2026},
  eprint        = {2612.00920},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.00920}
}
```

## Contact

For questions, open an issue or email Sparsh Rastogi at `sparshrastogi03@gmail.com`.

## Licence

The code is released under the MIT licence (see [LICENSE](LICENSE)). The Ego4D VQ2D metric code included in
`retain/eval/vq2d_metrics.py` keeps its original MIT licence header. The project page is on the
[`gh-pages`](../../tree/gh-pages) branch.
