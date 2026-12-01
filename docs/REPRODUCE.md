# Reproducing the results

The data and caches are prepared as described in [DATA.md](DATA.md), and the model locations are set in
`configs/paths.yaml`. Every script takes `--config`, which defaults to `configs/retain_k2048.yaml` (the setting of the
paper's main result), and `--paths`. With `--clips <uid> ...`, a script runs on the given clips only.

## Evaluation on the validation split

The evaluation consists of three steps, the first two of which require a GPU:

```bash
# 1. region tokens and query cues of the validation clips (clips with a complete cache are skipped)
python scripts/extract_regions.py --split val

# 2. writing the memory of each clip and answering its queries (tracking, verification, refinement)
python scripts/answer_queries.py --split val

# 3. official Ego4D VQ2D metrics over the 4,507 queries
python scripts/evaluate.py --split val --predictions retain=<outputs>/val/predictions.jsonl.gz
```

The expected result is a tAP25 of 0.6132, an stAP25 of 0.4409, a success rate of 62.52% and a recovery of 49.79%.

Step 2 writes `<outputs>/val/predictions.jsonl.gz`, which contains the response track and score of every evaluated
query, and `<outputs>/val/answers.jsonl`, which records the re-ranked candidates and the selected candidate of each
query. Each clip is written frame by frame, every query is answered from the memory as it is just before its query
frame, and writing stops after the last query of the clip.

If the tracks and crop features of a previous run are stored (see [DATA.md](DATA.md)), step 2 can be run without
SAM 3 and the crop encoder:

```bash
python scripts/answer_queries.py --split val --tracks stored --crops stored
```

To inspect the memory and the re-ranker, `scripts/build_memory.py --split val` records only the reads of each query
(retrieved candidates, the top M re-ranked candidates and their tracking plans), without tracking.

Whether a token updates a slot depends on comparing a cosine similarity with θ. A similarity that lies within
floating-point rounding of θ may be decided differently on a GPU other than the A100 used in the paper, so that the
results can differ slightly in the last digit.

## Training

The learned components are trained on the training clips and selected on the held-out clips (`data.split`). Each
command writes one model file, which is used by setting the corresponding `weights.*` entry.

```bash
python scripts/train_heads.py split --out <data.split>                       # training and held-out clips

# θ: matches the slot creation rate of REN tokens at 0.6 on 200 training clips (paper: θ = 0.725)
python scripts/train_heads.py calibrate --reference <REN region cache of the training clips> --out theta.json

python scripts/train_heads.py rerank --device cuda --out reranker.pt        # expected-cost objective
python scripts/train_heads.py verifier --set verifier_train.npz --out verifier.joblib
python scripts/train_heads.py chooser --set chooser_train.npz --verifier verifier.joblib --out chooser.joblib
python scripts/train_heads.py refine --set refine_train.npz --holdout refine_holdout.npz --device cuda \
    --out refine_head.pt
python scripts/train_heads.py confidence --set confidence_train.npz --out confidence.joblib
```

The re-ranker is trained on the region tokens and query cues of the training clips (`cache.regions_train`,
`cache.queries_train`). The training sets of the verifier, chooser, refinement head and confidence model are built
from the tracked candidates of the training clips, and their formats are described in `scripts/train_heads.py`. The
training procedures (objectives, number of epochs, seeds and model selection) are implemented in `retain/train/`, and
their settings are given in the `train` section of the configuration.
