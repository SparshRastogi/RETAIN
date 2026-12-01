"""Score prediction files with the official Ego4D VQ2D metrics.

    python scripts/evaluate.py --split val --predictions retain=runs/val/predictions.jsonl.gz [name=file ...]

Every query of the split's universe is scored; a query without an answer counts as an empty track ranked below every
answer. Prints a results table and writes a JSON report next to the first prediction file (or to --report).
"""

from __future__ import annotations

import sys
from pathlib import Path

import _cli
from retain.eval.report import read_predictions, results_table, write_report
from retain.eval.scorer import metrics_dict, pad_predictions, score


def _named(items: list[str]) -> dict[str, Path]:
    out = {}
    for item in items:
        name, sep, path = item.partition("=")
        if not sep:
            name, path = Path(item).name.split(".")[0], item
        if name in out:
            raise SystemExit(f"prediction name {name!r} given twice")
        out[name] = Path(path)
    return out


def main() -> int:
    p = _cli.parser(__doc__.splitlines()[0])
    p.add_argument("--split", choices=_cli.SPLITS, default="val")
    p.add_argument("--predictions", nargs="+", required=True, help="prediction files, optionally as name=file")
    p.add_argument("--report", type=Path, default=None)
    args = p.parse_args()
    cfg, paths = _cli.setup(args)
    _, universe = _cli.queries(paths, args.split)
    files = _named(args.predictions)
    metrics = {}
    for name, path in files.items():
        answers = [r for r in read_predictions(path) if r is not None]
        # answered queries first, then the unanswered ones in universe order
        metrics[name] = score(pad_predictions(answers, universe), universe, cfg.eval)
    print(results_table(metrics), end="")
    report = args.report or next(iter(files.values())).with_name("report.json")
    write_report(report, {name: {"file": str(files[name]), **metrics_dict(m)} for name, m in metrics.items()})
    print(f"report -> {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
