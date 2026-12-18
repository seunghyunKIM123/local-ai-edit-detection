"""Reproduce the local image edit experiments."""
import argparse
from pathlib import Path

from .benchmark import PROTOCOL, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    report = commands.add_parser("report", help="Render the tables and plots from published aggregates.")
    report.add_argument("--out", type=Path, default=Path("outputs/paper"))
    run = commands.add_parser("run", help="Prepare COCO, generate edits and score images.")
    run.add_argument("--coco", type=Path, required=True, help="Contains val2017/ and annotations/.")
    run.add_argument("--out", type=Path, default=Path("runs/full"))
    run.add_argument("--limit", type=int, help="Run only the first N sources for a smoke test.")
    run.add_argument("--stage", choices=["all", "prepare", "generate", "detect"], default="all")
    run.add_argument("--shard", type=int, nargs=2, metavar=("INDEX", "COUNT"), default=(0, 1),
                     help="Run one zero-based source shard. All shards use the same output directory.")
    analyze = commands.add_parser("analyze", help="Analyze a complete run and render its report.")
    analyze.add_argument("--out", type=Path, default=Path("runs/full"), help="Same directory as run.")
    analyze.add_argument("--bootstrap", type=int,
                         default=PROTOCOL["inference_statistics"]["bootstrap_replicates"])
    args = parser.parse_args()
    if args.command == "run":
        from .pipeline import run
        run(args.coco, args.out, args.limit, args.shard, args.stage)
    elif args.command == "analyze":
        from .metrics import analyze
        from .report import render
        analyze(args.out / "scores", args.out / "metrics", args.bootstrap)
        render(args.out / "metrics", args.out / "report")
    else:
        from .report import render
        render(ROOT / "published", args.out)


if __name__ == "__main__":
    main()
