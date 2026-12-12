import argparse
import os
from pathlib import Path

from . import Config, repair


def main():
    parser = argparse.ArgumentParser(description="Optimize existing any4hdmi G1 trajectories")
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("repair", help=repair.__doc__)
    sub.add_argument("source", type=Path, help="Dataset, motion subdirectory or motion in an any4hdmi dataset")
    sub.add_argument("output", type=Path, help="New dataset directory")
    sub.add_argument("--config", type=Path, help="Motion check settings file")
    sub.add_argument("--workers", type=int, default=min(8, (getattr(os, "process_cpu_count", os.cpu_count)() or 1)),
                     help="Parallel clip workers (use 1 for per-window progress)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be a positive integer")
    try:
        config = Config.load(args.config) if args.config else Config()
    except (TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    result = repair(args.source, args.output, config, workers=args.workers)
    print(result)


if __name__ == "__main__":
    main()
