"""Generate and score multimodal search trajectories."""

import argparse
import fcntl
import json
import re
from pathlib import Path

from config import load_config
from runner import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="CSV, JSON array, or JSONL file")
    parser.add_argument("key", nargs="?", default="questions", help="Output filename prefix")
    parser.add_argument("--num-examples", type=int, default=None)
    parser.add_argument("--resume-latest-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--scoring-jobs", type=int, default=16)
    parser.add_argument("--log-dir", required=True, help="Trajectory and checkpoint directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--score-only", action="store_true")
    mode.add_argument("--generate-only", action="store_true")
    args = parser.parse_args()
    if min(args.jobs, args.scoring_jobs) < 1 or (args.num_examples is not None and args.num_examples < 1):
        parser.error("Job counts and --num-examples must be positive")
    if not re.fullmatch(r"[\w-]+(?:\.[\w-]+)*", args.key):
        parser.error("key must contain only letters, numbers, underscores, dashes, or internal dots")
    cfg = load_config()
    directory = Path(args.log_dir)
    directory.mkdir(exist_ok=True, parents=True)
    exit_code = 0
    with (directory / ("." + args.key + ".lock")).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("This dataset key is already running in the output directory")
        if not args.score_only:
            buckets = run(args.dataset, args.key, cfg, num_examples=args.num_examples,
                          jobs=args.jobs, log_dir=args.log_dir, resume_latest_cache=args.resume_latest_cache,
                          lock_fd=lock.fileno())
            print(json.dumps({status: len(items) for status, items in buckets.items()}, indent=2))
            exit_code = int(any(status != "ok" and items for status, items in buckets.items()))
        if not args.generate_only:
            from scoring import score
            report = score(args.dataset, args.key, cfg, log_dir=args.log_dir,
                           num_examples=args.num_examples, jobs=args.scoring_jobs)
            print(json.dumps({k: v for k, v in report.items() if k != "items"}, indent=2))
            if report["graded"] != report["eligible"] or report["eligible"] == 0:
                exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
