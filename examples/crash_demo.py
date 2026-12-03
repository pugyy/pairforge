"""Fixture-only subprocess used to exercise a crash between disk writes."""
import argparse
import os
from pathlib import Path

from pairforge.pipeline import build


def stop_before_commit(index: int) -> None:
    if index == 1:
        print(f"Stopped after writing shard {index}, before committing it.", flush=True)
        os._exit(75)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("fixture_scores", type=Path)
    args = parser.parse_args()
    build(args.manifest, args.output, "fixture", 0.20, 3, args.fixture_scores,
          on_shard_written=stop_before_commit)


if __name__ == "__main__":
    main()
