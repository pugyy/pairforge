"""PairForge command-line interface."""
import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from . import __version__
from .benchmark import evaluate, fetch_benchmark
from .demo import make_demo
from .images import DEFAULT_MAX_ISOLATION_RATE
from .pipeline import (
    DEFAULT_MAX_IMAGE_PIXELS,
    MAX_CONFIGURED_IMAGE_PIXELS,
    build,
    verify,
    write_atomic,
)
from .reporting import diff_releases, export_review_release


def main() -> int:
    parser = argparse.ArgumentParser(description="Build auditable image-text dataset releases.")
    parser.add_argument("--version", action="version", version=__version__)
    actions = parser.add_subparsers(dest="action", required=True)

    demo = actions.add_parser("demo", help="Generate a synthetic offline example.")
    demo.add_argument("directory", type=Path)

    builder = actions.add_parser("build", help="Create or resume a dataset release.")
    builder.add_argument("manifest", type=Path)
    builder.add_argument("--output", type=Path, required=True)
    builder.add_argument("--scorer", choices=("rules", "fixture", "clip"), default="rules")
    builder.add_argument("--fixture-scores", type=Path)
    builder.add_argument("--threshold", type=float, help="Required for CLIP and fixture scoring.")
    builder.add_argument("--shard-size", type=int, default=16)
    builder.add_argument("--reviews", type=Path, help="Completed review-template.csv.")
    builder.add_argument("--executor", choices=("local", "ray"), default="local")
    builder.add_argument("--workers", type=int, default=1, help="Ray actor count.")
    builder.add_argument("--max-isolation-rate", type=float, default=DEFAULT_MAX_ISOLATION_RATE,
                         help="Maximum visual isolation fraction (default 0.10).")
    builder.add_argument("--max-image-pixels", type=int, default=DEFAULT_MAX_IMAGE_PIXELS,
                         help=f"Image width times height limit: 1–{MAX_CONFIGURED_IMAGE_PIXELS} (default {DEFAULT_MAX_IMAGE_PIXELS}).")

    eval_policy = builder.add_mutually_exclusive_group()
    eval_policy.add_argument("--require-evaluation", action="store_true",
                             help="Refuse to publish without three visual-family-disjoint splits.")
    eval_policy.add_argument("--eval-size-only", action="store_true",
                             help="With --min-eval-rows, enforce only the row count. "
                                  "Visual family overlap is still reported.")
    builder.add_argument("--min-eval-rows", type=int, metavar="N",
                         help="Require at least N accepted rows in each of validation and test. "
                              "Also requires independent splits unless --eval-size-only is set.")

    verifier = actions.add_parser("verify", help="Verify checksums and sample membership.")
    verifier.add_argument("release", type=Path)
    verifier.add_argument("--manifest-sha256", help="Expected manifest hash from a trusted source.")

    review_export = actions.add_parser("review-export", help="Export accepted or pending samples for review.")
    review_export.add_argument("release", type=Path)
    review_export.add_argument("--sample-id", action="append", default=[])
    review_export.add_argument("--out", type=Path, required=True)

    differ = actions.add_parser("diff", help="Compare two verified dataset versions.")
    differ.add_argument("before", type=Path)
    differ.add_argument("after", type=Path)
    differ.add_argument("--out", type=Path)

    fetch = actions.add_parser("fetch-benchmark", help="Fetch a pinned SugarCrepe/COCO slice.")
    fetch.add_argument("directory", type=Path)
    fetch.add_argument("--pairs", type=int, default=64)
    fetch.add_argument("--seed", type=int, default=42)

    evaluator = actions.add_parser("evaluate", help="Measure model screening on the benchmark.")
    evaluator.add_argument("release", type=Path)
    evaluator.add_argument("labels", type=Path)
    evaluator.add_argument("--budget", type=int, default=20)
    evaluator.add_argument("--seed", type=int, default=2026)
    evaluator.add_argument("--out", type=Path)

    options = parser.parse_args()
    if options.action == "build":
        if not 0 <= options.max_isolation_rate <= 1:
            parser.error("--max-isolation-rate must be in [0, 1]")
        if options.scorer == "rules" and options.threshold is not None:
            parser.error("--threshold is only used for CLIP and fixture scoring")
        if options.scorer != "rules" and (options.threshold is None or not -1 <= options.threshold <= 1):
            parser.error("CLIP and fixture scoring require an explicit --threshold in [-1, 1]")
        if options.shard_size < 1:
            parser.error("shard size must be positive")
        if (options.scorer == "fixture") != (options.fixture_scores is not None):
            parser.error("fixture scoring requires --fixture-scores; other scorers do not use it")
        if not 1 <= options.workers <= 8 or (options.executor == "local" and options.workers != 1):
            parser.error("use one local worker or one to eight Ray workers")
    if options.action == "fetch-benchmark" and not 4 <= options.pairs <= 500:
        parser.error("download between 4 and 500 distinct image pairs per run")
    result: Mapping[str, Any]
    try:
        if options.action == "demo":
            result = {"manifest": str(make_demo(options.directory))}
        elif options.action == "verify":
            result = verify(options.release, options.manifest_sha256)
        elif options.action == "review-export":
            write_atomic(options.out, export_review_release(options.release, options.sample_id))
            print(json.dumps({"reviews": str(options.out)}))
            return 0
        elif options.action == "diff":
            result = diff_releases(options.before, options.after)
        elif options.action == "fetch-benchmark":
            result = fetch_benchmark(options.directory, options.pairs, options.seed)
        elif options.action == "evaluate":
            result = evaluate(options.release, options.labels, options.budget, options.seed)
        else:
            result = build(
                options.manifest, options.output, options.scorer, options.threshold,
                options.shard_size, options.fixture_scores, reviews_path=options.reviews,
                executor=options.executor, workers=options.workers,
                max_isolation_rate=options.max_isolation_rate, max_image_pixels=options.max_image_pixels,
                require_evaluation=options.require_evaluation, min_eval_rows=options.min_eval_rows,
                eval_size_only=options.eval_size_only,
            )
        serialized = json.dumps(result, ensure_ascii=True, indent=2) if options.action in (
            "evaluate", "diff") else json.dumps(result, ensure_ascii=True)
        if getattr(options, "out", None):
            write_atomic(options.out, (serialized + "\n").encode("utf-8"))
    except (OSError, ValueError) as exc:
        print(f"PairForge: {exc}", file=sys.stderr)
        return 1
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
