"""CLI with JSON results on stdout and diagnostics on stderr."""

import argparse
import json
import sqlite3
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from . import __version__
from .benchmark import evaluate, fetch_benchmark
from .demo import make_demo
from .images import DEFAULT_MAX_ISOLATION_RATE, SPLITS
from .isolation import STRATEGIES
from .pipeline import (
    DEFAULT_MAX_IMAGE_BYTES,
    DEFAULT_MAX_IMAGE_PIXELS,
    DEFAULT_PART_BYTES,
    MAX_CONFIGURED_IMAGE_PIXELS,
    build,
    verify,
    write_atomic,
)
from .reporting import diff_releases, export_review_release


def _build_options(builder: argparse.ArgumentParser) -> None:
    builder.add_argument("manifest", type=Path, help="UTF-8 JSONL with relative image paths.")
    builder.add_argument("--output", type=Path, required=True, help="Local cache and release root.")
    builder.add_argument("--dry-run", action="store_true", help="Score and preview gates without publishing.")
    builder.add_argument("--progress", action="store_true", help="Emit JSON progress events on stderr.")
    builder.add_argument(
        "--reviews", type=Path, action="append", help="Review CSV. Repeat to combine disjoint decisions."
    )
    builder.add_argument(
        "--review-previews",
        type=int,
        default=0,
        metavar="N",
        help="Embed up to N pending thumbnails in the offline report (0 to 200, default 0).",
    )
    limits = builder.add_argument_group("ingestion and output size")
    limits.add_argument(
        "--max-image-pixels",
        type=int,
        default=DEFAULT_MAX_IMAGE_PIXELS,
        help=f"Pixel cap in [1, {MAX_CONFIGURED_IMAGE_PIXELS}], default {DEFAULT_MAX_IMAGE_PIXELS}.",
    )
    limits.add_argument(
        "--max-image-bytes",
        type=int,
        default=DEFAULT_MAX_IMAGE_BYTES,
        help="Compressed image byte limit before decoding, default 64 MiB.",
    )
    limits.add_argument(
        "--part-size-mib",
        type=int,
        default=DEFAULT_PART_BYTES >> 20,
        help="Target image payload per Parquet file, default 512 MiB.",
    )
    scoring = builder.add_argument_group("scoring")
    scoring.add_argument("--scorer", choices=("rules", "fixture", "clip"), default="rules")
    scoring.add_argument("--fixture-scores", type=Path, help="JSON file for deterministic fixture mode.")
    scoring.add_argument("--threshold", type=float, help="Required for CLIP and fixture scoring.")
    scoring.add_argument("--shard-size", type=int, default=16, help="Records per scoring transaction.")
    scoring.add_argument("--executor", choices=("local", "ray"), default="local")
    scoring.add_argument("--workers", type=int, default=1, help="Ray actor count (1 to 8).")

    grouping = builder.add_argument_group("split integrity")
    grouping.add_argument(
        "--split-strategy",
        choices=STRATEGIES,
        default="auto",
        help="Auto selects family for declared group_id values, adaptive otherwise.",
    )
    grouping.add_argument(
        "--max-isolation-rate",
        type=float,
        default=DEFAULT_MAX_ISOLATION_RATE,
        help="Maximum adaptive visual isolation fraction, default 0.10.",
    )
    grouping.add_argument(
        "--protect",
        type=Path,
        metavar="RELEASE",
        help="Exclude relatives of a verified reference before scoring.",
    )
    grouping.add_argument(
        "--protect-split",
        action="append",
        choices=SPLITS,
        help="Repeat for each reference split. Defaults to validation and test.",
    )
    grouping.add_argument("--protect-manifest-sha256", help="Expected reference manifest digest.")

    gates = builder.add_argument_group("post-review publication gates")
    evaluation = gates.add_mutually_exclusive_group()
    evaluation.add_argument(
        "--require-evaluation", action="store_true", help="Require three populated, family-disjoint splits."
    )
    evaluation.add_argument(
        "--eval-size-only",
        action="store_true",
        help="With --min-eval-rows, check counts without enforcing independence.",
    )
    gates.add_argument(
        "--min-eval-rows",
        type=int,
        metavar="N",
        help="Minimum accepted rows per holdout. Also requires independent splits by default.",
    )
    gates.add_argument(
        "--min-accept-rate",
        type=float,
        metavar="FRACTION",
        help="Minimum accepted fraction of all input lines.",
    )
    gates.add_argument(
        "--max-review-rate",
        type=float,
        metavar="FRACTION",
        help="Maximum pending fraction of all input lines.",
    )


def parser_for_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build auditable image-text dataset releases.")
    parser.add_argument("--version", action="version", version=__version__)
    actions = parser.add_subparsers(dest="action", required=True)
    _build_options(actions.add_parser("build", help="Create, preview or resume a dataset release."))

    verifier = actions.add_parser("verify", help="Check files, audit decisions and publication membership.")
    verifier.add_argument("release", type=Path)
    verifier.add_argument("--manifest-sha256", help="Expected manifest digest from a trusted source.")
    verifier.add_argument("--deep", action="store_true", help="Decode and reindex all published images.")
    verifier.add_argument(
        "--protect",
        type=Path,
        metavar="RELEASE",
        help="Recheck published images against the pinned reference. Implies --deep.",
    )

    review = actions.add_parser("review-export", help="Export accepted or pending samples for review.")
    review.add_argument("release", type=Path)
    review.add_argument("--sample-id", action="append", default=[])
    review.add_argument("--out", type=Path, required=True)

    differ = actions.add_parser("diff", help="Compare two verified dataset versions.")
    differ.add_argument("before", type=Path)
    differ.add_argument("after", type=Path)
    differ.add_argument("--out", type=Path)

    demo = actions.add_parser("demo", help="Generate a synthetic offline example.")
    demo.add_argument("directory", type=Path)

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
    return parser


def _progress(event: dict[str, Any]) -> None:
    print(json.dumps(event, allow_nan=False), file=sys.stderr, flush=True)


def _run_build(opt: argparse.Namespace) -> dict[str, Any]:
    return build(
        opt.manifest,
        opt.output,
        opt.scorer,
        opt.threshold,
        opt.shard_size,
        opt.fixture_scores,
        reviews_path=opt.reviews,
        review_previews=opt.review_previews,
        executor=opt.executor,
        workers=opt.workers,
        max_isolation_rate=opt.max_isolation_rate,
        max_image_pixels=opt.max_image_pixels,
        max_image_bytes=opt.max_image_bytes,
        part_bytes=opt.part_size_mib << 20,
        split_strategy=opt.split_strategy,
        protect=opt.protect,
        protect_splits=tuple(opt.protect_split) if opt.protect_split else None,
        protect_manifest_sha256=opt.protect_manifest_sha256,
        require_evaluation=opt.require_evaluation,
        min_eval_rows=opt.min_eval_rows,
        eval_size_only=opt.eval_size_only,
        min_accept_rate=opt.min_accept_rate,
        max_review_rate=opt.max_review_rate,
        dry_run=opt.dry_run,
        progress=_progress if opt.progress else None,
    )


def main() -> int:
    parser = parser_for_cli()
    options = parser.parse_args()
    if options.action == "fetch-benchmark" and not 4 <= options.pairs <= 500:
        parser.error("download between 4 and 500 distinct image pairs per run")
    gate_failed = False
    result: Mapping[str, Any]
    try:
        if getattr(options, "out", None):
            for attr in ("release", "before", "after"):
                path = getattr(options, attr, None)
                if path and options.out.resolve().is_relative_to(path.resolve()):
                    raise ValueError("Write exports outside the immutable release directory.")
        if options.action == "demo":
            result = {"manifest": str(make_demo(options.directory))}
        elif options.action == "verify":
            result = verify(
                options.release, options.manifest_sha256, deep=options.deep, protect=options.protect
            )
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
            built = _run_build(options)
            gate_failed = options.dry_run and not built["gates"]["passed"]
            result = built
        indent = 2 if options.action in ("evaluate", "diff") else None
        serialized = json.dumps(result, ensure_ascii=True, indent=indent, allow_nan=False)
        if getattr(options, "out", None):
            write_atomic(options.out, (serialized + "\n").encode("utf-8"))
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        print(f"PairForge: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("PairForge: interrupted. Committed scores can be reused.", file=sys.stderr)
        return 130
    print(serialized)
    if gate_failed:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
