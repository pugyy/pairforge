"""Public build and verification API for immutable image-text releases."""

import os
import tempfile
from collections.abc import Callable, Iterable
from importlib.metadata import version
from numbers import Integral
from pathlib import Path
from typing import Any

import pyarrow as pa
from PIL import __version__ as pillow_version

from . import __version__, storage
from .cache import Cache, Row, open_cache, writer_lock
from .common import (
    audit_lines,
    digest,
    digest_file,
    is_digest,
    json_bytes,
    line_digest,
    parse_json,
    read_json,
    sync_directory,
    valid_score,
    write_atomic,
)
from .evaluation import EVALUATION_RULE
from .executors import locally, with_ray
from .images import DEFAULT_MAX_ISOLATION_RATE, SPLIT_RULE, SPLITS, signature
from .ingestion import (
    DEFAULT_MAX_IMAGE_BYTES,
    DEFAULT_MAX_IMAGE_PIXELS,
    MAX_CONFIGURED_IMAGE_BYTES,
    MAX_CONFIGURED_IMAGE_PIXELS,
    checked_payload,
    normalize_image_pixel_limit,
    pair_key,
    positive_limit,
    read_input,
)
from .isolation import (
    FAMILY_RULE,
    STRATEGIES,
    Reference,
    finalize_splits,
    prepare_splits,
    strategy_for,
)
from .models import CLIP_MODEL, CLIP_PROFILE, CLIP_REVISION
from .quality import Gates, isolation_quality, quality_report, rate_option
from .reviews import (
    apply_decisions,
    deduplicate_corrections,
    read_decisions,
    template_lines,
)
from .scoring import Progress, score_candidates
from .storage import (
    DEFAULT_PART_BYTES,
    FORMAT,
    IMAGE_DIMENSION_FIELDS,
    LEGACY_ENGINE_VERSION,
    LEGACY_RELEASE_FILES,
    PARQUET_BATCH_BYTES,
    PARQUET_DIMENSIONS_FORMAT,
    RELEASE_FILES,
    SIDECARS,
    TABLE_SCHEMA,
    iter_split_batches,
    load_reference,
    split_paths,
)
from .verification import read_audit, verify_files

__all__ = [
    "DEFAULT_MAX_IMAGE_BYTES",
    "DEFAULT_MAX_IMAGE_PIXELS",
    "DEFAULT_PART_BYTES",
    "MAX_CONFIGURED_IMAGE_BYTES",
    "MAX_CONFIGURED_IMAGE_PIXELS",
    "TABLE_SCHEMA",
    "IMAGE_DIMENSION_FIELDS",
    "LEGACY_ENGINE_VERSION",
    "LEGACY_RELEASE_FILES",
    "RELEASE_FILES",
    "SPLITS",
    "PublicationImages",
    "build",
    "ingest",
    "verify",
    "verify_with_audit",
    "read_audit",
    "checked_payload",
    "digest",
    "digest_file",
    "isolation_quality",
    "iter_split_batches",
    "json_bytes",
    "pair_key",
    "read_json",
    "split_paths",
    "write_atomic",
    "write_split",
]


def ingest(
    manifest: Path,
    max_isolation_rate: float = DEFAULT_MAX_ISOLATION_RATE,
    *,
    max_image_pixels: int | Integral = DEFAULT_MAX_IMAGE_PIXELS,
    max_image_bytes: int | Integral = DEFAULT_MAX_IMAGE_BYTES,
    split_strategy: str = "auto",
) -> tuple[list[Row], str]:
    """Inspect a manifest without creating a cache or invoking the scorer."""
    pixels = normalize_image_pixel_limit(max_image_pixels)
    byte_limit = positive_limit(max_image_bytes, MAX_CONFIGURED_IMAGE_BYTES, "Maximum image bytes")
    rate = rate_option(max_isolation_rate, "Maximum isolation rate")
    rows, checksum, signatures = read_input(manifest, pixels, byte_limit, compute=signature)
    prepare_splits(rows, signatures, rate, strategy_for(rows, split_strategy))
    return rows, checksum


class PublicationImages(storage.PublicationImages):
    """Public byte-bounded payload cache."""

    def __init__(self, limit: int = PARQUET_BATCH_BYTES):
        super().__init__(limit, reader=checked_payload)


def write_split(path: Path, samples: Iterable[Row], image_cache: PublicationImages) -> None:
    storage.write_rows(path, storage.ordered_samples(samples), image_cache, PARQUET_BATCH_BYTES)


def _reference(
    path: Path,
    pin: str | None,
    splits: tuple[str, ...],
    cache: Cache | None = None,
) -> Reference:
    info, audit = verify_with_audit(path, pin)
    return load_reference(path, info, audit, splits, cache)


def verify(
    release: Path,
    expected_manifest_sha256: str | None = None,
    *,
    deep: bool = False,
    protect: Path | None = None,
) -> Row:
    """Check all delivered files. Deep mode also decodes and reindexes published images."""
    info, _ = verify_with_audit(release, expected_manifest_sha256, deep=deep, protect=protect)
    return info


def verify_with_audit(
    release: Path,
    expected_manifest_sha256: str | None = None,
    *,
    deep: bool = False,
    protect: Path | None = None,
) -> tuple[Row, list[Row]]:
    reference = None
    try:
        if protect is not None:
            config = read_json(release / "manifest.json")["config"]
            protection = config.get("protection")
            if not protection:
                raise ValueError("This release does not declare a protected reference.")
            reference = _reference(protect, protection["manifest_sha256"], tuple(protection["splits"]))
            deep = True
        return verify_files(
            release,
            expected_manifest_sha256,
            read_audit,
            deep=deep,
            reference=reference,
        )
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError(f"Malformed release metadata: {exc}") from exc


def _write_lines(path: Path, lines: Iterable[bytes]) -> None:
    with path.open("wb") as stream:
        stream.writelines(lines)


def publish(output: Path, run_id: str, config: Row, rows: list[Row], quality: Row) -> tuple[Path, Row]:
    """Expose the directory only after a complete staged readback succeeds."""
    from .reporting import html_report

    releases = output / "releases"
    releases.mkdir(exist_ok=True)
    destination = releases / run_id
    if destination.exists():
        info = verify(destination)
        if info["release_id"] != run_id:
            raise ValueError("Existing release directory contains a different dataset.")
        return destination, info

    with tempfile.TemporaryDirectory(dir=output, prefix=".publish-") as temporary:
        staging = Path(temporary) / "release"
        staging.mkdir()
        pending = [row for row in rows if row["status"] == "review"]
        _write_lines(staging / "audit.jsonl", audit_lines(rows))
        _write_lines(staging / "review.jsonl", audit_lines(pending))
        _write_lines(staging / "review-template.csv", template_lines(pending))
        parts = storage.parts_for(rows, config["part_bytes"], staging, PublicationImages())
        (staging / "quality.json").write_bytes(json_bytes(quality))
        (staging / "report.html").write_bytes(html_report(run_id, rows, quality, config))
        names = SIDECARS | {entry["file"] for items in parts.values() for entry in items}
        files = {name: digest_file(staging / name) for name in sorted(names)}
        (staging / "manifest.json").write_bytes(
            json_bytes(
                {
                    "release_id": run_id,
                    "config": config,
                    "sha256": files,
                    "parts": parts,
                }
            )
        )
        for file in staging.iterdir():
            with file.open("r+b") as handle:
                os.fsync(handle.fileno())
        sync_directory(staging)
        info = verify(staging)
        staging.rename(destination)
        sync_directory(releases)
    return destination, info


def _scorer_config(
    mode: str,
    threshold: float | None,
    fixture_path: Path | None,
    executor: str,
    workers: int,
) -> tuple[Row, dict[str, float] | None, str]:
    if executor not in ("local", "ray"):
        raise ValueError(f"Unknown executor: {executor}")
    if type(workers) is not int or not 1 <= workers <= 8 or (executor == "local" and workers != 1):
        raise ValueError("Use one local worker or one to eight Ray workers.")
    if mode not in ("clip", "rules", "fixture"):
        raise ValueError(f"Unknown scorer: {mode}")
    if mode == "rules":
        if threshold is not None:
            raise ValueError("Rules mode does not accept a threshold.")
    elif not valid_score(threshold):
        raise ValueError("Scoring requires an explicit threshold in [-1, 1].")
    if (mode == "fixture") != (fixture_path is not None):
        raise ValueError("Only fixture mode accepts and requires --fixture-scores.")
    profile: Row = {"scorer": mode, "score_format": "pair-score/v2"}
    execution: Row = {"executor": executor, "workers": workers}
    fixtures = None
    if fixture_path is not None:
        payload = fixture_path.read_bytes()
        data = parse_json(payload)
        if not isinstance(data, dict) or not all(valid_score(x) for x in data.values()):
            raise ValueError("Fixture scores must be an object mapping sample IDs to numbers in [-1, 1].")
        fixtures = {key: float(value) for key, value in data.items()}
        execution["fixture_scores_sha256"] = digest(payload)
    if mode == "clip":
        profile.update(
            model=CLIP_MODEL,
            model_revision=CLIP_REVISION,
            preprocessing=CLIP_PROFILE,
            numerical_profile=executor,
        )
        if executor == "local":
            profile["thread_environment"] = {
                key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
            }
        try:
            profile["runtime"] = {
                package: version(package) for package in ("torch", "transformers", "pillow")
            }
        except ImportError as exc:
            raise ValueError("Install model dependencies with uv sync --locked --extra clip.") from exc
    if executor == "ray":
        try:
            execution["ray_version"] = version("ray")
        except ImportError as exc:
            raise ValueError("Install Ray with uv sync --locked --extra ray.") from exc
    return {**profile, **execution}, fixtures, digest(json_bytes(profile))


def build(
    manifest: Path,
    output: Path,
    scorer_mode: str = "rules",
    threshold: float | None = None,
    shard_size: int = 16,
    fixture_path: Path | None = None,
    *,
    reviews_path: Path | list[Path] | None = None,
    executor: str = "local",
    workers: int = 1,
    on_shard_written: Callable[[int], None] | None = None,
    max_isolation_rate: float = DEFAULT_MAX_ISOLATION_RATE,
    max_image_pixels: int | Integral = DEFAULT_MAX_IMAGE_PIXELS,
    max_image_bytes: int | Integral = DEFAULT_MAX_IMAGE_BYTES,
    require_evaluation: bool = False,
    min_eval_rows: int | None = None,
    eval_size_only: bool = False,
    min_accept_rate: float | None = None,
    max_review_rate: float | None = None,
    split_strategy: str = "auto",
    part_bytes: int = DEFAULT_PART_BYTES,
    protect: Path | None = None,
    protect_splits: tuple[str, ...] | None = None,
    protect_manifest_sha256: str | None = None,
    dry_run: bool = False,
    progress: Progress | None = None,
    review_previews: int = 0,
) -> dict[str, Any]:
    """Build a release or preview its exact filtering outcome with dry_run.

    Quality gates decide whether publication is allowed. They never change a
    release's contents or invalidate any model decisions.
    """
    pixels = normalize_image_pixel_limit(max_image_pixels)
    byte_limit = positive_limit(max_image_bytes, MAX_CONFIGURED_IMAGE_BYTES, "Maximum image bytes")
    part_bytes = positive_limit(part_bytes, 1 << 50, "Parquet part size")
    shard_size = positive_limit(shard_size, 1_000_000, "Shard size")
    rate = rate_option(max_isolation_rate, "Maximum isolation rate")
    gates = Gates(require_evaluation, min_eval_rows, eval_size_only, min_accept_rate, max_review_rate)
    gates.validate()
    if split_strategy not in STRATEGIES:
        raise ValueError(f"Unknown split strategy: {split_strategy}")
    if type(dry_run) is not bool:
        raise ValueError("dry_run must be boolean.")
    if protect is None and (protect_splits is not None or protect_manifest_sha256 is not None):
        raise ValueError("Protection options require --protect.")
    if protect_manifest_sha256 is not None and not is_digest(protect_manifest_sha256.lower()):
        raise ValueError("Expected a protected manifest SHA-256 digest.")
    if protect_splits is None:
        protect_splits = ("validation", "test")
    if not protect_splits or any(split not in SPLITS for split in protect_splits):
        raise ValueError("Select at least one valid protected split.")
    protected = tuple(name for name in SPLITS if name in protect_splits)
    settings, fixtures, profile = _scorer_config(scorer_mode, threshold, fixture_path, executor, workers)
    if type(review_previews) is not int or not 0 <= review_previews <= 200:
        raise ValueError("Review previews must be an integer in [0, 200].")
    reviews: dict[str, tuple[str, str, str, str]] = {}
    for review_path in reviews_path if isinstance(reviews_path, list) else [reviews_path]:
        if review_path is None:
            continue
        batch = read_decisions(review_path.read_bytes())
        overlap = reviews.keys() & batch.keys()
        if overlap:
            raise ValueError(f"Duplicate decisions across review files: {sorted(overlap)[:5]}")
        reviews.update(batch)
    if not manifest.is_file():
        raise ValueError(f"Input manifest is not a regular file: {manifest}")
    if any(
        (output / name).is_symlink()
        for name in ("state", "releases", ".writer.sqlite3", "state/cache-v2.sqlite3")
    ):
        raise ValueError("Output state and release paths must not be symbolic links.")

    def emit(stage: str, **stats: Any) -> None:
        if progress:
            progress({"stage": stage, **stats})

    with writer_lock(output), open_cache(output) as cache:
        reference = None
        if protect:
            emit("protect", splits=protected)
            reference = _reference(protect, protect_manifest_sha256, protected, cache)
        emit("ingest")
        rows, manifest_hash, signatures = read_input(
            manifest,
            pixels,
            byte_limit,
            cache=cache,
            compute=signature,
            progress=progress,
        )
        strategy = strategy_for(rows, split_strategy)
        emit("group", unique_images=len(signatures), rows=len(rows), strategy=strategy)
        prepare_splits(rows, signatures, rate, strategy, reference)
        protection = reference.config if reference else None
        del signatures, reference
        snapshot = line_digest(
            {"image": row["image_sha256"], "reason": row["reason"], "pixel": row["pixel_sha256"]}
            for row in rows
        )
        score_id = digest(
            json_bytes(
                [
                    profile,
                    manifest_hash,
                    snapshot,
                    settings.get("fixture_scores_sha256"),
                ]
            )
        )
        config: Row = {
            "engine_version": __version__,
            "format": FORMAT,
            "input_manifest_sha256": manifest_hash,
            "image_snapshot_sha256": snapshot,
            "pillow_version": pillow_version,
            "pyarrow_version": pa.__version__,
            **settings,
            "shard_size": shard_size,
            "threshold": None if threshold is None else float(threshold),
            "score_cache_id": score_id,
            "split_rule": SPLIT_RULE,
            "split_strategy": strategy,
            "max_isolation_rate": rate,
            "max_image_pixels": pixels,
            "max_image_bytes": byte_limit,
            "part_bytes": part_bytes,
            "parquet_dimensions": PARQUET_DIMENSIONS_FORMAT,
            "evaluation_rule": EVALUATION_RULE,
            "review_previews": review_previews,
        }
        if strategy == "family":
            config["family_rule"] = FAMILY_RULE
        if protection:
            config["protection"] = protection
        if reviews:
            config["reviews_sha256"] = digest(json_bytes(reviews))

        def execute(work, mode, scores):
            if executor == "ray":
                return with_ray(work, mode, scores, workers)
            return locally(work, mode, scores)

        stats = score_candidates(
            rows,
            cache,
            profile,
            scorer_mode,
            threshold,
            shard_size,
            fixtures,
            execute,
            on_shard_written,
            progress,
        )
        apply_decisions(rows, reviews)
        deduplicate_corrections(rows)
        finalize_splits(rows, strategy)
        quality = quality_report(rows, config)
        gate = gates.check(quality)
        emit("quality", statuses=quality["statuses"], passed=gate["passed"])
        config["audit_sha256"] = line_digest(rows)
        run_id = digest(json_bytes(config))
        result = {
            "release_id": run_id,
            "score_cache_id": score_id,
            **stats,
            "reviews_applied": len(reviews),
            "evaluation_status": quality["evaluation_readiness"]["status"],
            "statuses": quality["statuses"],
            "splits": quality["splits"],
            "protected_rows": quality["protection"]["blocked_rows"],
            "gates": gate,
        }
        if dry_run:
            return {**result, "dry_run": True, "release": None, "quality": quality}
        if not gate["passed"]:
            raise ValueError(" ".join(gate["violations"]))
        emit("publish", release_id=run_id)
        dest, info = publish(output, run_id, config, rows, quality)
        return {
            **result,
            "release": str(dest),
            "manifest_sha256": info["manifest_sha256"],
            "parquet_files": info["parquet_files"],
            "report": str(dest / "report.html"),
        }
