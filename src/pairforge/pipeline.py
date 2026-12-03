"""Local ingestion, idempotent scoring shards, and immutable dataset releases."""
import hashlib
import json
import math
import os
import re
import sqlite3
import tempfile
from collections import Counter, OrderedDict
from collections.abc import Callable
from contextlib import closing
from importlib.metadata import version
from io import BytesIO
from numbers import Integral
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from . import __version__
from .evaluation import EVALUATION_RULE, FAMILY_DISJOINT, evaluation_readiness
from .executors import locally, with_ray
from .images import (
    DEFAULT_MAX_ISOLATION_RATE,
    LEGACY_VISUAL_SPLIT_RULE,
    PIXEL_GUARD_SPLIT_RULE,
    SPLIT_RULE,
    SPLITS,
    ImageSignature,
    group_signatures,
    select_split,
    signature,
)
from .models import CLIP_MODEL, CLIP_REVISION
from .reviews import apply_decisions, read_decisions, template

DEFAULT_MAX_IMAGE_PIXELS = 25_000_000
MAX_CONFIGURED_IMAGE_PIXELS = 50_000_000
IMAGE_DIMENSION_FIELDS = ("image_width", "image_height")
PARQUET_DIMENSIONS_FORMAT = "width-height/v1"
SHA256_HEX = re.compile(r"[0-9a-f]{64}")
PARQUET_BATCH_BYTES = 32 * 1024 * 1024
LEGACY_ENGINE_VERSION = "0.1.0"
LEGACY_RELEASE_FILES = {"audit.jsonl", "review.jsonl", "quality.json",
                 *(f"{split}.parquet" for split in SPLITS)}
RELEASE_FILES = LEGACY_RELEASE_FILES | {"report.html", "review-template.csv"}
TABLE_SCHEMA = pa.schema([
    ("sample_id", pa.string()), ("source", pa.string()), ("source_image_id", pa.string()),
    ("image_sha256", pa.string()), ("pixel_sha256", pa.string()),
    ("image_group_id", pa.string()), ("caption", pa.string()), ("image", pa.binary()),
    *((field, pa.int64()) for field in IMAGE_DIMENSION_FIELDS),
    ("score", pa.float64()),
])


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_atomic(path: Path, data: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def reject(row, reason):
    row.update(status="rejected", reason=reason)
    return row


def normalize_image_pixel_limit(limit: int | Integral) -> int:
    error = f"Maximum image pixels must be an integer in [1, {MAX_CONFIGURED_IMAGE_PIXELS}]."
    if isinstance(limit, bool) or not isinstance(limit, (int, Integral)):
        raise ValueError(error)
    normalized = int(limit)
    if not 1 <= normalized <= MAX_CONFIGURED_IMAGE_PIXELS:
        raise ValueError(error)
    return normalized


def ingest(
    manifest: Path, max_isolation_rate: float = DEFAULT_MAX_ISOLATION_RATE, *,
    max_image_pixels: int | Integral = DEFAULT_MAX_IMAGE_PIXELS,
) -> tuple[list[dict[str, Any]], str]:
    """Keep one auditable row per line and one valid row per sample ID."""
    max_image_pixels = normalize_image_pixel_limit(max_image_pixels)
    raw = manifest.read_bytes()
    base = manifest.parent.resolve()
    ids = set()
    payload_by_path: dict[Path, tuple[str | None, str | None, tuple[int, int] | None, str | None]] = {}
    signatures: dict[str, ImageSignature] = {}
    seen_pairs: dict[tuple[str, str], str] = {}
    rows = []
    keys = ("sample_id", "source", "source_image_id", "image_path", "caption")
    for line_number, line in enumerate(raw.decode("utf-8-sig").splitlines(), start=1):
        row: dict[str, Any] = dict.fromkeys(keys)
        row.update(line=line_number, image_sha256=None, pixel_sha256=None,
                   image_width=None, image_height=None, image_group_id=None, split=None, score=None,
                   status="candidate", reason=None, duplicate_of=None)
        rows.append(row)
        try:
            entry = json.loads(line)
        except ValueError:
            reject(row, "invalid_json")
            continue
        if not isinstance(entry, dict):
            reject(row, "invalid_record")
            continue
        row.update({key: entry[key].strip() for key in keys if isinstance(entry.get(key), str)})
        if any(not row[key] for key in keys[:-1]):
            reject(row, "missing_required_field")
            continue
        sample_id = row["sample_id"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,159}", sample_id):
            reject(row, "invalid_sample_id")
            continue
        if sample_id in ids:
            reject(row, "duplicate_sample_id")
            continue
        if not row["caption"]:
            reject(row, "empty_caption")
            continue
        path = (base / row["image_path"]).resolve()
        if Path(row["image_path"]).is_absolute() or not path.is_relative_to(base):
            reject(row, "path_outside_input_directory")
            continue
        row["_path"] = str(path)

        if path not in payload_by_path:
            try:
                content = path.read_bytes()
            except OSError:
                payload_by_path[path] = (None, None, None, "image_unreadable")
            else:
                pixels = None
                size = None
                try:
                    with Image.open(BytesIO(content)) as image:
                        size = image.size
                        if image.width * image.height > max_image_pixels:
                            reason = "image_too_large"
                        else:
                            feature = signature(image)
                            signatures.setdefault(feature.pixels, feature)
                            pixels, reason = feature.pixels, None
                # Pillow warnings can be exceptions when the caller enables warnings-as-errors.
                except (Image.DecompressionBombError, Image.DecompressionBombWarning):
                    reason = "image_too_large"
                except (OSError, ValueError):
                    reason = "image_decode_failed"
                payload_by_path[path] = (digest(content), pixels, size, reason)
        row["image_sha256"], row["pixel_sha256"], size, error = payload_by_path[path]
        if size is not None:
            row["image_width"], row["image_height"] = size
        if error:
            reject(row, error)
            continue

        ids.add(sample_id)
        row['sample_fingerprint'] = digest(json_bytes([
            row['sample_id'], row['source'], row['source_image_id'], row['image_sha256'], row['caption'],
        ]))
        pair = pair_key(row)
        if pair in seen_pairs:
            row["duplicate_of"] = seen_pairs[pair]
            reject(row, "duplicate_image_caption")
            continue
        seen_pairs[pair] = sample_id
    weights = Counter(row["pixel_sha256"] for row in rows if row["status"] == "candidate")
    visual = group_signatures(signatures, dict(weights), max_isolation_rate)
    for row in rows:
        if row["pixel_sha256"] is not None:
            group = visual.groups[row["pixel_sha256"]]
            row.update(
                image_group_id=group, split=visual.splits[group], proposed_split=select_split(group),
                isolation_eligible=row["status"] == "candidate",
                initially_blocked=row["pixel_sha256"] in visual.initially_blocked,
                related_image_group_ids=sorted(visual.neighbors[group]),
                related_pixel_sha256=sorted(visual.direct_neighbors[row["pixel_sha256"]]),
                cross_split_blocked_by=visual.blocked_by.get(row["pixel_sha256"]),
            )
    if not rows:
        raise ValueError("The input manifest contains no rows.")
    return rows, digest(raw)



def pair_key(row):
    return row["pixel_sha256"], " ".join(row["caption"].casefold().split())


def deduplicate_corrections(rows):
    originals = {pair_key(row): row["sample_id"] for row in rows
                 if row["status"] == "accepted" and row.get("review_action") != "correct"}
    for row in rows:
        if row["status"] != "accepted" or row.get("review_action") != "correct":
            continue
        existing = originals.setdefault(pair_key(row), row["sample_id"])
        if existing != row["sample_id"]:
            row.update(status="rejected", reason="duplicate_after_review", duplicate_of=existing)

def checked_payload(row):
    content = Path(row["_path"]).read_bytes()
    if digest(content) != row["image_sha256"]:
        raise ValueError(f"Image changed during the run: {row['sample_id']}")
    return content


class PublicationImages:
    """Reuse verified images, retaining at most one oversized image for adjacent rows."""

    def __init__(self, limit: int = PARQUET_BATCH_BYTES):
        self.limit = limit
        self.size = 0
        self.items: OrderedDict[tuple[str, str], bytes] = OrderedDict()
        self.oversized: tuple[tuple[str, str], bytes] | None = None

    def get(self, row):
        key = (row["_path"], row["image_sha256"])
        if self.oversized is not None and self.oversized[0] == key:
            return self.oversized[1]
        self.oversized = None
        if key in self.items:
            self.items.move_to_end(key)
            return self.items[key]
        data = checked_payload(row)
        if len(data) <= self.limit:
            while self.size + len(data) > self.limit:
                _, removed = self.items.popitem(last=False)
                self.size -= len(removed)
            self.items[key] = data
            self.size += len(data)
        else:
            self.oversized = key, data
        return data


def release_row(row, image_cache):
    return {
        "sample_id": row["sample_id"],
        "source": row["source"],
        "source_image_id": row["source_image_id"],
        "image_sha256": row["image_sha256"],
        "pixel_sha256": row["pixel_sha256"],
        "image_group_id": row["image_group_id"],
        **{field: row[field] for field in IMAGE_DIMENSION_FIELDS},
        "caption": row["caption"],
        "score": row["score"],
        "image": image_cache.get(row),
    }



def write_split(path, samples, image_cache):
    # Relative path is a stable tie-breaker across different checkout locations.
    ordered = sorted(samples, key=lambda row: (row["image_sha256"], row["image_path"], row["line"]))
    batch: list[dict[str, Any]] = []
    stored_bytes = 0
    with pq.ParquetWriter(path, TABLE_SCHEMA) as writer:
        for row in ordered:
            item = release_row(row, image_cache)
            size = len(item["image"])
            if batch and (len(batch) >= 32 or stored_bytes + size > PARQUET_BATCH_BYTES):
                writer.write_table(pa.Table.from_pylist(batch, schema=TABLE_SCHEMA))
                batch.clear()
                stored_bytes = 0
            if size > PARQUET_BATCH_BYTES:
                writer.write_table(pa.Table.from_pylist([item], schema=TABLE_SCHEMA))
            else:
                batch.append(item)
                stored_bytes += size
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=TABLE_SCHEMA))


def split_quality(accepted):
    groups = {
        split: {row["image_group_id"] for row in accepted if row["split"] == split}
        for split in SPLITS
    }
    counts = {split: len(items) for split, items in groups.items()}
    total = sum(counts.values())
    warnings = []
    if total < 30:
        warnings.append("Fewer than 30 published visual groups. The 80/10/10 split is a target, not a quota.")
    missing = [name for name, count in counts.items() if not count]
    if missing:
        warnings.append(f"Empty published splits: {', '.join(missing)}. Do not use them for evaluation.")
    return counts, warnings


def isolation_quality(rows):
    eligible = [row for row in rows if row.get("isolation_eligible")]
    total = len(eligible)
    isolated = sum(row["reason"] == "cross_split_near_duplicate" for row in eligible)
    initially = sum(row["initially_blocked"] for row in eligible)
    moved = sum(row["proposed_split"] != row["split"] for row in eligible)
    return {
        "eligible_rows": total,
        "initial_isolated_rows": initially,
        "initial_rate": initially / total if total else 0.0,
        "isolated_rows": isolated,
        "rate": isolated / total if total else 0.0,
        "moved_rows": moved,
    }

def publish(output, run_id, config, rows, readiness):
    releases = output / "releases"
    releases.mkdir(exist_ok=True)
    destination = releases / run_id
    if destination.exists():
        verify(destination)
        return destination

    with tempfile.TemporaryDirectory(dir=output, prefix=".publish-") as temporary:
        staging = Path(temporary) / "release"
        staging.mkdir()
        audit = [{key: value for key, value in row.items() if not key.startswith("_")}
                 for row in rows]
        review = [row for row in audit if row["status"] == "review"]
        (staging / "audit.jsonl").write_bytes(b"".join(json_bytes(row) + b"\n" for row in audit))
        (staging / "review.jsonl").write_bytes(b"".join(json_bytes(row) + b"\n" for row in review))
        accepted = [row for row in rows if row["status"] == "accepted"]
        image_cache = PublicationImages()
        for split in SPLITS:
            samples = [row for row in accepted if row["split"] == split]
            write_split(staging / f"{split}.parquet", samples, image_cache)
        group_counts, split_warnings = split_quality(accepted)
        isolation = isolation_quality(rows)
        if isolation["initial_rate"] > 0.10:
            split_warnings.append("Initial visual conflicts exceeded 10% of eligible samples.")
        if isolation["rate"] > 0.05:
            split_warnings.append("More than 5% of eligible samples were isolated for visual conflicts.")
        if isolation["moved_rows"]:
            split_warnings.append("Connected visual families were reassigned. Check split coverage before evaluation.")
        counters = {
            "total": len(rows),
            "statuses": dict(Counter(row["status"] for row in rows)),
            "reasons": dict(Counter(row["reason"] for row in rows)),
            "splits": {split: sum(row["split"] == split for row in accepted) for split in SPLITS},
            "groups_per_split": group_counts,
            "split_warnings": split_warnings,
            "split_isolation": isolation,
            "evaluation_readiness": readiness,
        }
        from .reporting import html_report

        (staging / "quality.json").write_bytes(json_bytes(counters))
        (staging / "review-template.csv").write_bytes(template(review))
        (staging / "report.html").write_bytes(html_report(run_id, audit, counters))
        files = {name: digest_file(staging / name) for name in sorted(RELEASE_FILES)}
        (staging / "manifest.json").write_bytes(json_bytes({
            "release_id": run_id, "config": config, "sha256": files,
        }))
        verify(staging)
        staging.rename(destination)
    return destination


def build(
    manifest: Path, output: Path, scorer_mode: str, threshold: float | None,
    shard_size: int, fixture_path: Path | None, *,
    reviews_path: Path | None = None, executor: str = "local", workers: int = 1,
    on_shard_written: Callable[[int], None] | None = None,
    max_isolation_rate: float = DEFAULT_MAX_ISOLATION_RATE,
    max_image_pixels: int | Integral = DEFAULT_MAX_IMAGE_PIXELS,
    require_evaluation: bool = False,
    min_eval_rows: int | None = None,
    eval_size_only: bool = False,
) -> dict[str, Any]:
    max_image_pixels = normalize_image_pixel_limit(max_image_pixels)
    if not 0 <= max_isolation_rate <= 1:
        raise ValueError("Maximum isolation rate must be in [0, 1].")
    if scorer_mode == "rules":
        if threshold is not None:
            raise ValueError("Rules mode does not accept a threshold.")
    elif threshold is None or not -1 <= threshold <= 1:
        raise ValueError("Scoring requires an explicit threshold in [-1, 1].")
    if min_eval_rows is not None and (type(min_eval_rows) is not int or min_eval_rows < 1):
        raise ValueError("Minimum evaluation rows must be a positive integer.")
    if eval_size_only and (require_evaluation or min_eval_rows is None):
        raise ValueError("Evaluation size only requires minimum evaluation rows and excludes strict evaluation.")
    output.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(output / ".writer.sqlite3", timeout=0)) as connection:
        try:
            connection.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc).lower():
                raise ValueError("Another PairForge build is writing to this output directory.") from exc
            raise
        return _build(manifest, output, scorer_mode, threshold, shard_size, fixture_path,
                      reviews_path, executor, workers, on_shard_written, max_isolation_rate, max_image_pixels,
                      require_evaluation, min_eval_rows, eval_size_only)


def _build(manifest, output, scorer_mode, threshold, shard_size, fixture_path,
           reviews_path, executor, workers, on_shard_written, max_isolation_rate, max_image_pixels,
           require_evaluation, min_eval_rows, eval_size_only):
    rows, manifest_hash = ingest(manifest, max_isolation_rate, max_image_pixels=max_image_pixels)
    scoring = {
        "engine_version": __version__,
        "input_manifest_sha256": manifest_hash,
        "image_snapshot_sha256": digest(json_bytes([
            [row["image_sha256"], row["reason"]] for row in rows
        ])),
        "scorer": scorer_mode,
        "shard_size": shard_size,
    }
    fixtures = None
    if scorer_mode == "fixture":
        fixture_payload = fixture_path.read_bytes()
        fixtures = json.loads(fixture_payload)
        if not isinstance(fixtures, dict):
            raise ValueError("Fixture scores must be an object keyed by sample ID.")
        scoring["fixture_scores_sha256"] = digest(fixture_payload)
    if scorer_mode == "clip":
        scoring.update(model=CLIP_MODEL, model_revision=CLIP_REVISION,
                       numerical_profile=executor)
        if executor == "local":
            scoring["thread_environment"] = {
                key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
            }
        try:
            scoring["runtime"] = {package: version(package) for package in ("torch", "transformers")}
        except ImportError as exc:
            raise ValueError("Install the model dependencies with uv sync --locked --extra clip.") from exc
    execution = {"executor": executor, "workers": workers}
    if executor == "ray":
        try:
            execution["ray_version"] = version("ray")
        except ImportError as exc:
            raise ValueError("Install Ray with uv sync --locked --extra ray.") from exc
    score_id = digest(json_bytes(scoring))
    config = {
        **scoring, **execution,
        "threshold": threshold if scorer_mode != "rules" else None,
        "score_cache_id": score_id,
        "split_rule": SPLIT_RULE,
        "max_isolation_rate": max_isolation_rate,
        "max_image_pixels": max_image_pixels,
        "parquet_dimensions": PARQUET_DIMENSIONS_FORMAT,
        "evaluation_rule": EVALUATION_RULE,
    }
    reviews = {}
    if reviews_path is not None:
        review_payload = reviews_path.read_bytes()
        reviews = read_decisions(review_payload)
        if reviews:
            config["reviews_sha256"] = digest(json_bytes(reviews))
    run_id = digest(json_bytes(config))
    state = output / "state" / score_id
    state.mkdir(parents=True, exist_ok=True)

    candidates = [row for row in rows if row["status"] == "candidate"]
    batches = [candidates[start:start + shard_size] for start in range(0, len(candidates), shard_size)]
    finished, missing = {}, []
    for index, batch in enumerate(batches):
        result = state / f"{index:06d}.scores.json"
        marker = state / f"{index:06d}.commit.json"
        payload = result.read_bytes() if marker.is_file() and result.is_file() else None
        if payload is not None and read_json(marker)["sha256"] == digest(payload):
            finished[index] = json.loads(payload)
        else:
            missing.append((index, batch))
    reused = len(finished)
    rows_scored = 0
    if missing:
        engine = with_ray(missing, scorer_mode, fixtures, workers) if executor == "ray" else locally(
            missing, scorer_mode, fixtures)
        for index, decisions in engine:
            if index in finished or not 0 <= index < len(batches):
                raise ValueError("Scoring executor returned a duplicate or unknown shard.")
            payload = json_bytes(decisions)
            write_atomic(state / f"{index:06d}.scores.json", payload)
            if on_shard_written is not None:
                on_shard_written(index)
            write_atomic(state / f"{index:06d}.commit.json", json_bytes({"sha256": digest(payload)}))
            finished[index] = decisions
            if scorer_mode != "rules":
                rows_scored += len(decisions)
    for index, batch in enumerate(batches):
        for row, decision in zip(batch, finished[index], strict=True):
            if decision["sample_id"] != row["sample_id"]:
                raise ValueError("Shard checkpoint does not match its input sample IDs.")
            score = decision["score"]
            if score is not None and (not math.isfinite(score) or not -1 <= score <= 1):
                raise ValueError("Scores must be finite and in [-1, 1].")
            row["score"] = score
            if row.get("cross_split_blocked_by") is not None:
                reject(row, "cross_split_near_duplicate")
            elif score is not None and threshold is not None and score < threshold:
                row.update(status="review", reason="low_image_text_similarity")
            else:
                row.update(status="accepted", reason="passed")
    apply_decisions(rows, reviews)
    deduplicate_corrections(rows)
    readiness = evaluation_readiness(rows)
    enforce_family_disjointness = require_evaluation or (min_eval_rows is not None and not eval_size_only)
    if enforce_family_disjointness and readiness["status"] != FAMILY_DISJOINT:
        raise ValueError(f"Evaluation requirement not met: {readiness['summary']}")
    if min_eval_rows is not None:
        counts = Counter(row["split"] for row in rows if row["status"] == "accepted")
        if min(counts["validation"], counts["test"]) < min_eval_rows:
            raise ValueError(
                f"Evaluation requires at least {min_eval_rows} accepted rows in each of validation and test "
                f"(validation={counts['validation']}, test={counts['test']})."
            )
    dest = publish(output, run_id, config, rows, readiness)
    return {
        "release": str(dest), "release_id": run_id, "score_cache_id": score_id,
        "shards_reused": reused, "shards_computed": len(finished) - reused,
        "rows_scored_this_run": rows_scored, "reviews_applied": len(reviews),
        "evaluation_status": readiness["status"],
    }


def read_audit(release: Path, config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Read release audit rows while preserving nullable fields and legacy formats."""
    config = config or {}
    split_rule = config.get("split_rule")
    has_pixel_guard = split_rule in (SPLIT_RULE, PIXEL_GUARD_SPLIT_RULE)
    has_family_readiness = config.get("evaluation_rule") == EVALUATION_RULE
    has_parquet_dimensions = config.get("parquet_dimensions") == PARQUET_DIMENSIONS_FORMAT
    required_sample_fields: tuple[str, ...] = ("source", "source_image_id", "image_path", "caption", "image_sha256")
    if config.get("engine_version") != LEGACY_ENGINE_VERSION:
        required_sample_fields += ("sample_fingerprint",)
    rows = []
    with (release / "audit.jsonl").open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            location = f"Invalid audit record at line {line_number}"
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{location}: expected valid JSON.") from exc
            if not isinstance(row, dict) or row.get("status") not in ("accepted", "review", "rejected"):
                raise ValueError(f"{location}: expected an object with a valid status.")
            if "sample_id" not in row or (row["sample_id"] is not None and not isinstance(row["sample_id"], str)):
                raise ValueError(f"{location}: sample_id must be a string or null.")
            if "split" not in row or (row["split"] is not None and row["split"] not in SPLITS):
                raise ValueError(f"{location}: invalid split.")
            if row["status"] != "rejected" and (not row["sample_id"] or row["split"] is None):
                raise ValueError(f"{location}: accepted and review rows require a sample_id and split.")
            if not isinstance(row.get("reason"), str):
                raise ValueError(f"{location}: reason must be a string.")
            for field in ("source", "source_image_id", "image_path", "caption", "image_sha256",
                          "pixel_sha256", "image_group_id", "sample_fingerprint"):
                if row.get(field) is not None and not isinstance(row[field], str):
                    raise ValueError(f"{location}: {field} must be a string or null.")
            image_hash = row.get("image_sha256")
            if image_hash is not None and not SHA256_HEX.fullmatch(image_hash):
                raise ValueError(f"{location}: image_sha256 must be a lowercase SHA-256 hex digest.")
            width, height = row.get("image_width"), row.get("image_height")
            if (has_parquet_dimensions and row["status"] == "accepted") or width is not None or height is not None:
                if type(width) is not int or type(height) is not int or min(width, height) < 1:
                    raise ValueError(f"{location}: image dimensions must be positive integers.")
            if row["status"] != "rejected":
                for field in required_sample_fields:
                    if not row.get(field):
                        raise ValueError(f"{location}: {field} is required.")
            score = row.get("score")
            if "score" not in row or (score is not None and (type(score) not in (int, float) or not -1 <= score <= 1)):
                raise ValueError(f"{location}: score must be null or a number in [-1, 1].")
            required_neighbors = set()
            if has_pixel_guard and (row["status"] == "accepted" or row.get("image_group_id") is not None):
                required_neighbors.add("related_pixel_sha256")
            if has_family_readiness and (row["status"] == "accepted" or row.get("image_group_id") is not None):
                if not row.get("image_group_id"):
                    raise ValueError(f"{location}: image_group_id is required.")
                required_neighbors.add("related_image_group_ids")
            for field in ("related_pixel_sha256", "related_image_group_ids"):
                if field in row or field in required_neighbors:
                    neighbors = row.get(field)
                    if not isinstance(neighbors, list) or not all(isinstance(item, str) for item in neighbors):
                        raise ValueError(f"{location}: {field} must be a list of strings.")
            if split_rule == SPLIT_RULE and (
                row.get("image_group_id") is not None or row["status"] == "accepted"
                or "isolation_eligible" in row or "initially_blocked" in row
            ):
                if row.get("proposed_split") not in SPLITS:
                    raise ValueError(f"{location}: invalid proposed_split.")
                if any(type(row.get(field)) is not bool for field in ("initially_blocked", "isolation_eligible")):
                    raise ValueError(f"{location}: expected boolean isolation flags.")
            rows.append(row)
    return rows


def verify(release: Path, expected_manifest_sha256: str | None = None) -> dict[str, Any]:
    info, _ = verify_with_audit(release, expected_manifest_sha256)
    return info


def verify_with_audit(
    release: Path, expected_manifest_sha256: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return verification metadata and the audit rows used to verify the release."""
    manifest_path = release / "manifest.json"
    manifest_sha256 = digest_file(manifest_path)
    if expected_manifest_sha256 is not None and manifest_sha256 != expected_manifest_sha256.lower():
        raise ValueError("Manifest hash does not match the independently provided value.")
    manifest = read_json(manifest_path)
    config = manifest["config"]
    if manifest["release_id"] != digest(json_bytes(config)):
        raise ValueError("Release configuration does not match its ID.")
    expected_files = LEGACY_RELEASE_FILES if config["engine_version"] == LEGACY_ENGINE_VERSION else RELEASE_FILES
    if set(manifest["sha256"]) != expected_files:
        raise ValueError("Release contains a missing or unexpected manifest entry.")
    for name, expected in manifest["sha256"].items():
        if digest_file(release / name) != expected:
            raise ValueError(f"File failed checksum verification: {name}")

    audit = read_audit(release, config)
    accepted = [row for row in audit if row["status"] == "accepted"]
    expected = {row["sample_id"]: row for row in accepted}
    if len(expected) != len(accepted):
        raise ValueError("Duplicate accepted sample ID in audit.")
    split_rule = config.get("split_rule")
    has_visual_groups = split_rule in (SPLIT_RULE, LEGACY_VISUAL_SPLIT_RULE, PIXEL_GUARD_SPLIT_RULE)
    columns = ["sample_id", "source", "source_image_id", "image_sha256", "caption", "score"]
    if "parquet_dimensions" in config:
        if config["parquet_dimensions"] != PARQUET_DIMENSIONS_FORMAT:
            raise ValueError("Unknown Parquet dimensions format.")
        columns += IMAGE_DIMENSION_FIELDS
    grouping = ["image_sha256"]
    if has_visual_groups:
        grouping += ["pixel_sha256", "image_group_id"]
        columns += ["pixel_sha256", "image_group_id"]
    seen = set()
    group_split: dict[tuple[str, str], str] = {}
    with duckdb.connect() as db:
        for split in SPLITS:
            file = str(release / f"{split}.parquet")
            selection = ", ".join(columns)
            cursor = db.execute(f"SELECT {selection}, sha256(image) FROM read_parquet(?)", [file])
            while records := cursor.fetchmany(512):
                for record in records:
                    row = dict(zip([*columns, "actual_image_hash"], record, strict=True))
                    key = row["sample_id"]
                    expected_row = expected.get(key)
                    if key in seen or expected_row is None or expected_row["split"] != split:
                        raise ValueError(f"Unexpected or duplicate published sample: {key} in {split}")
                    if row["actual_image_hash"] != row["image_sha256"]:
                        raise ValueError(f"Image payload digest mismatch: {key}")
                    for field in columns:
                        if row[field] != expected_row.get(field):
                            raise ValueError(f"Parquet and audit disagree: {key}, field {field}")
                    for field in grouping:
                        group = row[field]
                        if not isinstance(group, str) or not SHA256_HEX.fullmatch(group):
                            raise ValueError(f"Invalid {field}: {key}")
                        if group_split.setdefault((field, group), split) != split:
                            raise ValueError(f"{field} crosses dataset splits: {group}")
                    if has_visual_groups:
                        proposed = expected_row["proposed_split"] if split_rule == SPLIT_RULE else split
                        if select_split(row["image_group_id"]) != proposed:
                            raise ValueError(f"Visual group has an incorrect proposed split: {key}")
                    seen.add(key)
    if expected.keys() != seen:
        raise ValueError("Published sample membership does not match the audit.")
    quality = {}
    if split_rule == SPLIT_RULE or config.get("evaluation_rule") == EVALUATION_RULE:
        quality = read_json(release / "quality.json")
        if not isinstance(quality, dict):
            raise ValueError("Release quality report must be an object.")
    if split_rule == SPLIT_RULE:
        isolation = isolation_quality(audit)
        if (quality.get("split_isolation") != isolation
                or isolation["rate"] > config["max_isolation_rate"]):
            raise ValueError("Release isolation does not match the audit or configured budget.")
    if split_rule in (SPLIT_RULE, PIXEL_GUARD_SPLIT_RULE):
        for row in accepted:
            for other in row["related_pixel_sha256"]:
                neighbor_split = group_split.get(("pixel_sha256", other))
                if neighbor_split is not None and neighbor_split != row["split"]:
                    raise ValueError(f"Published visual neighbors cross splits: {row['sample_id']}")
    status = {}
    if config.get("evaluation_rule") == EVALUATION_RULE:
        readiness = evaluation_readiness(audit)
        if quality.get("evaluation_readiness") != readiness:
            raise ValueError("Evaluation readiness does not match the audit.")
        status["evaluation_status"] = readiness["status"]
    info = {"release_id": manifest["release_id"], "audit_rows": len(audit),
            "published_rows": len(seen), "manifest_sha256": manifest_sha256, "verified": True, **status}
    return info, audit
