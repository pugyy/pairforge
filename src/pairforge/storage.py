"""Bounded Parquet publication and readback, including single-file legacy splits."""

from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .cache import Cache, Row
from .common import digest, is_digest, read_json
from .images import SPLITS
from .ingestion import MAX_CONFIGURED_IMAGE_PIXELS, checked_payload, inspect_image
from .isolation import PROTECTION_RULE, Reference

PARQUET_BATCH_BYTES = 32 * 1024 * 1024
DEFAULT_PART_BYTES = 512 * 1024 * 1024
PARQUET_DIMENSIONS_FORMAT = "width-height/v1"
IMAGE_DIMENSION_FIELDS = ("image_width", "image_height")
FORMAT = "pairforge/parquet-v2"
LEGACY_ENGINE_VERSION = "0.1.0"
SIDECARS = {"audit.jsonl", "review.jsonl", "quality.json", "report.html", "review-template.csv"}
LEGACY_RELEASE_FILES = {
    "audit.jsonl",
    "review.jsonl",
    "quality.json",
    *(f"{split}.parquet" for split in SPLITS),
}
RELEASE_FILES = SIDECARS | LEGACY_RELEASE_FILES
TABLE_SCHEMA = pa.schema(
    [
        ("sample_id", pa.string()),
        ("source", pa.string()),
        ("source_image_id", pa.string()),
        ("image_sha256", pa.string()),
        ("pixel_sha256", pa.string()),
        ("image_group_id", pa.string()),
        ("caption", pa.string()),
        ("image", pa.binary()),
        *((field, pa.int64()) for field in IMAGE_DIMENSION_FIELDS),
        ("score", pa.float64()),
        ("visual_family_id", pa.string()),
        ("group_id", pa.string()),
    ]
)

Parts = dict[str, list[Row]]


class PublicationImages:
    """LRU for payloads with space for one adjacent oversized image."""

    def __init__(
        self,
        limit: int = PARQUET_BATCH_BYTES,
        reader: Callable[[Row], bytes] = checked_payload,
    ):
        self.limit = limit
        self.reader = reader
        self.size = 0
        self.items: OrderedDict[tuple[str, str], bytes] = OrderedDict()
        self.oversized: tuple[tuple[str, str], bytes] | None = None

    def get(self, row: Row) -> bytes:
        key = (row["_path"], row["image_sha256"])
        if self.oversized is not None and self.oversized[0] == key:
            return self.oversized[1]
        self.oversized = None
        if key in self.items:
            self.items.move_to_end(key)
            return self.items[key]
        data = self.reader(row)
        if len(data) <= self.limit:
            while self.size + len(data) > self.limit:
                _, removed = self.items.popitem(last=False)
                self.size -= len(removed)
            self.items[key] = data
            self.size += len(data)
        else:
            self.oversized = key, data
        return data


def ordered_samples(samples: Iterable[Row]) -> list[Row]:
    return sorted(samples, key=lambda row: (row["image_sha256"], row["image_path"], row["line"]))


def write_rows(
    path: Path,
    samples: Iterable[Row],
    image_cache: PublicationImages,
    batch_bytes: int = PARQUET_BATCH_BYTES,
) -> None:
    batch: list[Row] = []
    stored = 0
    # Compressed input bytes need neither dictionary encoding nor min/max statistics.
    metadata_columns = [name for name in TABLE_SCHEMA.names if name != "image"]
    compression = {name: "zstd" for name in metadata_columns}
    compression["image"] = "none"
    with pq.ParquetWriter(
        path,
        TABLE_SCHEMA,
        compression=compression,
        use_dictionary=metadata_columns,
        write_statistics=metadata_columns,
    ) as writer:
        for row in samples:
            payload = image_cache.get(row)
            size = len(payload)
            if batch and (len(batch) >= 32 or stored + size > batch_bytes):
                writer.write_table(pa.Table.from_pylist(batch, schema=TABLE_SCHEMA))
                batch.clear()
                stored = 0
            batch.append({**{name: row.get(name) for name in metadata_columns}, "image": payload})
            stored += size
            if stored >= batch_bytes:
                writer.write_table(pa.Table.from_pylist(batch, schema=TABLE_SCHEMA))
                batch.clear()
                stored = 0
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=TABLE_SCHEMA))


def part_name(split: str, index: int, count: int) -> str:
    return f"{split}.parquet" if count == 1 else f"{split}-{index:05d}.parquet"


def partition_rows(samples: list[Row], limit: int) -> list[tuple[int, int, int]]:
    """Partition on uncompressed image bytes. Oversized samples stand alone."""
    ranges = []
    start = used = 0
    for index, row in enumerate(samples):
        size = row["image_bytes"]
        if index > start and used + size > limit:
            ranges.append((start, index, used))
            start, used = index, 0
        used += size
    ranges.append((start, len(samples), used))
    return ranges


def parts_for(
    rows: list[Row],
    limit: int,
    staging: Path | None = None,
    image_cache: PublicationImages | None = None,
) -> Parts:
    """A single deterministic partition plan is shared by build and verify."""
    parts: Parts = {split: [] for split in SPLITS}
    for split in SPLITS:
        samples = ordered_samples(
            row for row in rows if row["status"] == "accepted" and row["split"] == split
        )
        ranges = partition_rows(samples, limit)
        for index, (start, end, used) in enumerate(ranges):
            name = part_name(split, index, len(ranges))
            if staging is not None and image_cache is not None:
                write_rows(staging / name, samples[start:end], image_cache)
            parts[split].append({"file": name, "rows": end - start, "image_bytes": used})
    return parts


def layout(manifest: Row) -> Parts:
    """Infer legacy names. In v2 accept only an exact, numbered file allowlist."""
    config = manifest["config"]
    if "format" not in config:
        if "parts" in manifest or config.get("engine_version", "").split(".")[0] not in ("0", "1"):
            raise ValueError("Unknown release format.")
        return {split: [{"file": f"{split}.parquet"}] for split in SPLITS}
    if config["format"] != FORMAT:
        raise ValueError("Unknown release format.")
    parts = manifest.get("parts")
    if not isinstance(parts, dict) or set(parts) != set(SPLITS):
        raise ValueError("Release must list Parquet parts for each split.")
    for split, items in parts.items():
        if not isinstance(items, list) or not items:
            raise ValueError(f"Missing Parquet parts: {split}")
        for index, part in enumerate(items):
            if (
                not isinstance(part, dict)
                or part.get("file") != part_name(split, index, len(items))
                or any(type(part.get(k)) is not int or part[k] < 0 for k in ("rows", "image_bytes"))
            ):
                raise ValueError(f"Invalid Parquet part: {split}, index {index}")
    return parts


def release_files(manifest: Row, parts: Parts) -> set[str]:
    if manifest["config"]["engine_version"] == LEGACY_ENGINE_VERSION:
        return LEGACY_RELEASE_FILES
    return SIDECARS | {part["file"] for items in parts.values() for part in items}


def split_paths(release: Path, split: str) -> list[Path]:
    """Resolve the declared ordered files after verifying a release."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    manifest = read_json(release / "manifest.json")
    if (
        not isinstance(manifest, dict)
        or not isinstance(manifest.get("config"), dict)
        or not isinstance(manifest["config"].get("engine_version"), str)
    ):
        raise ValueError("Invalid release manifest.")
    paths = [release / entry["file"] for entry in layout(manifest)[split]]
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError(f"Missing or linked Parquet part in {split}.")
    return paths


def file_batches(
    path: Path,
    *,
    columns: list[str] | None = None,
    batch_size: int = 32,
    strict_schema: bool = False,
) -> Iterator[pa.RecordBatch]:
    try:
        with pq.ParquetFile(path, pre_buffer=False) as parquet:
            if strict_schema and not parquet.schema_arrow.equals(TABLE_SCHEMA):
                raise ValueError(f"Unexpected Parquet schema in {path.name}.")
            if columns and not set(columns).issubset(parquet.schema_arrow.names):
                raise ValueError(f"Required columns are missing in {path.name}.")
            for group in range(parquet.num_row_groups):
                # Never coalesce the large, intentionally isolated row groups.
                yield from parquet.iter_batches(
                    batch_size=batch_size, columns=columns, row_groups=[group], use_threads=False
                )
    except (pa.ArrowException, OSError) as exc:
        raise ValueError(f"Cannot read Parquet part {path.name}: {exc}") from exc


def iter_split_batches(
    release: Path,
    split: str,
    *,
    columns: list[str] | None = None,
    batch_size: int = 32,
) -> Iterator[pa.RecordBatch]:
    """Stream a split from a previously verified release, one row group at a time."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Batch size must be a positive integer.")
    for path in split_paths(release, split):
        yield from file_batches(path, columns=columns, batch_size=batch_size)


def load_reference(
    release: Path,
    info: Row,
    audit: list[Row],
    splits: tuple[str, ...],
    cache: Cache | None,
) -> Reference:
    """Build a reference index from original bytes, including older releases."""
    selected = {
        row["sample_id"]: row for row in audit if row["status"] == "accepted" and row["split"] in splits
    }
    if not selected:
        raise ValueError("The protected release has no accepted rows in the requested splits.")
    ref = Reference(
        {
            "rule": PROTECTION_RULE,
            "release_id": info["release_id"],
            "manifest_sha256": info["manifest_sha256"],
            "splits": list(splits),
            "rows": len(selected),
        }
    )
    pixels: dict[str, str] = {}
    for split in splits:
        for batch in iter_split_batches(release, split, columns=["sample_id", "image_sha256", "image"]):
            for record in batch.to_pylist():
                key = record["sample_id"]
                row = selected.pop(key, None)
                sha = record["image_sha256"]
                if (
                    row is None
                    or row["split"] != split
                    or row["image_sha256"] != sha
                    or digest(record["image"]) != sha
                ):
                    raise ValueError(f"Protected release changed during indexing: {key}")
                if sha not in pixels:
                    decoded = inspect_image(record["image"], MAX_CONFIGURED_IMAGE_PIXELS, cache)
                    if not decoded.feature:
                        raise ValueError(f"Cannot decode protected image: {key} ({decoded.error})")
                    pixels[sha] = decoded.feature.pixels
                    ref.signatures[decoded.feature.pixels] = decoded.feature
                pixel = pixels[sha]
                if is_digest(row.get("pixel_sha256")) and row["pixel_sha256"] != pixel:
                    raise ValueError(f"Protected image fingerprint mismatch: {key}")
                ref.split_by_pixel.setdefault(pixel, split)
                if group := row.get("group_id"):
                    ref.pixel_by_group[group] = min(pixel, ref.pixel_by_group.get(group, pixel))
    if selected:
        raise ValueError("Protected release membership changed during indexing.")
    ref.config["unique_pixels"] = len(ref.signatures)
    if cache:
        cache.db.commit()
    return ref
