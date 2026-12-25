"""Read physical JSONL records and compute a bounded snapshot of each image."""

import hashlib
import os
import re
import stat
import struct
import unicodedata
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from io import BytesIO
from numbers import Integral
from pathlib import Path, PureWindowsPath
from typing import Any

from PIL import Image, UnidentifiedImageError

from .cache import Cache, Row
from .common import (
    MAX_CAPTION_CHARS,
    MAX_FIELD_CHARS,
    MAX_LINE_BYTES,
    SAMPLE_ID,
    digest,
    json_bytes,
    parse_json,
    reject,
    valid_text,
)
from .images import ImageSignature, signature

DEFAULT_MAX_IMAGE_PIXELS = 25_000_000
MAX_CONFIGURED_IMAGE_PIXELS = 50_000_000
DEFAULT_MAX_IMAGE_BYTES = 64 * 1024 * 1024
MAX_CONFIGURED_IMAGE_BYTES = 512 * 1024 * 1024
# Only use Pillow's built-in raster decoders, without spawning external renderers.
Image.init()
FORMATS = tuple(
    name
    for name in ("JPEG", "PNG", "WEBP", "AVIF", "GIF", "BMP", "TIFF", "PPM", "JPEG2000")
    if name in Image.OPEN
)
INPUT_FIELDS = ("sample_id", "source", "source_image_id", "image_path", "caption")
WINDOWS_DEVICE = re.compile(r"(?i)(?:NUL|CON|PRN|AUX|COM[1-9¹²³]|LPT[1-9¹²³]|CONIN\$|CONOUT\$)")
FeatureFunction = Callable[[Image.Image], ImageSignature]


def positive_limit(limit: int | Integral, maximum: int, label: str) -> int:
    if isinstance(limit, bool) or not isinstance(limit, (int, Integral)) or not 1 <= int(limit) <= maximum:
        raise ValueError(f"{label} must be an integer in [1, {maximum}].")
    return int(limit)


def normalize_image_pixel_limit(limit: int | Integral) -> int:
    return positive_limit(limit, MAX_CONFIGURED_IMAGE_PIXELS, "Maximum image pixels")


def physical_lines(path: Path, hasher: Any) -> Iterator[bytes | None]:
    """Limit allocations even for a single enormous, malformed line."""
    with path.open("rb") as stream:
        while block := stream.readline(MAX_LINE_BYTES + 1):
            hasher.update(block)
            if len(block) <= MAX_LINE_BYTES:
                yield block
                continue
            while not block.endswith(b"\n") and (block := stream.readline(MAX_LINE_BYTES)):
                hasher.update(block)
            yield None


def parse_record(line: bytes | None, number: int) -> Row:
    row: Row = dict.fromkeys(INPUT_FIELDS)
    row.update(
        line=number,
        group_id=None,
        image_sha256=None,
        pixel_sha256=None,
        image_width=None,
        image_height=None,
        image_bytes=None,
        image_group_id=None,
        visual_family_id=None,
        split=None,
        score=None,
        status="candidate",
        reason=None,
        duplicate_of=None,
    )
    if line is None:
        reject(row, "record_too_large")
        return row
    try:
        entry = parse_json(line.decode("utf-8-sig" if number == 1 else "utf-8"))
    except UnicodeDecodeError:
        reject(row, "invalid_utf8")
        return row
    except ValueError:
        reject(row, "invalid_json")
        return row
    if not isinstance(entry, dict):
        reject(row, "invalid_record")
        return row
    for key in (*INPUT_FIELDS, "group_id"):
        value = entry.get(key)
        if not isinstance(value, str):
            continue
        if not valid_text(value):
            reject(row, "invalid_text")
            return row
        value = value.strip()
        if len(value) > (MAX_CAPTION_CHARS if key == "caption" else MAX_FIELD_CHARS):
            reject(row, "field_too_long")
            return row
        row[key] = value
    if any(not row[key] for key in INPUT_FIELDS[:-1]):
        reject(row, "missing_required_field")
    elif not SAMPLE_ID.fullmatch(row["sample_id"]):
        reject(row, "invalid_sample_id")
    elif entry.get("group_id") is not None and not row["group_id"]:
        reject(row, "invalid_group_id")
    elif not row["caption"]:
        reject(row, "empty_caption")
    return row


def relative_file(base: Path, name: str) -> Path | None:
    # Do not resolve an absolute path or UNC name before checking it. Avoid
    # Windows device aliases and NTFS alternate streams even on POSIX producers.
    windows = PureWindowsPath(name)
    if (
        windows.anchor
        or ":" in name
        or any(WINDOWS_DEVICE.fullmatch(component.split(".")[0].rstrip()) for component in windows.parts)
    ):
        return None
    try:
        path = (base / name).resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    return path if path.is_relative_to(base) else None


class ImageByteLimit(ValueError):
    pass


def bounded_payload(path: Path, limit: int) -> bytes:
    meta = path.stat()
    if not stat.S_ISREG(meta.st_mode):
        raise OSError("Not a regular file.")
    if meta.st_size > limit:
        raise ImageByteLimit()
    with path.open("rb") as stream:
        # Avoid allocating the full configured cap for each short file.
        payload = stream.read(min(meta.st_size, limit) + 1)
        if len(payload) > limit:
            raise ImageByteLimit()
        if len(payload) != meta.st_size:
            raise OSError("Image size changed while reading.")
    return payload


def checked_payload(row: Row) -> bytes:
    path = Path(row["_path"])
    try:
        if "_base" in row and not path.resolve().is_relative_to(row["_base"]):
            raise OSError("Image path moved outside the input directory.")
        content = bounded_payload(path, row.get("image_bytes") or MAX_CONFIGURED_IMAGE_BYTES)
    except (OSError, ValueError, RuntimeError) as exc:
        raise ValueError(f"Image changed during the run: {row['sample_id']}") from exc
    if digest(content) != row["image_sha256"]:
        raise ValueError(f"Image changed during the run: {row['sample_id']}")
    return content


@dataclass(frozen=True, slots=True)
class Inspection:
    sha256: str | None = None
    count: int | None = None
    size: tuple[int, int] | None = None
    feature: ImageSignature | None = None
    error: str | None = None


def inspect_image(
    content: bytes,
    limit: int,
    cache: Cache | None = None,
    *,
    compute: FeatureFunction = signature,
) -> Inspection:
    sha = digest(content)
    count = len(content)
    size = None
    if cache is not None and (cached := cache.feature(sha)) is not None:
        size = cached.width, cached.height
        if cached.width * cached.height <= limit:
            return Inspection(sha, count, size, cached)
        # Report the same pre-orientation header size as a cold, over-limit
        # inspection. Reading EXIF here could trigger an unwanted PNG decode.
        size = None
    try:
        with Image.open(BytesIO(content), formats=FORMATS) as image:
            size = image.size
            if min(size) <= 0:
                return Inspection(sha, count, error="image_decode_failed")
            if image.width * image.height > limit:
                return Inspection(sha, count, size, error="image_too_large")
            if getattr(image, "is_animated", False) or getattr(image, "n_frames", 1) != 1:
                return Inspection(sha, count, size, error="multiple_frames")
            feature = compute(image)
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        return Inspection(sha, count, size, error="image_too_large")
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        SyntaxError,
        OverflowError,
        struct.error,
        IndexError,
    ):
        return Inspection(sha, count, size, error="image_decode_failed")
    if cache is not None:
        cache.put_feature(sha, feature)
    return Inspection(sha, count, (feature.width, feature.height), feature)


def sample_fingerprint(row: Row) -> str:
    # Preserve fingerprints from 1.x for records without a declared group.
    values = [
        row["sample_id"],
        row["source"],
        row["source_image_id"],
        row["image_sha256"],
        row.get("original_caption", row["caption"]),
    ]
    if row.get("group_id") is not None:
        values.append(row["group_id"])
    return digest(json_bytes(values))


def pair_key(row: Row) -> tuple[str, str]:
    caption = unicodedata.normalize("NFC", row["caption"].casefold())
    return row["pixel_sha256"], " ".join(caption.split())


def read_input(
    manifest: Path,
    max_image_pixels: int,
    max_image_bytes: int,
    *,
    cache: Cache | None = None,
    compute: FeatureFunction = signature,
    progress: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[list[Row], str, dict[str, ImageSignature]]:
    base = manifest.parent.resolve()
    ids: set[str] = set()
    inspected: dict[Path, Inspection] = {}
    signatures: dict[str, ImageSignature] = {}
    seen_pairs: dict[tuple[str, str], str] = {}
    rows: list[Row] = []
    snapshot = hashlib.sha256()
    for number, line in enumerate(physical_lines(manifest, snapshot), start=1):
        if progress and number % 1000 == 0:
            progress({"stage": "ingest", "rows": number, "unique_images": len(signatures)})
        row = parse_record(line, number)
        rows.append(row)
        if row["status"] == "rejected":
            continue
        sample_id = row["sample_id"]
        if sample_id in ids:
            reject(row, "duplicate_sample_id")
            continue
        path = relative_file(base, row["image_path"])
        if path is None:
            reject(row, "path_outside_input_directory")
            continue
        row["_path"], row["_base"] = os.fspath(path), os.fspath(base)
        if path not in inspected:
            try:
                inspected[path] = inspect_image(
                    bounded_payload(path, max_image_bytes),
                    max_image_pixels,
                    cache,
                    compute=compute,
                )
            except ImageByteLimit:
                inspected[path] = Inspection(error="image_byte_limit")
            except OSError:
                inspected[path] = Inspection(error="image_unreadable")
        result = inspected[path]
        row.update(image_sha256=result.sha256, image_bytes=result.count)
        if result.size is not None:
            row["image_width"], row["image_height"] = result.size
        if result.error or result.feature is None:
            reject(row, result.error or "image_decode_failed")
            continue
        feature = result.feature
        row["pixel_sha256"] = feature.pixels
        signatures.setdefault(feature.pixels, feature)
        ids.add(sample_id)
        row["sample_fingerprint"] = sample_fingerprint(row)
        pair = pair_key(row)
        if pair in seen_pairs:
            row["duplicate_of"] = seen_pairs[pair]
            reject(row, "duplicate_image_caption")
            continue
        seen_pairs[pair] = sample_id
    if not rows:
        raise ValueError("The input manifest contains no rows.")
    if cache:
        cache.db.commit()
    return rows, snapshot.hexdigest(), signatures
