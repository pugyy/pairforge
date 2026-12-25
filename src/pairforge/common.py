"""Canonical serialization, strict JSON and durable local-file writes."""

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO, TypeGuard, cast

SHA256_HEX = re.compile(r"[0-9a-f]{64}")
SAMPLE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,159}")
MAX_CAPTION_CHARS = 32_768
MAX_FIELD_CHARS = 4096
MAX_LINE_BYTES = 1024 * 1024


def is_digest(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and SHA256_HEX.fullmatch(value) is not None


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    record: dict[str, Any] = {}
    for key, value in pairs:
        if key in record:
            raise ValueError("Duplicate JSON key.")
        record[key] = value
    return record


def _invalid_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON number: {value}")


def parse_json(payload: str | bytes) -> Any:
    """JSON must be UTF-8. Disallow silent duplicate keys and NaN/Infinity."""
    if isinstance(payload, bytes):
        payload = payload.decode("utf-8-sig")
    try:
        return json.loads(payload, object_pairs_hook=_object, parse_constant=_invalid_constant)
    except RecursionError as exc:
        raise ValueError("JSON nesting is too deep.") from exc


def read_json(path: Path) -> Any:
    try:
        return parse_json(path.read_bytes())
    except ValueError as exc:
        raise ValueError(f"Invalid JSON in {path.name}: {exc}") from exc


def sync_directory(directory: Path) -> None:
    if os.name == "posix":
        fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


@contextmanager
def atomic_output(path: Path) -> Iterator[BinaryIO]:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            yield cast(BinaryIO, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        sync_directory(path.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_atomic(path: Path, data: bytes) -> None:
    with atomic_output(path) as handle:
        handle.write(data)


@contextmanager
def dataset_staging(target: Path) -> Iterator[Path]:
    """Generate inputs privately. Publish the manifest last and never replace a user's files."""
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        raise ValueError(f"Choose an empty dataset directory: {target}")
    with tempfile.TemporaryDirectory(dir=target, prefix=".dataset-") as temporary:
        stage = Path(temporary)
        (stage / "images").mkdir()
        yield stage
        if any(path.name != stage.name for path in target.iterdir()):
            raise ValueError(f"Dataset directory changed during generation: {target}")
        (stage / "images").rename(target / "images")
        # The only other products are small JSON metadata and a JSONL manifest.
        for path in sorted(stage.iterdir(), key=lambda file: file.name == "samples.jsonl"):
            with (target / path.name).open("xb") as handle:
                handle.write(path.read_bytes())
                handle.flush()
                os.fsync(handle.fileno())
        sync_directory(target)


def public_fields(row: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if not k.startswith("_")}


def audit_lines(rows: Iterable[dict[str, Any]]) -> Iterator[bytes]:
    for row in rows:
        yield json_bytes(public_fields(row)) + b"\n"


def line_digest(rows: Iterable[dict[str, Any]]) -> str:
    fingerprint = hashlib.sha256()
    for line in audit_lines(rows):
        fingerprint.update(line)
    return fingerprint.hexdigest()


def valid_text(value: str) -> bool:
    return re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff]", value) is None


def valid_score(score: object) -> bool:
    return isinstance(score, (float, int)) and not isinstance(score, bool) and -1 <= score <= 1


def reject(row: dict[str, Any], reason: str) -> None:
    row.update(status="rejected", reason=reason)
