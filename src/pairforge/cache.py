"""Crash-consistent, content-addressed image signatures and model decisions.

Only the output-directory writer owns this disposable database. A feature hit still
requires hashing the current file. A score hit is independent of line or shard order.
"""

import sqlite3
import struct
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

from PIL import __version__ as pillow_version

from .common import digest, is_digest, json_bytes, parse_json, valid_score
from .images import ImageSignature

_FEATURE = struct.Struct(">32sQII768s")
_FEATURE_PROFILE = f"rgba-exif+rgb-white+single-frame/v2:{pillow_version}:"
Row = dict[str, Any]
Decision = tuple[float | None, bool]


@contextmanager
def writer_lock(output: Path) -> Iterator[None]:
    output.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(output / ".writer.sqlite3", timeout=0)) as lock:
        try:
            lock.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc).lower():
                raise ValueError("Another PairForge build is writing to this output directory.") from exc
            raise
        yield


@contextmanager
def open_cache(output: Path) -> Iterator["Cache"]:
    state = output / "state"
    state.mkdir(exist_ok=True)
    path = state / "cache-v2.sqlite3"
    try:
        with closing(sqlite3.connect(path)) as db:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute(
                "CREATE TABLE IF NOT EXISTS entries ("
                "key TEXT PRIMARY KEY, payload BLOB NOT NULL, checksum TEXT NOT NULL"
                ") WITHOUT ROWID"
            )
            cache = Cache(db)
            yield cache
            db.commit()
    except sqlite3.DatabaseError as exc:
        raise ValueError(
            f"Cannot use the local cache {path}: {exc}. "
            "Check free space and permissions. A damaged cache may be removed while no build is running."
        ) from exc


class Cache:
    def __init__(self, db: sqlite3.Connection):
        self.db = db
        self.feature_hits = 0
        self.features_computed = 0
        self.invalid_entries = 0

    def _read(self, key: str) -> bytes | None:
        # Keep a consistent read snapshot through the lookup pass. Otherwise
        # SQLite takes and drops file locks on every hit, especially costly on Windows.
        if not self.db.in_transaction:
            self.db.execute("BEGIN")
        row = self.db.execute("SELECT payload, checksum FROM entries WHERE key=?", (key,)).fetchone()
        if row is None:
            return None
        payload, checksum = row
        if not isinstance(payload, bytes) or digest(key.encode() + payload) != checksum:
            self.invalid_entries += 1
            return None
        return payload

    def _put(self, key: str, payload: bytes) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO entries VALUES (?, ?, ?)",
            (key, payload, digest(key.encode() + payload)),
        )

    def feature(self, image_hash: str) -> ImageSignature | None:
        payload = self._read(_FEATURE_PROFILE + image_hash)
        if payload is None:
            return None
        if len(payload) == _FEATURE.size:
            raw, difference, width, height, thumb = _FEATURE.unpack(payload)
            if width and height:
                self.feature_hits += 1
                return ImageSignature(raw.hex(), difference, thumb, width, height)
        self.invalid_entries += 1
        return None

    def put_feature(self, image_hash: str, item: ImageSignature) -> None:
        payload = _FEATURE.pack(
            bytes.fromhex(item.pixels), item.difference_hash, item.width, item.height, item.thumbnail
        )
        self._put(_FEATURE_PROFILE + image_hash, payload)
        self.features_computed += 1
        if self.features_computed % 256 == 0:
            self.db.commit()

    def decision(self, key: str, mode: str) -> Decision | None:
        payload = self._read(key)
        if payload is None:
            return None
        try:
            data = parse_json(payload)
            if isinstance(data, list) and len(data) == 2:
                return validate_decision(mode, *data)
        except ValueError:
            pass
        self.invalid_entries += 1
        return None

    def commit_shard(
        self,
        index: int,
        entries: list[tuple[str, Decision]],
        on_shard_written: Callable[[int], None] | None,
    ) -> None:
        # The callback deliberately runs inside the transaction so a hard stop
        # can never expose only part of a shard on resume.
        with self.db:
            for key, decision in entries:
                self._put(key, json_bytes(decision))
            if on_shard_written is not None:
                on_shard_written(index)


def validate_decision(mode: str, score: Any, truncated: Any) -> Decision:
    if type(truncated) is not bool or (mode != "clip" and truncated):
        raise ValueError("Invalid text truncation marker.")
    if (mode == "rules" and score is not None) or (mode != "rules" and not valid_score(score)):
        raise ValueError("Scores must be finite and in [-1, 1]. Only rules mode accepts null scores.")
    return (None if score is None else float(score), truncated)


def decision_key(profile: str, row: Row, fixtures: dict[str, float] | None) -> str:
    fingerprint = row.get("sample_fingerprint")
    if not is_digest(fingerprint):
        raise ValueError("Cannot cache a decision without a valid sample fingerprint.")
    expected = None if fixtures is None else fixtures[row["sample_id"]]
    return "score:" + digest(json_bytes([profile, fingerprint, expected]))
