"""Portable human review decisions bound to the original sample and caption."""

import csv
from collections.abc import Iterable
from io import StringIO

from .cache import Row
from .common import MAX_CAPTION_CHARS, MAX_FIELD_CHARS, SAMPLE_ID, valid_text
from .ingestion import pair_key

FIELDS = ("sample_id", "sample_fingerprint", "action", "replacement_caption", "note")
CONTEXT = ("image_path", "caption", "score", "reason", "status")
Decisions = dict[str, tuple[str, str, str, str]]


def spreadsheet_text(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@", "＝", "＋", "－", "＠")):
        return "'" + value
    return value


def template_lines(rows: Iterable[Row]) -> Iterable[bytes]:
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=(*FIELDS, *CONTEXT), lineterminator="\r\n")
    writer.writeheader()
    yield stream.getvalue().encode("utf-8-sig")
    for row in rows:
        stream.seek(0)
        stream.truncate()
        writer.writerow({key: spreadsheet_text(row.get(key)) for key in (*FIELDS[:2], *CONTEXT)})
        yield stream.getvalue().encode("utf-8")


def template(rows: Iterable[Row]) -> bytes:
    return b"".join(template_lines(rows))


def read_decisions(payload: bytes) -> Decisions:
    decisions: Decisions = {}
    reader = csv.DictReader(StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
    try:
        header = reader.fieldnames
        if not header or not set(FIELDS).issubset(header) or len(set(header)) != len(header):
            raise ValueError("Use the release's review-template.csv with unique column names.")
        for row in reader:
            if None in row or any(row.get(field) is None for field in FIELDS):
                raise ValueError(f"Malformed review row at CSV line {reader.line_num}.")
            action = row["action"].strip().lower()
            if not action:
                if row["replacement_caption"].strip():
                    raise ValueError(f"Missing review action at CSV line {reader.line_num}.")
                continue
            sample_id = row["sample_id"].strip()
            fingerprint = row["sample_fingerprint"].strip()
            caption, note = row["replacement_caption"].strip(), row["note"].strip()
            if row.get("text_encoding") == "pairforge-quoted/v1":
                if caption.startswith("'"):
                    caption = caption[1:]
                if note.startswith("'"):
                    note = note[1:]
            if not SAMPLE_ID.fullmatch(sample_id) or not fingerprint or sample_id in decisions:
                raise ValueError("Each completed review needs a distinct sample ID and fingerprint.")
            if action not in ("keep", "reject", "correct") or (action == "correct") != bool(caption):
                raise ValueError(f"{sample_id}: use keep/reject or correct with a replacement caption.")
            if (
                not valid_text(caption)
                or not valid_text(note)
                or len(caption) > MAX_CAPTION_CHARS
                or len(note) > MAX_FIELD_CHARS
            ):
                raise ValueError(f"{sample_id}: invalid or oversized review text.")
            decisions[sample_id] = (fingerprint, action, caption, note)
    except csv.Error as exc:
        raise ValueError(f"Invalid review CSV at line {reader.line_num}: {exc}") from exc
    return decisions


def apply_decisions(rows: list[Row], decisions: Decisions) -> None:
    if not decisions:
        return
    eligible = {row["sample_id"]: row for row in rows if row["status"] in ("review", "accepted")}
    for sample_id, (fingerprint, action, caption, note) in decisions.items():
        row = eligible.get(sample_id)
        if row is None or row["sample_fingerprint"] != fingerprint:
            raise ValueError(f"Review is stale or sample is ineligible: {sample_id}")
        row.update(review_action=action, review_note=note)
        if action == "reject":
            row.update(status="rejected", reason="human_rejected")
        else:
            row.update(status="accepted", reason=f"human_{action}")
            if action == "correct":
                # A score for the old text is never a score for its replacement.
                row.update(
                    original_caption=row["caption"], original_score=row["score"], score=None, caption=caption
                )
                if row.pop("text_truncated", False):
                    row["original_text_truncated"] = True


def deduplicate_corrections(rows: list[Row]) -> None:
    originals = {
        pair_key(row): row["sample_id"]
        for row in rows
        if row["status"] == "accepted" and row.get("review_action") != "correct"
    }
    for row in rows:
        if row["status"] != "accepted" or row.get("review_action") != "correct":
            continue
        existing = originals.setdefault(pair_key(row), row["sample_id"])
        if existing != row["sample_id"]:
            row.update(status="rejected", reason="duplicate_after_review", duplicate_of=existing)
