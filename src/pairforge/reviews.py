"""Portable human review decisions bound to a sample and its input content."""
import csv
from io import StringIO

FIELDS = ("sample_id", "sample_fingerprint", "action", "replacement_caption", "note")
CONTEXT = ("image_path", "caption", "score", "reason", "status")


def spreadsheet_text(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def template(rows):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=(*FIELDS, *CONTEXT), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: spreadsheet_text(row.get(key)) for key in (*FIELDS[:2], *CONTEXT)})
    return stream.getvalue().encode("utf-8-sig")


def read_decisions(payload):
    decisions = {}
    reader = csv.DictReader(StringIO(payload.decode("utf-8-sig"), newline=""))
    if not reader.fieldnames or not set(FIELDS).issubset(reader.fieldnames):
        raise ValueError("Use the release's review-template.csv to create review decisions.")
    for row in reader:
        action = (row["action"] or "").strip().lower()
        if not action:
            continue
        sample_id = (row["sample_id"] or "").strip()
        fingerprint = (row["sample_fingerprint"] or "").strip()
        caption = (row["replacement_caption"] or "").strip()
        if not sample_id or not fingerprint or sample_id in decisions:
            raise ValueError("Each completed review needs a distinct sample ID and fingerprint.")
        if action not in ("keep", "reject", "correct") or (action == "correct") != bool(caption):
            raise ValueError(f"{sample_id}: use keep/reject or correct with a replacement caption.")
        decisions[sample_id] = (fingerprint, action, caption, (row["note"] or "").strip())
    return decisions


def apply_decisions(rows, decisions):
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
                row["original_caption"] = row["caption"]
                row["caption"] = caption
