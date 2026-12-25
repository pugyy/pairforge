"""Offline, privacy-aware review report and sample-level release comparison."""

import base64
import hashlib
import heapq
import json
from collections import Counter
from html import escape
from importlib.resources import files
from io import BytesIO
from typing import Any

from PIL import Image

from .cache import Row
from .images import display_rgb
from .ingestion import FORMATS, checked_payload
from .pipeline import verify_with_audit
from .reviews import template

REPORT_LIMIT = 200


def _preview(row: Row) -> str:
    with Image.open(BytesIO(checked_payload(row)), formats=FORMATS) as opened:
        with display_rgb(opened) as image:
            image.thumbnail((256, 192), Image.Resampling.LANCZOS)
            buffer = BytesIO()
            # Fresh RGB pixels, without original EXIF, GPS or embedded profiles.
            image.info.clear()
            image.save(buffer, format="JPEG", quality=82, optimize=False)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def html_report(release_id: str, rows: list[Row], totals: Row, config: Row) -> bytes:
    """Build a self-contained report. No external requests or image paths in its data."""
    pending = heapq.nsmallest(
        REPORT_LIMIT,
        (row for row in rows if row["status"] == "review"),
        key=lambda row: (row["score"], row["sample_id"]),
    )
    queue = []
    previews = {}
    for index, row in enumerate(pending):
        item = {
            key: row[key]
            for key in ("sample_id", "sample_fingerprint", "caption", "score", "source", "reason")
        }
        if index < config["review_previews"]:
            pixel = row["pixel_sha256"]
            if pixel not in previews:
                previews[pixel] = _preview(row)
            item["preview"] = pixel
        queue.append(item)
    # Keep the interactive view bounded. Machine-readable sidecars remain complete.
    sources = heapq.nsmallest(
        REPORT_LIMIT,
        totals["sources"],
        key=lambda item: (-(item["accepted"] + item["review"] + item["rejected"]), item["source"] or ""),
    )
    data = {
        "id": release_id,
        "version": config["engine_version"],
        "threshold": config.get("threshold"),
        "scorer": config["scorer"],
        "queue": queue,
        "previews": previews,
        "quality": {**totals, "sources": sources, "source_count": len(totals["sources"])},
    }
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"), sort_keys=True)
    payload = payload.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    page = files("pairforge").joinpath("report.html").read_text(encoding="utf-8")
    script = page.split("<script>", 1)[1].split("</script>", 1)[0]
    integrity = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    page = page.replace("__INTEGRITY__", integrity)
    page = page.replace("__SUMMARY__", escape(totals["evaluation_readiness"]["summary"]))
    # Insert untrusted data last, exactly once. Client-side strings use textContent.
    return page.replace("__RELEASE_JSON__", payload, 1).encode("utf-8")


def diff_releases(before, after):
    def priority(row):
        return (row["status"] == "accepted", row["status"] == "review", bool(row.get("sample_fingerprint")))

    def by_sample(rows):
        result: dict[str, dict[str, Any]] = {}
        for row in rows:
            key = row["sample_id"]
            if key and (key not in result or priority(row) > priority(result[key])):
                result[key] = row
        return result

    old_info, old_rows = verify_with_audit(before)
    new_info, new_rows = verify_with_audit(after)
    left, right = by_sample(old_rows), by_sample(new_rows)
    fields = (
        "status",
        "reason",
        "caption",
        "split",
        "score",
        "image_sha256",
        "image_group_id",
        "source",
        "source_image_id",
        "image_path",
        "group_id",
        "review_action",
        "review_note",
        "visual_family_id",
        "protected_match",
        "text_truncated",
    )
    changes = []
    for key in sorted(left.keys() & right.keys()):
        delta = {
            field: [left[key].get(field), right[key].get(field)]
            for field in fields
            if left[key].get(field) != right[key].get(field)
        }
        if delta:
            changes.append({"sample_id": key, "changes": delta})
    transitions = Counter(
        " → ".join(item["changes"]["status"]) for item in changes if "status" in item["changes"]
    )
    # Include renamed samples and re-encoded images, even when IDs do not overlap.
    holdouts: dict[tuple[str, str], str] = {}
    for key in sorted(left):
        row = left[key]
        if row["status"] == "accepted" and row.get("split") in ("validation", "test"):
            for field in ("pixel_sha256", "image_sha256", "group_id"):
                if row.get(field):
                    holdouts.setdefault((field, row[field]), key)
    overlaps = []
    moved = []
    for key in sorted(right):
        row = right[key]
        if row["status"] != "accepted" or row.get("split") != "train":
            continue
        if (
            key in left
            and left[key]["status"] == "accepted"
            and left[key].get("split") in ("validation", "test")
        ):
            moved.append(key)
        for field in ("pixel_sha256", "image_sha256", "group_id"):
            previous = holdouts.get((field, row.get(field)))
            if previous:
                overlaps.append({"sample_id": key, "prior_sample_id": previous, "matched_by": field})
                break
    return {
        "holdout_to_train": moved,
        "holdout_overlap": overlaps,
        "before": old_info["release_id"],
        "after": new_info["release_id"],
        "audit_row_count": {"before": old_info["audit_rows"], "after": new_info["audit_rows"]},
        "added": sorted(right.keys() - left.keys()),
        "removed": sorted(left.keys() - right.keys()),
        "changed_count": len(changes),
        "status_transitions": dict(transitions),
        "changed": changes,
    }


def export_review_release(release, sample_ids):
    _, rows = verify_with_audit(release)
    eligible = {row["sample_id"]: row for row in rows if row["status"] in ("accepted", "review")}
    selected = set(sample_ids) if sample_ids else eligible.keys()
    if selected - eligible.keys():
        raise ValueError(f"Samples not available for review: {sorted(selected - eligible.keys())}")
    selected_rows = [row for sample_id, row in eligible.items() if sample_id in selected]
    if any(not row.get("sample_fingerprint") for row in selected_rows):
        raise ValueError("This release does not include sample fingerprints required for review export.")
    return template(selected_rows)
