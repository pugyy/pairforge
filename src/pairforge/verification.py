"""Release verification. Recompute membership, filtering, lineage and quality from disk."""

import hashlib
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .cache import Row
from .common import (
    SAMPLE_ID,
    SHA256_HEX,
    audit_lines,
    digest,
    digest_file,
    is_digest,
    json_bytes,
    parse_json,
    read_json,
    valid_score,
)
from .evaluation import EVALUATION_RULE, evaluation_readiness, visual_families
from .images import (
    LEGACY_VISUAL_SPLIT_RULE,
    PIXEL_GUARD_SPLIT_RULE,
    SPLIT_RULE,
    SPLITS,
    ImageSignature,
    place_groups,
    select_split,
    visual_neighbors,
)
from .ingestion import (
    MAX_CONFIGURED_IMAGE_BYTES,
    MAX_CONFIGURED_IMAGE_PIXELS,
    inspect_image,
    pair_key,
    sample_fingerprint,
)
from .isolation import (
    FAMILY_RULE,
    PROTECTION_RULE,
    Reference,
    family_plan,
    protected_matches,
)
from .quality import isolation_quality, quality_report
from .reviews import template_lines
from .storage import (
    FORMAT,
    IMAGE_DIMENSION_FIELDS,
    LEGACY_ENGINE_VERSION,
    PARQUET_DIMENSIONS_FORMAT,
    TABLE_SCHEMA,
    Parts,
    file_batches,
    layout,
    parts_for,
    release_files,
)


def read_audit(release: Path, config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Read release audit rows while preserving nullable fields and legacy formats."""
    config = config or {}
    split_rule = config.get("split_rule")
    has_pixel_guard = split_rule in (SPLIT_RULE, PIXEL_GUARD_SPLIT_RULE)
    has_family_readiness = config.get("evaluation_rule") == EVALUATION_RULE
    has_parquet_dimensions = config.get("parquet_dimensions") == PARQUET_DIMENSIONS_FORMAT
    required_sample_fields: tuple[str, ...] = (
        "source",
        "source_image_id",
        "image_path",
        "caption",
        "image_sha256",
    )
    if config.get("engine_version") != LEGACY_ENGINE_VERSION:
        required_sample_fields += ("sample_fingerprint",)
    rows = []
    with (release / "audit.jsonl").open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            location = f"Invalid audit record at line {line_number}"
            try:
                row = parse_json(line)
            except ValueError as exc:
                raise ValueError(f"{location}: expected valid JSON.") from exc
            if not isinstance(row, dict) or row.get("status") not in ("accepted", "review", "rejected"):
                raise ValueError(f"{location}: expected an object with a valid status.")
            if "sample_id" not in row or (
                row["sample_id"] is not None and not isinstance(row["sample_id"], str)
            ):
                raise ValueError(f"{location}: sample_id must be a string or null.")
            if "split" not in row or (row["split"] is not None and row["split"] not in SPLITS):
                raise ValueError(f"{location}: invalid split.")
            if row["status"] != "rejected" and (not row["sample_id"] or row["split"] is None):
                raise ValueError(f"{location}: accepted and review rows require a sample_id and split.")
            if not isinstance(row.get("reason"), str):
                raise ValueError(f"{location}: reason must be a string.")
            for field in (
                "source",
                "source_image_id",
                "image_path",
                "caption",
                "image_sha256",
                "pixel_sha256",
                "image_group_id",
                "sample_fingerprint",
            ):
                if row.get(field) is not None and not isinstance(row[field], str):
                    raise ValueError(f"{location}: {field} must be a string or null.")
            image_hash = row.get("image_sha256")
            if image_hash is not None and not SHA256_HEX.fullmatch(image_hash):
                raise ValueError(f"{location}: image_sha256 must be a lowercase SHA-256 hex digest.")
            width, height = row.get("image_width"), row.get("image_height")
            if (
                (has_parquet_dimensions and row["status"] == "accepted")
                or width is not None
                or height is not None
            ):
                if type(width) is not int or type(height) is not int or min(width, height) < 1:
                    raise ValueError(f"{location}: image dimensions must be positive integers.")
            if row["status"] != "rejected":
                for field in required_sample_fields:
                    if not row.get(field):
                        raise ValueError(f"{location}: {field} is required.")
            score = row.get("score")
            if "score" not in row or (
                score is not None and (type(score) not in (int, float) or not -1 <= score <= 1)
            ):
                raise ValueError(f"{location}: score must be null or a number in [-1, 1].")
            required_neighbors = set()
            if has_pixel_guard and (row["status"] == "accepted" or row.get("image_group_id") is not None):
                required_neighbors.add("related_pixel_sha256")
            if has_family_readiness and (
                row["status"] == "accepted" or row.get("image_group_id") is not None
            ):
                if not row.get("image_group_id"):
                    raise ValueError(f"{location}: image_group_id is required.")
                required_neighbors.add("related_image_group_ids")
            for field in ("related_pixel_sha256", "related_image_group_ids"):
                if field in row or field in required_neighbors:
                    neighbors = row.get(field)
                    if not isinstance(neighbors, list) or not all(
                        isinstance(item, str) for item in neighbors
                    ):
                        raise ValueError(f"{location}: {field} must be a list of strings.")
            if split_rule == SPLIT_RULE and (
                row.get("image_group_id") is not None
                or row["status"] == "accepted"
                or "isolation_eligible" in row
                or "initially_blocked" in row
            ):
                if row.get("proposed_split") not in SPLITS:
                    raise ValueError(f"{location}: invalid proposed_split.")
                if any(
                    type(row.get(field)) is not bool for field in ("initially_blocked", "isolation_eligible")
                ):
                    raise ValueError(f"{location}: expected boolean isolation flags.")
            rows.append(row)
    return rows


def _check_config(config: Row) -> None:
    for key in ("audit_sha256", "input_manifest_sha256", "image_snapshot_sha256", "score_cache_id"):
        if not is_digest(config.get(key)):
            raise ValueError(f"Invalid release configuration: {key}.")
    if config.get("split_rule") != SPLIT_RULE or config.get("evaluation_rule") != EVALUATION_RULE:
        raise ValueError("Unknown split or evaluation rule.")
    strategy = config.get("split_strategy")
    if strategy not in ("adaptive", "family") or (
        strategy == "family" and config.get("family_rule") != FAMILY_RULE
    ):
        raise ValueError("Unknown allocation strategy.")
    if config.get("parquet_dimensions") != PARQUET_DIMENSIONS_FORMAT:
        raise ValueError("Unknown Parquet dimensions format.")
    for key, maximum in (
        ("max_image_pixels", MAX_CONFIGURED_IMAGE_PIXELS),
        ("max_image_bytes", MAX_CONFIGURED_IMAGE_BYTES),
        ("part_bytes", 1 << 50),
        ("shard_size", 1_000_000),
    ):
        if type(config.get(key)) is not int or not 1 <= config[key] <= maximum:
            raise ValueError(f"Invalid {key} in release configuration.")
    rate = config.get("max_isolation_rate")
    if not isinstance(rate, (int, float)) or isinstance(rate, bool) or not 0 <= rate <= 1:
        raise ValueError("Invalid isolation budget.")
    scorer = config.get("scorer")
    if scorer not in ("rules", "fixture", "clip") or (
        config.get("threshold") is not None if scorer == "rules" else not valid_score(config.get("threshold"))
    ):
        raise ValueError("Invalid scorer configuration.")
    if type(config.get("review_previews")) is not int or not 0 <= config["review_previews"] <= 200:
        raise ValueError("Invalid review preview count.")
    protection = config.get("protection")
    if protection is not None:
        if not isinstance(protection, dict):
            raise ValueError("Invalid protection metadata.")
        splits = protection.get("splits")
        if (
            protection.get("rule") != PROTECTION_RULE
            or not isinstance(splits, list)
            or not splits
            or splits != [name for name in SPLITS if name in splits]
            or not all(is_digest(protection.get(key)) for key in ("release_id", "manifest_sha256"))
            or not all(
                type(protection.get(key)) is int and protection[key] > 0 for key in ("rows", "unique_pixels")
            )
        ):
            raise ValueError("Invalid protected release or split list.")


def _manifest(release: Path, expected: str | None) -> tuple[Row, str, Parts]:
    path = release / "manifest.json"
    if not path.is_file() or path.is_symlink():
        raise ValueError("Missing or linked release manifest.")
    payload = path.read_bytes()
    checksum = digest(payload)
    if expected is not None and (not isinstance(expected, str) or checksum != expected.lower()):
        raise ValueError("Manifest hash does not match the independently provided value.")
    manifest = parse_json(payload)
    if (
        not isinstance(manifest, dict)
        or not isinstance(manifest.get("config"), dict)
        or not isinstance(manifest["config"].get("engine_version"), str)
        or not isinstance(manifest.get("sha256"), dict)
    ):
        raise ValueError("Invalid release manifest. Expected configuration and file checksums.")
    config = manifest["config"]
    if manifest.get("release_id") != digest(json_bytes(config)):
        raise ValueError("Release configuration does not match its ID.")
    parts = layout(manifest)
    if config.get("format") == FORMAT:
        _check_config(config)
    expected_files = release_files(manifest, parts)
    if set(manifest["sha256"]) != expected_files:
        raise ValueError("Release contains a missing or unexpected manifest entry.")
    if any(f.name not in expected_files for f in release.glob("*.parquet")):
        raise ValueError("Release contains an unlisted Parquet file.")
    for name, value in manifest["sha256"].items():
        file = release / name
        if not is_digest(value) or file.is_symlink() or not file.is_file() or digest_file(file) != value:
            raise ValueError(f"File failed checksum verification: {name}")
    return manifest, checksum, parts


def _check_filter(row: Row, config: Row, line: int) -> None:
    location = f"Invalid audit record at line {line}"
    action = row.get("review_action")
    correction = action == "correct"
    score = row.get("original_score") if correction else row["score"]
    if score is not None if config["scorer"] == "rules" else not valid_score(score):
        raise ValueError(f"{location}: score does not match the configured scorer.")
    truncated = row.get("original_text_truncated" if correction else "text_truncated", False)
    if type(truncated) is not bool or (truncated and config["scorer"] != "clip"):
        raise ValueError(f"{location}: invalid truncation flag.")
    if correction and (not row.get("original_caption") or row["score"] is not None):
        raise ValueError(f"{location}: corrected text cannot carry its previous score.")
    if row.get("cross_split_blocked_by") is not None:
        if action or config["split_strategy"] != "adaptive":
            raise ValueError(f"{location}: invalid review of a blocked row.")
        expected = ("rejected", "cross_split_near_duplicate")
    elif action:
        if action not in ("keep", "reject", "correct") or not isinstance(row.get("review_note"), str):
            raise ValueError(f"{location}: invalid human review.")
        if action == "reject":
            expected = ("rejected", "human_rejected")
        elif correction and row["duplicate_of"]:
            expected = ("rejected", "duplicate_after_review")
        else:
            expected = ("accepted", f"human_{action}")
    elif truncated:
        expected = ("review", "clip_text_truncated")
    elif score is not None and score < config["threshold"]:
        expected = ("review", "low_image_text_similarity")
    else:
        expected = ("accepted", "passed")
    if (row["status"], row["reason"]) != expected:
        raise ValueError(f"{location}: status or reason disagrees with filtering and review.")


def _check_lineage(rows: list[Row], config: Row) -> None:
    families = visual_families(rows)
    seen: set[str] = set()
    pairs: dict[tuple[str, str], str] = {}
    accepted_pairs: dict[tuple[str, str], str] = {}
    reviews = {}
    direct: dict[str, list[str]] = {}
    pixels: dict[str, str] = {}
    edges: dict[str, list[str]] = {}
    splits: dict[str, str] = {}
    for line, row in enumerate(rows, start=1):
        location = f"Invalid audit record at line {line}"
        if type(row.get("line")) is not int or row["line"] != line or "duplicate_of" not in row:
            raise ValueError(f"{location}: missing or inconsistent input line.")
        group = row.get("image_group_id")
        pixel = row.get("pixel_sha256")
        if group is None:
            if (
                pixel
                or row["status"] != "rejected"
                or row.get("isolation_eligible")
                or row.get("review_action")
            ):
                raise ValueError(f"{location}: missing image group.")
            continue
        if not is_digest(pixel) or not is_digest(group) or row["split"] not in SPLITS:
            raise ValueError(f"{location}: invalid visual identity.")
        declared = row.get("group_id")
        if declared is not None and (
            not isinstance(declared, str) or not declared or config["split_strategy"] != "family"
        ):
            raise ValueError(f"{location}: invalid group_id.")
        if row.get("visual_family_id") != families[group] or row["proposed_split"] != select_split(group):
            raise ValueError(f"{location}: invalid family or proposed split.")
        if (
            type(row.get("image_bytes")) is not int
            or not 0 < row["image_bytes"] <= config["max_image_bytes"]
            or not row.get("image_width")
            or not row.get("image_height")
            or row["image_width"] * row["image_height"] > config["max_image_pixels"]
        ):
            raise ValueError(f"{location}: image exceeds the configured limits.")
        if not all(
            row.get(key)
            for key in ("source", "source_image_id", "image_path", "image_sha256", "caption", "sample_id")
        ) or not SAMPLE_ID.fullmatch(row["sample_id"]):
            raise ValueError(f"{location}: incomplete image record.")
        if row["sample_id"] in seen or row.get("sample_fingerprint") != sample_fingerprint(row):
            raise ValueError(f"{location}: invalid or duplicate sample fingerprint.")
        seen.add(row["sample_id"])
        if (
            pixels.setdefault(pixel, group) != group
            or splits.setdefault(group, row["split"]) != row["split"]
            or direct.setdefault(pixel, row["related_pixel_sha256"]) != row["related_pixel_sha256"]
            or edges.setdefault(group, row["related_image_group_ids"]) != row["related_image_group_ids"]
        ):
            raise ValueError(f"{location}: inconsistent visual assignments.")
        original = {**row, "caption": row.get("original_caption", row["caption"])}
        canonical = pairs.setdefault(pair_key(original), row["sample_id"])
        match = row.get("protected_match")
        if match is not None:
            reference = config.get("protection")
            if (
                not reference
                or not isinstance(match, dict)
                or match.get("kind") not in ("near", "pixel", "group", "family")
                or match.get("reference_split") not in reference["splits"]
                or not is_digest(match.get("reference_pixel_sha256"))
                or type(match.get("distance")) is not int
                or match["distance"] < 0
                or (match["kind"] == "pixel") != (match["reference_pixel_sha256"] == pixel)
            ):
                raise ValueError(f"{location}: invalid protected match.")
        if row.get("isolation_eligible"):
            if canonical != row["sample_id"] or match is not None:
                raise ValueError(f"{location}: duplicate or protected record passed the eligibility filter.")
            _check_filter(row, config, line)
        else:
            if row["status"] != "rejected" or row["score"] is not None or row.get("review_action"):
                raise ValueError(f"{location}: ineligible record entered scoring or review.")
            if canonical != row["sample_id"]:
                if row["reason"] != "duplicate_image_caption" or row["duplicate_of"] != canonical:
                    raise ValueError(f"{location}: incorrect duplicate reference.")
            elif match is None or row["reason"] != "protected_" + match["kind"]:
                raise ValueError(f"{location}: unexplained exclusion.")
        if action := row.get("review_action"):
            reviews[row["sample_id"]] = (
                row["sample_fingerprint"],
                action,
                row["caption"] if action == "correct" else "",
                row["review_note"],
            )
        if row["status"] == "accepted":
            key = pair_key(row)
            if key in accepted_pairs:
                raise ValueError(f"{location}: duplicate accepted pair.")
            accepted_pairs[key] = row["sample_id"]

    if (digest(json_bytes(reviews)) if reviews else None) != config.get("reviews_sha256"):
        raise ValueError("Review decisions do not match the release configuration.")
    memberships: dict[str, set[str]] = defaultdict(set)
    for pixel, group in pixels.items():
        memberships[group].add(pixel)
    if any(group != min(items) for group, items in memberships.items()):
        raise ValueError("Compact group ID does not match its member pixels.")
    links = {key: set(value) for key, value in direct.items()}
    related: dict[str, set[str]] = {group: set() for group in edges}
    for pixel, neighbors in direct.items():
        if neighbors != sorted(links[pixel]):
            raise ValueError("Invalid visual neighbor list.")
        for other in neighbors:
            if other not in pixels or pixels[other] == pixels[pixel] or pixel not in links[other]:
                raise ValueError("Visual neighbor relations must be reciprocal across compact groups.")
            related[pixels[pixel]].add(pixels[other])
    if any(edges[group] != sorted(neighbors) for group, neighbors in related.items()):
        raise ValueError("Compact group neighbors disagree with the pixel graph.")
    family = config["split_strategy"] == "family"
    weights = Counter(row["pixel_sha256"] for row in rows if row.get("isolation_eligible"))
    replay = place_groups(
        pixels, related, memberships, links, dict(weights), 1.0 if family else config["max_isolation_rate"]
    )
    if not family and splits != replay.splits:
        raise ValueError("Adaptive split assignment does not match the audit graph.")
    plan = family_plan(rows) if family else {}
    for row in rows:
        pixel = row.get("pixel_sha256")
        if not pixel:
            continue
        if row["initially_blocked"] != (pixel in replay.initially_blocked):
            raise ValueError("Initial conflict flags disagree with the audit graph.")
        if row.get("cross_split_blocked_by") != (None if family else replay.blocked_by.get(pixel)):
            raise ValueError("Visual isolation does not match the audit graph.")
        if plan and row["split"] != plan[row["visual_family_id"]]:
            raise ValueError("Family allocation disagrees with the accepted sample counts.")
        if row["reason"] == "duplicate_after_review" and row["duplicate_of"] != accepted_pairs.get(
            pair_key(row)
        ):
            raise ValueError("Corrected duplicate disagrees with the canonical pair.")
        blocker = row.get("cross_split_blocked_by")
        if blocker is not None and (blocker not in direct[pixel] or splits[pixels[blocker]] == row["split"]):
            raise ValueError("Incorrect visual isolation witness.")


def _check_sidecars(rows: list[Row], manifest: Row, quality: Row) -> None:
    config = manifest["config"]
    checksums = manifest["sha256"]
    if checksums["audit.jsonl"] != config["audit_sha256"]:
        raise ValueError("Audit content does not match the release identity.")
    _check_lineage(rows, config)
    review = [row for row in rows if row["status"] == "review"]
    for name, chunks in (
        ("review.jsonl", audit_lines(review)),
        ("review-template.csv", template_lines(review)),
    ):
        h = hashlib.sha256()
        for chunk in chunks:
            h.update(chunk)
        if checksums[name] != h.hexdigest():
            raise ValueError(f"Review queue does not match the audit: {name}")
    if json_bytes(quality_report(rows, config)) != json_bytes(quality):
        raise ValueError("Quality report does not match the audit.")
    if parts_for(rows, config["part_bytes"]) != manifest["parts"]:
        raise ValueError("Parquet partition plan does not match the audit.")


def _check_parquet(
    release: Path,
    parts: Parts,
    config: Row,
    accepted: list[Row],
    *,
    deep: bool,
    reference: Reference | None,
) -> int:
    expected = {row["sample_id"]: row for row in accepted}
    if len(expected) != len(accepted):
        raise ValueError("Duplicate accepted sample ID in audit.")
    split_rule = config.get("split_rule")
    modern = config.get("format") == FORMAT
    visual = split_rule in (SPLIT_RULE, LEGACY_VISUAL_SPLIT_RULE, PIXEL_GUARD_SPLIT_RULE)
    columns = ["sample_id", "source", "source_image_id", "image_sha256", "caption", "score"]
    if "parquet_dimensions" in config:
        if config["parquet_dimensions"] != PARQUET_DIMENSIONS_FORMAT:
            raise ValueError("Unknown Parquet dimensions format.")
        columns += IMAGE_DIMENSION_FIELDS
    grouping = ["image_sha256"]
    if visual:
        grouping += ["pixel_sha256", "image_group_id"]
        columns += ["pixel_sha256", "image_group_id"]
    if modern:
        columns = [name for name in TABLE_SCHEMA.names if name != "image"]
    seen: set[str] = set()
    placements: dict[tuple[str, str], str] = {}
    signatures: dict[str, ImageSignature] = {}
    by_content: dict[str, ImageSignature] = {}
    actual_splits: dict[str, str] = {}
    for split in SPLITS:
        for part in parts[split]:
            count = used = 0
            for batch in file_batches(
                release / part["file"], columns=[*columns, "image"], strict_schema=modern
            ):
                for row in batch.to_pylist():
                    key = row["sample_id"]
                    if (
                        not isinstance(key, str)
                        or key in seen
                        or key not in expected
                        or expected[key]["split"] != split
                    ):
                        raise ValueError(f"Unexpected or duplicate published sample: {key} in {split}")
                    sample = expected[key]
                    image = row.pop("image")
                    if not isinstance(image, bytes) or digest(image) != row["image_sha256"]:
                        raise ValueError(f"Image payload digest mismatch: {key}")
                    count += 1
                    used += len(image)
                    if modern and sample.get("image_bytes") != len(image):
                        raise ValueError(f"Image byte count mismatch: {key}")
                    for field in columns:
                        if row[field] != sample.get(field):
                            raise ValueError(f"Parquet and audit disagree: {key}, field {field}")
                    for field in grouping:
                        group = row[field]
                        if not is_digest(group):
                            raise ValueError(f"Invalid {field}: {key}")
                        if placements.setdefault((field, group), split) != split:
                            raise ValueError(f"{field} crosses dataset splits: {group}")
                    if visual:
                        proposed = sample["proposed_split"] if split_rule == SPLIT_RULE else split
                        if select_split(row["image_group_id"]) != proposed:
                            raise ValueError(f"Visual group has an incorrect proposed split: {key}")
                    if deep:
                        sha = row["image_sha256"]
                        if sha not in by_content:
                            item = inspect_image(image, MAX_CONFIGURED_IMAGE_PIXELS)
                            if not item.feature:
                                raise ValueError(f"Published image failed decoding: {key}, {item.error}")
                            by_content[sha] = item.feature
                        feature = by_content[sha]
                        if visual and feature.pixels != row["pixel_sha256"]:
                            raise ValueError(f"Decoded pixel digest mismatch: {key}")
                        if modern and (feature.width, feature.height) != (
                            row["image_width"],
                            row["image_height"],
                        ):
                            raise ValueError(f"Decoded dimensions mismatch: {key}")
                        if actual_splits.setdefault(feature.pixels, split) != split:
                            raise ValueError(f"Decoded pixels cross dataset splits: {key}")
                        signatures[feature.pixels] = feature
                    seen.add(key)
            if modern and (count != part["rows"] or used != part["image_bytes"]):
                raise ValueError(f"Parquet part counts disagree: {part['file']}")
    if expected.keys() != seen:
        raise ValueError("Published sample membership does not match the audit.")
    if split_rule in (SPLIT_RULE, PIXEL_GUARD_SPLIT_RULE):
        for sample in accepted:
            for other in sample["related_pixel_sha256"]:
                neighbor = placements.get(("pixel_sha256", other))
                if neighbor is not None and neighbor != sample["split"]:
                    raise ValueError(f"Published visual neighbors cross splits: {sample['sample_id']}")
    if deep:
        graph = visual_neighbors(signatures if reference is None else {**signatures, **reference.signatures})
        for pixel, split in actual_splits.items():
            if any(actual_splits.get(n, split) != split for n in graph[pixel]):
                raise ValueError(f"Decoded near-duplicates cross splits: {pixel}")
        if reference is not None:
            matches = protected_matches(accepted, graph, reference)
            if any(pixel in matches for pixel in actual_splits):
                raise ValueError("Published data overlaps the protected reference.")
    return len(by_content)


def verify_files(
    release: Path,
    expected_manifest_sha256: str | None,
    reader: Callable[[Path, Row], list[Row]],
    *,
    deep: bool = False,
    reference: Reference | None = None,
) -> tuple[Row, list[Row]]:
    manifest, checksum, parts = _manifest(release, expected_manifest_sha256)
    config = manifest["config"]
    if reference is not None and config.get("protection") != reference.config:
        raise ValueError("The supplied reference does not match the pinned protection configuration.")
    rows = reader(release, config)
    accepted = [row for row in rows if row["status"] == "accepted"]
    decoded = _check_parquet(release, parts, config, accepted, deep=deep, reference=reference)
    quality = read_json(release / "quality.json")
    if not isinstance(quality, dict):
        raise ValueError("Release quality report must be an object.")
    if config.get("split_rule") == SPLIT_RULE:
        isolation = isolation_quality(rows)
        if (
            quality.get("split_isolation") != isolation
            or not valid_score(config.get("max_isolation_rate"))
            or isolation["rate"] > config["max_isolation_rate"]
        ):
            raise ValueError("Release isolation does not match the audit or configured budget.")
    info: Row = {
        "release_id": manifest["release_id"],
        "audit_rows": len(rows),
        "published_rows": len(accepted),
        "manifest_sha256": checksum,
        "verified": True,
        "parquet_files": sum(map(len, parts.values())),
    }
    if config.get("evaluation_rule") == EVALUATION_RULE:
        readiness = evaluation_readiness(rows)
        if quality.get("evaluation_readiness") != readiness:
            raise ValueError("Evaluation readiness does not match the audit.")
        info["evaluation_status"] = readiness["status"]
    if config.get("format") == FORMAT:
        _check_sidecars(rows, manifest, quality)
    if deep:
        info.update(decoded_images=decoded, deep_verified=True)
    if reference is not None:
        info["protected_release_verified"] = reference.config["release_id"]
    return info, rows
