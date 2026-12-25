"""Detect visual neighbors, form compact groups, and guard data splits."""

import hashlib
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps

LEGACY_VISUAL_SPLIT_RULE = "pixel-sha256+dhash64-h4+rgb-thumb-mae10+aspect5pct/80-10-10/v1"
PIXEL_GUARD_SPLIT_RULE = "pixel-sha256+dhash64-h4+rgb-mae5-local24n8+complete-pixelguard/80-10-10/v2"
SPLIT_RULE = "pixel-sha256+dhash-color-index+compact-adaptive-family/80-10-10/v3"
DEFAULT_MAX_ISOLATION_RATE = 0.10
SPLITS = ("train", "validation", "test")
DISTANCE = 4
COLOR_L1_LIMIT = 5 * 16 * 16 * 3
LOCAL_DELTA = 24
LOCAL_LIMIT = 8
CENTER_RANK = 32
BANDS = (13, 13, 13, 13, 12)


@dataclass(frozen=True)
class ImageSignature:
    pixels: str
    difference_hash: int
    thumbnail: bytes
    width: int
    height: int


@dataclass(frozen=True)
class VisualGrouping:
    groups: dict[str, str]
    neighbors: dict[str, set[str]]
    direct_neighbors: dict[str, set[str]]
    blocked_by: dict[str, str]
    splits: dict[str, str]
    initially_blocked: set[str]


def display_rgb(image: Image.Image) -> Image.Image:
    """Return an independent, EXIF-oriented RGB frame on a white background."""
    image.load()
    oriented = ImageOps.exif_transpose(image) if image.getexif().get(274, 1) != 1 else image
    try:
        if "A" not in oriented.getbands() and "transparency" not in oriented.info:
            return oriented.convert("RGB")
        with oriented.convert("RGBA") as rgba:
            background = Image.new("RGB", rgba.size, "white")
            background.paste(rgba, mask=rgba.getchannel("A"))
            return background
    finally:
        if oriented is not image:
            oriented.close()


def signature(image: Image.Image) -> ImageSignature:
    # Hash rows in stripes. Avoid a full RGBA copy plus its full byte string
    # for common opaque RGB photographs. Orientation is part of display identity.
    image.load()
    oriented = ImageOps.exif_transpose(image) if image.getexif().get(274, 1) != 1 else image
    try:
        width, height = oriented.size
        pixel_hash = hashlib.sha256(f"{width}x{height}|RGBA|".encode())
        step = max(1, 262144 // width)
        for top in range(0, height, step):
            with oriented.crop((0, top, width, min(height, top + step))) as stripe:
                with stripe.convert("RGBA") as rgba:
                    pixel_hash.update(rgba.tobytes())
        if oriented.mode == "RGB" and "transparency" not in oriented.info:
            background = oriented
        else:
            background = display_rgb(oriented)
        try:
            thumb = background.resize((16, 16), Image.Resampling.BOX).tobytes()
            with background.convert("L") as gray:
                reduced = gray.resize((9, 8), Image.Resampling.LANCZOS).tobytes()
        finally:
            if background is not oriented:
                background.close()
    finally:
        if oriented is not image:
            oriented.close()
    bits = 0
    for y in range(8):
        for x in range(8):
            offset = y * 9 + x
            bits = (bits << 1) | (reduced[offset] > reduced[offset + 1])
    return ImageSignature(pixel_hash.hexdigest(), bits, thumb, width, height)


def band_keys(value: int) -> Iterator[tuple[int, int]]:
    for index, size in enumerate(BANDS):
        yield index, value & ((1 << size) - 1)
        value >>= size


def near_duplicate(left: ImageSignature, right: ImageSignature) -> bool:
    if (left.difference_hash ^ right.difference_hash).bit_count() > DISTANCE:
        return False
    left_aspect = left.width * right.height
    right_aspect = right.width * left.height
    if abs(left_aspect - right_aspect) * 20 > max(left_aspect, right_aspect):
        return False
    deltas = [abs(a - b) for a, b in zip(left.thumbnail, right.thumbnail, strict=True)]
    if sum(deltas) > COLOR_L1_LIMIT:
        return False
    # A strongly recolored small object can hide behind a mostly white background.
    return sum(max(deltas[i : i + 3]) > LOCAL_DELTA for i in range(0, len(deltas), 3)) <= LOCAL_LIMIT


def sparse_band_neighbors(keys, ordered, bands, neighbors):
    """Small structural buckets are cheaper to compare without array setup."""
    seen = set()
    for bucket in bands.values():
        for offset, index in enumerate(bucket):
            for other in bucket[:offset]:
                pair = other, index
                if pair in seen:
                    continue
                seen.add(pair)
                if near_duplicate(ordered[index], ordered[other]):
                    neighbors[keys[index]].add(keys[other])
                    neighbors[keys[other]].add(keys[index])
    return neighbors


def visual_neighbors(signatures: dict[str, ImageSignature]) -> dict[str, set[str]]:
    """Exact candidate filtering with dHash bands and safe central color ranges."""
    keys = sorted(signatures)
    neighbors: dict[str, set[str]] = {key: set() for key in keys}
    if len(keys) < 2:
        return neighbors
    ordered = [signatures[key] for key in keys]
    signatures_bands = [tuple(band_keys(item.difference_hash)) for item in ordered]
    counts = Counter(band for item in signatures_bands for band in item)
    candidate_bound = sum(count * (count - 1) // 2 for count in counts.values())
    if candidate_bound <= 8 * len(keys):
        small_bands: dict[tuple[int, int], list[int]] = defaultdict(list)
        for index, item_bands in enumerate(signatures_bands):
            for band in item_bands:
                small_bands[band].append(index)
        return sparse_band_neighbors(keys, ordered, small_bands, neighbors)

    raw_thumb = np.frombuffer(b"".join(item.thumbnail for item in ordered), dtype=np.uint8)
    thumb = raw_thumb.reshape(-1, 16, 16, 3).astype(np.int16)
    center = np.sort(thumb[:, 4:12, 4:12, :].reshape(-1, 64, 3), axis=1)
    # A pair with at most eight local violations can shift a channel rank by
    # at most eight places, besides the allowed per-pixel delta of 24.
    median = center[:, CENTER_RANK, :]
    lower = center[:, CENTER_RANK - LOCAL_LIMIT, :] - LOCAL_DELTA
    upper = center[:, CENTER_RANK + LOCAL_LIMIT, :] + LOCAL_DELTA
    order = np.argsort(median, axis=0)
    values = np.take_along_axis(median, order, axis=0)
    lo = np.column_stack([np.searchsorted(values[:, c], lower[:, c]) for c in range(3)])
    hi = np.column_stack([np.searchsorted(values[:, c], upper[:, c], side="right") for c in range(3)])
    color_axis = np.argmin(hi - lo, axis=1)
    hashes = np.array([item.difference_hash for item in ordered], dtype=np.uint64)
    widths = np.array([item.width for item in ordered], dtype=np.int64)
    heights = np.array([item.height for item in ordered], dtype=np.int64)
    # Summing pixels within disjoint blocks yields an L1 lower bound by the
    # triangle inequality. This avoids touching full thumbnails for weak matches.
    blocks = thumb.reshape(-1, 4, 4, 4, 4, 3).sum(axis=(2, 4)).reshape(-1, 48).astype(np.int32)
    bands: dict[tuple[int, int], list[int]] = defaultdict(list)

    for index, item_bands in enumerate(signatures_bands):
        buckets = [bands[band] for band in item_bands]
        axis = int(color_axis[index])
        if hi[index, axis] - lo[index, axis] < sum(map(len, buckets)):
            candidates = order[lo[index, axis] : hi[index, axis], axis]
            candidates = candidates[candidates < index]
        else:
            candidates = np.array(sorted({other for bucket in buckets for other in bucket}), dtype=np.intp)

        if candidates.size:
            eligible = np.all(
                (median[candidates] >= lower[index]) & (median[candidates] <= upper[index]),
                axis=1,
            )
            eligible &= np.bitwise_count(hashes[candidates] ^ hashes[index]) <= DISTANCE
            left, right = widths[index] * heights[candidates], widths[candidates] * heights[index]
            eligible &= np.abs(left - right) * 20 <= np.maximum(left, right)
            candidates = candidates[eligible]

        for start in range(0, candidates.size, 192):
            chunk = candidates[start : start + 192]
            chunk = chunk[np.abs(blocks[chunk] - blocks[index]).sum(axis=1) <= COLOR_L1_LIMIT]
            if not chunk.size:
                continue
            deltas = np.abs(thumb[chunk] - thumb[index])
            valid = (deltas.sum(axis=(1, 2, 3)) <= COLOR_L1_LIMIT) & (
                (deltas.max(axis=3) > LOCAL_DELTA).sum(axis=(1, 2)) <= LOCAL_LIMIT
            )
            for other in chunk[valid].tolist():
                neighbors[keys[index]].add(keys[other])
                neighbors[keys[other]].add(keys[index])
        for bucket in buckets:
            bucket.append(index)
    return neighbors


def group_signatures(
    signatures: dict[str, ImageSignature],
    weights: dict[str, int] | None = None,
    max_isolation_rate: float = DEFAULT_MAX_ISOLATION_RATE,
    *,
    direct: dict[str, set[str]] | None = None,
) -> VisualGrouping:
    """Join only directly compatible groups and apply the shared isolation budget."""
    if not 0 <= max_isolation_rate <= 1:
        raise ValueError("Maximum isolation rate must be in [0, 1].")
    if direct is None:
        direct = visual_neighbors(signatures)
    groups: dict[str, str] = {}
    memberships: dict[str, set[str]] = {}
    for key in sorted(direct):
        choices = sorted(
            {groups[other] for other in direct[key] if other in groups},
            key=lambda group: (-len(memberships[group]), group),
        )
        anchor = next((group for group in choices if memberships[group] <= direct[key]), key)
        groups[key] = anchor
        memberships.setdefault(anchor, set()).add(key)

    neighbors: dict[str, set[str]] = {anchor: set() for anchor in memberships}
    across_groups: dict[str, set[str]] = {}
    for key, related in direct.items():
        anchor = groups[key]
        across_groups[key] = {other for other in related if groups[other] != anchor}
        neighbors[anchor].update(groups[other] for other in across_groups[key])

    return place_groups(groups, neighbors, memberships, across_groups, weights, max_isolation_rate)


def place_groups(
    groups: dict[str, str],
    neighbors: dict[str, set[str]],
    memberships: dict[str, set[str]],
    across_groups: dict[str, set[str]],
    weights: dict[str, int] | None,
    max_isolation_rate: float,
) -> VisualGrouping:
    """Replay split decisions from compact groups and the audited cross-group edges."""
    # Preserve test first, then validation. Isolate only the actual lower-priority
    # images with a direct near-duplicate in a retained higher-priority split.
    retained: dict[str, str] = {}
    blocked_by: dict[str, str] = {}
    group_splits = {anchor: select_split(anchor) for anchor in memberships}
    for split in reversed(SPLITS):
        for key, anchor in groups.items():
            if group_splits[anchor] != split:
                continue
            conflict = next(
                (
                    other
                    for other in sorted(across_groups[key])
                    if other in retained and retained[other] != split
                ),
                None,
            )
            if conflict is None:
                retained[key] = split
            else:
                blocked_by[key] = conflict
    initial = set(blocked_by)
    counts = {key: 1 for key in groups} if weights is None else weights
    retain_within_budget(groups, neighbors, memberships, group_splits, blocked_by, counts, max_isolation_rate)
    return VisualGrouping(groups, neighbors, across_groups, blocked_by, group_splits, initial)


def retain_within_budget(
    groups: dict[str, str],
    neighbors: dict[str, set[str]],
    memberships: dict[str, set[str]],
    assignments: dict[str, str],
    blocked_by: dict[str, str],
    weights: dict[str, int],
    rate: float,
) -> None:
    """Reassign high-loss connected families together until the row budget is met."""
    remaining = sum(weights.get(key, 0) for key in blocked_by)
    total = sum(weights.values())
    budget = int(total * rate)
    # Correct a rounding loss when rate * total falls just below an integer.
    if total and (budget + 1) / total <= rate:
        budget += 1
    if remaining <= budget:
        return

    families: list[tuple[int, str, set[str], set[str]]] = []
    visited: set[str] = set()
    for anchor in sorted({groups[key] for key in blocked_by}):
        if anchor in visited:
            continue
        family: set[str] = set()
        queue = [anchor]
        while queue:
            group = queue.pop()
            if group in family:
                continue
            family.add(group)
            queue.extend(neighbors[group] - family)
        visited.update(family)
        pixels = set().union(*(memberships[group] for group in family))
        loss = sum(weights.get(key, 0) for key in pixels if key in blocked_by)
        families.append((loss, anchor, family, pixels))

    for loss, _, family, pixels in sorted(families, key=lambda item: (-item[0], item[1])):
        old_weights = {name: 0 for name in SPLITS}
        for pixel in pixels:
            old_weights[assignments[groups[pixel]]] += weights.get(pixel, 0)
        # Largest existing row count minimizes moves inside this family. Ties
        # prefer train, then validation, then test, in stable order.
        target = max(SPLITS, key=old_weights.__getitem__)
        for group in family:
            assignments[group] = target
        for pixel in pixels:
            blocked_by.pop(pixel, None)
        remaining -= loss
        if remaining <= budget:
            break


def select_split(group: str) -> str:
    if not isinstance(group, str) or not re.fullmatch(r"[0-9a-f]{64}", group):
        raise ValueError("Image group ID must be a 64-character lowercase SHA-256 hex string.")
    bucket = int(group[:8], 16) % 100
    return "train" if bucket < 80 else ("validation" if bucket < 90 else "test")
