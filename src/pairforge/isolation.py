"""Prevent leakage through visual relatives, explicit groups and pinned holdouts."""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

from .cache import Row
from .common import reject
from .evaluation import visual_families
from .images import (
    SPLITS,
    ImageSignature,
    group_signatures,
    select_split,
    visual_neighbors,
)

STRATEGIES = ("auto", "adaptive", "family")
FAMILY_RULE = "connected-visual+declared-groups/accepted-largest-first/80-10-10/v1"
PROTECTION_RULE = "frozen-pixels+near+declared+transitive/v1"


@dataclass
class Reference:
    """Only selected, accepted rows of a verified release become protected seeds."""

    config: dict[str, Any]
    signatures: dict[str, ImageSignature] = field(default_factory=dict)
    split_by_pixel: dict[str, str] = field(default_factory=dict)
    pixel_by_group: dict[str, str] = field(default_factory=dict)


def strategy_for(rows: list[Row], strategy: str) -> str:
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown split strategy: {strategy}")
    declared = any(row.get("group_id") and row.get("pixel_sha256") for row in rows)
    if declared and strategy == "adaptive":
        raise ValueError(
            "Rows declare group_id. Use --split-strategy family or auto to keep groups together."
        )
    if strategy == "auto":
        return "family" if declared else "adaptive"
    return strategy


def protected_matches(
    rows: list[Row],
    all_edges: dict[str, set[str]],
    reference: Reference,
) -> dict[str, dict[str, Any]]:
    """Multi-source BFS. Expand each declared group once, never build its clique.

    Seed direct matches first so a shorter, auditable witness always wins.
    No holdout captions, raw paths or original IDs are copied to the new release.
    """
    group_pixels: dict[str, set[str]] = defaultdict(set)
    pixel_groups: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        pixel, group = row.get("pixel_sha256"), row.get("group_id")
        if pixel and group:
            group_pixels[group].add(pixel)
            pixel_groups[pixel].add(group)

    hits: dict[str, dict[str, Any]] = {}
    queue: deque[str] = deque()

    def mark(pixel: str, seed: str, distance: int, kind: str, via: str | None = None) -> None:
        if pixel in hits:
            return
        hits[pixel] = {
            "kind": kind,
            "reference_pixel_sha256": seed,
            "reference_split": reference.split_by_pixel[seed],
            "distance": distance,
            "via_pixel_sha256": via,
        }
        queue.append(pixel)

    seeds = sorted(reference.split_by_pixel)
    for seed in seeds:
        mark(seed, seed, 0, "pixel")
    for seed in seeds:
        for other in sorted(all_edges[seed]):
            mark(other, seed, 1, "near", seed)
    for group in sorted(reference.pixel_by_group.keys() & group_pixels.keys()):
        seed = reference.pixel_by_group[group]
        for pixel in sorted(group_pixels[group]):
            mark(pixel, seed, 1, "group", seed)

    expanded: set[str] = set()
    while queue:
        pixel = queue.popleft()
        current = hits[pixel]
        seed = current["reference_pixel_sha256"]
        distance = current["distance"] + 1
        for other in sorted(key for key in all_edges[pixel] if key not in hits):
            mark(other, seed, distance, "family", pixel)
        for group in sorted(pixel_groups.get(pixel, ())):
            if group in expanded:
                continue
            expanded.add(group)
            for other in sorted(group_pixels[group]):
                mark(other, seed, distance, "group" if distance == 1 else "family", pixel)
    return hits


def prepare_splits(
    rows: list[Row],
    signatures: dict[str, ImageSignature],
    rate: float,
    strategy: str,
    reference: Reference | None = None,
) -> None:
    direct: dict[str, set[str]] | None = None
    if reference is not None:
        edges = visual_neighbors({**signatures, **reference.signatures})
        hits = protected_matches(rows, edges, reference)
        for row in rows:
            pixel = row.get("pixel_sha256")
            if pixel in hits:
                match = hits[pixel]
                row["protected_match"] = match
                if row["status"] == "candidate":
                    reject(row, "protected_" + match["kind"])
        # A reference can veto a row but cannot change how unrelated groups
        # are anchored in this release. Keep the same graph among input rows.
        direct = {key: {other for other in edges[key] if other in signatures} for key in signatures}
        del edges, hits

    weights = Counter(row["pixel_sha256"] for row in rows if row["status"] == "candidate")
    visual = group_signatures(
        signatures, dict(weights), rate if strategy == "adaptive" else 1.0, direct=direct
    )
    pixel_edges = {key: sorted(items) for key, items in visual.direct_neighbors.items()}
    group_edges = {group: sorted(items) for group, items in visual.neighbors.items()}
    for row in rows:
        pixel = row.get("pixel_sha256")
        if not pixel:
            continue
        group = visual.groups[pixel]
        adaptive = strategy == "adaptive"
        row.update(
            image_group_id=group,
            split=visual.splits[group] if adaptive else select_split(group),
            proposed_split=select_split(group),
            isolation_eligible=row["status"] == "candidate",
            initially_blocked=pixel in visual.initially_blocked,
            related_image_group_ids=group_edges[group],
            related_pixel_sha256=pixel_edges[pixel],
            cross_split_blocked_by=visual.blocked_by.get(pixel) if adaptive else None,
        )
    families = visual_families(rows)
    for row in rows:
        if row["image_group_id"]:
            row["visual_family_id"] = families[row["image_group_id"]]


def allocation_units(rows: list[Row]) -> dict[str, str]:
    """Union detected visual families connected by a user-supplied global group_id."""
    parents: dict[str, str] = {}
    by_group: dict[str, str] = {}

    def root(family: str) -> str:
        while parents[family] != family:
            parents[family] = parents[parents[family]]
            family = parents[family]
        return family

    for row in rows:
        family = row.get("visual_family_id")
        if not family:
            continue
        parents.setdefault(family, family)
        group = row.get("group_id")
        if group:
            left = root(by_group.setdefault(group, family))
            right = root(family)
            parents[max(left, right)] = min(left, right)
    return {family: root(family) for family in parents}


def family_plan(rows: list[Row]) -> dict[str, str]:
    """Allocate whole units by final accepted weight. Never strand an available split."""
    units = allocation_units(rows)
    weights = Counter(units[row["visual_family_id"]] for row in rows if row["status"] == "accepted")
    total = sum(weights.values())
    targets = {"train": total * 8, "validation": total, "test": total}
    placed: Counter[str] = Counter()
    assignment: dict[str, str] = {}
    for index, unit in enumerate(sorted(weights, key=lambda key: (-weights[key], key))):
        empty = [name for name in SPLITS if not placed[name]]
        remaining = len(weights) - index
        candidates = empty if remaining <= len(empty) else SPLITS
        split = max(candidates, key=lambda name: targets[name] - 10 * placed[name])
        assignment[unit] = split
        placed[split] += weights[unit]
    return {family: assignment.get(unit) or select_split(unit) for family, unit in units.items()}


def finalize_splits(rows: list[Row], strategy: str) -> None:
    if strategy == "family":
        plan = family_plan(rows)
        for row in rows:
            if row.get("visual_family_id"):
                row["split"] = plan[row["visual_family_id"]]
