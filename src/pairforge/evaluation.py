"""Describe the holdout structure of a release after filtering and review."""

from collections import defaultdict
from typing import Any

from .images import SPLITS

EVALUATION_RULE = "family-disjoint/v1"
FAMILY_DISJOINT = "family_disjoint_splits"


def visual_families(rows: list[dict[str, Any]]) -> dict[str, str]:
    """Use the smallest visual group as a stable name for each connected family."""
    graph: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        group = row.get("image_group_id")
        if group is None:
            continue
        graph[group].update(row["related_image_group_ids"])
        for neighbor in row["related_image_group_ids"]:
            graph[neighbor].add(group)

    families: dict[str, str] = {}
    for anchor in sorted(graph):
        if anchor in families:
            continue
        families[anchor] = anchor
        pending = [anchor]
        while pending:
            group = pending.pop()
            for neighbor in graph[group]:
                if neighbor not in families:
                    families[neighbor] = anchor
                    pending.append(neighbor)

    return families


def evaluation_readiness(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Check split coverage using the full detected graph, including excluded bridges."""
    families = visual_families(rows)
    present: dict[str, set[str]] = {name: set() for name in SPLITS}
    placements: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row["status"] != "accepted":
            continue
        split, family = row["split"], families[row["image_group_id"]]
        present[split].add(family)
        placements[family].add(split)

    empty = [name for name in SPLITS if not present[name]]
    shared = sum(len(splits) > 1 for splits in placements.values())
    if "train" in empty:
        if len(empty) == len(SPLITS):
            status, summary = (
                "empty_release",
                "Empty release. No rows are available for training or evaluation.",
            )
        else:
            status, summary = "no_training_split", "Training unavailable. The published train split is empty."
    elif empty:
        missing = ", ".join(empty)
        status, summary = (
            "training_only",
            f"Training only. Full evaluation is unavailable: {missing} is empty.",
        )
    elif shared:
        status = "shared_visual_families"
        summary = (
            "Independent evaluation is not established. "
            f"{shared} detected visual families appear in more than one published split."
        )
    else:
        status = FAMILY_DISJOINT
        summary = "All three splits are present and distinct by detected visual family. Check evaluation sample size."
    return {
        "status": status,
        "summary": summary,
        "empty_splits": empty,
        "visual_families_per_split": {name: len(present[name]) for name in SPLITS},
        "shared_visual_families": shared,
    }
