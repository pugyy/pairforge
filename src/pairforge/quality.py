"""Reproducible, post-review release metrics and fail-closed publication checks."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Any

from .cache import Row
from .evaluation import FAMILY_DISJOINT, evaluation_readiness
from .images import SPLITS


def rate_option(value: Any, name: str) -> float:
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1].")
    return float(value)


@dataclass(frozen=True)
class Gates:
    require_evaluation: bool = False
    min_eval_rows: int | None = None
    eval_size_only: bool = False
    min_accept_rate: float | None = None
    max_review_rate: float | None = None

    def validate(self) -> None:
        if type(self.require_evaluation) is not bool or type(self.eval_size_only) is not bool:
            raise ValueError("Evaluation flags must be boolean.")
        if self.min_eval_rows is not None and (type(self.min_eval_rows) is not int or self.min_eval_rows < 1):
            raise ValueError("Minimum evaluation rows must be a positive integer.")
        if self.eval_size_only and (self.require_evaluation or self.min_eval_rows is None):
            raise ValueError(
                "Evaluation size only requires minimum evaluation rows and excludes strict evaluation."
            )
        if self.min_accept_rate is not None:
            rate_option(self.min_accept_rate, "Minimum acceptance rate")
        if self.max_review_rate is not None:
            rate_option(self.max_review_rate, "Maximum review rate")

    def check(self, quality: Row) -> Row:
        readiness = quality["evaluation_readiness"]
        counts = quality["splits"]
        errors = []
        strict = self.require_evaluation or (self.min_eval_rows is not None and not self.eval_size_only)
        if strict and readiness["status"] != FAMILY_DISJOINT:
            errors.append(f"Evaluation requirement not met: {readiness['summary']}")
        if self.min_eval_rows is not None and min(counts["validation"], counts["test"]) < self.min_eval_rows:
            errors.append(
                f"Evaluation requires at least {self.min_eval_rows} accepted rows in each of validation and test "
                f"(validation={counts['validation']}, test={counts['test']})."
            )
        if self.min_accept_rate is not None and quality["accept_rate"] < self.min_accept_rate:
            errors.append(
                f"Acceptance rate {quality['accept_rate']:.4%} is below {self.min_accept_rate:.4%}."
            )
        if self.max_review_rate is not None and quality["review_rate"] > self.max_review_rate:
            errors.append(f"Review rate {quality['review_rate']:.4%} exceeds {self.max_review_rate:.4%}.")
        return {"requirements": asdict(self), "passed": not errors, "violations": errors}


def isolation_quality(rows: list[Row]) -> Row:
    eligible = [row for row in rows if row.get("isolation_eligible")]
    total = len(eligible)
    isolated = sum(row["reason"] == "cross_split_near_duplicate" for row in eligible)
    initially = sum(row["initially_blocked"] for row in eligible)
    moved = sum(row["proposed_split"] != row["split"] for row in eligible)
    return {
        "eligible_rows": total,
        "initial_isolated_rows": initially,
        "initial_rate": initially / total if total else 0.0,
        "isolated_rows": isolated,
        "rate": isolated / total if total else 0.0,
        "moved_rows": moved,
    }


def split_quality(accepted: list[Row], isolation: Row, strategy: str) -> tuple[dict[str, int], list[str]]:
    counts = {
        split: len({row["image_group_id"] for row in accepted if row["split"] == split}) for split in SPLITS
    }
    warnings = []
    if sum(counts.values()) < 30:
        warnings.append("Fewer than 30 published visual groups. The 80/10/10 split is a target, not a quota.")
    missing = [name for name, count in counts.items() if not count]
    if missing:
        warnings.append(f"Empty published splits: {', '.join(missing)}. Do not use them for evaluation.")
    if isolation["initial_rate"] > 0.10:
        warnings.append("Initial visual conflicts exceeded 10% of eligible samples.")
    if isolation["rate"] > 0.05:
        warnings.append("More than 5% of eligible samples were isolated for visual conflicts.")
    if isolation["moved_rows"] and strategy == "adaptive":
        warnings.append("Connected visual families were reassigned. Check split coverage before evaluation.")
    return counts, warnings


def source_quality(rows: list[Row]) -> list[Row]:
    sources: dict[str | None, Counter[str]] = defaultdict(Counter)
    for row in rows:
        counts = sources[row.get("source")]
        counts[row["status"]] += 1
        if row["reason"].startswith("protected_"):
            counts["protected"] += 1
    result = []
    for source in sorted(sources, key=lambda key: (key is None, key or "")):
        counts = sources[source]
        result.append(
            {
                "source": source,
                **{name: counts[name] for name in ("accepted", "review", "rejected", "protected")},
            }
        )
    return result


def quality_report(rows: list[Row], config: Row) -> Row:
    if not rows:
        raise ValueError("The audit contains no rows.")
    accepted = [row for row in rows if row["status"] == "accepted"]
    statuses = Counter(row["status"] for row in rows)
    reasons = Counter(row["reason"] for row in rows)
    isolation = isolation_quality(rows)
    groups, warnings = split_quality(accepted, isolation, config["split_strategy"])
    matches = {kind: reasons[f"protected_{kind}"] for kind in ("pixel", "near", "group", "family")}
    truncated = sum(bool(row.get("text_truncated") or row.get("original_text_truncated")) for row in rows)
    return {
        "total": len(rows),
        "statuses": dict(statuses),
        "reasons": dict(reasons),
        "accept_rate": len(accepted) / len(rows),
        "review_rate": statuses["review"] / len(rows),
        "splits": {split: sum(row["split"] == split for row in accepted) for split in SPLITS},
        "groups_per_split": groups,
        "split_strategy": config["split_strategy"],
        "split_warnings": warnings,
        "split_isolation": isolation,
        "evaluation_readiness": evaluation_readiness(rows),
        "published_unique_images": len({row["pixel_sha256"] for row in accepted}),
        "published_image_bytes": sum(row["image_bytes"] for row in accepted),
        "declared_groups": len({row["group_id"] for row in accepted if row.get("group_id")}),
        "reviews_applied": dict(Counter(row["review_action"] for row in rows if row.get("review_action"))),
        "truncated_captions": truncated,
        "protection": {
            "reference": config.get("protection"),
            "blocked_rows": sum(matches.values()),
            "matches": matches,
        },
        "sources": source_quality(rows),
    }
