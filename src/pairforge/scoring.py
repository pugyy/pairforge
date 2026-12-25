"""Batch only cache misses, validate every result, and atomically commit each shard."""

from collections.abc import Callable, Iterable
from typing import Any

from .cache import Cache, Decision, Row, decision_key, validate_decision
from .common import reject

Progress = Callable[[dict[str, Any]], None]
Work = list[tuple[int, list[Row]]]
Executor = Callable[[Work, str, dict[str, float] | None], Iterable[tuple[int, list[Row]]]]


def classify(row: Row, score: float | None, truncated: bool, threshold: float | None) -> None:
    row["score"] = score
    if truncated:
        row["text_truncated"] = True
    if row.get("cross_split_blocked_by") is not None:
        reject(row, "cross_split_near_duplicate")
    elif truncated:
        row.update(status="review", reason="clip_text_truncated")
    elif score is not None and threshold is not None and score < threshold:
        row.update(status="review", reason="low_image_text_similarity")
    else:
        row.update(status="accepted", reason="passed")


def score_candidates(
    rows: list[Row],
    cache: Cache,
    profile: str,
    mode: str,
    threshold: float | None,
    shard_size: int,
    fixtures: dict[str, float] | None,
    execute: Executor,
    on_shard_written: Callable[[int], None] | None,
    progress: Progress | None,
) -> dict[str, int]:
    candidates = [row for row in rows if row["status"] == "candidate"]
    work: Work = []
    indices: dict[int, list[tuple[Row, str]]] = {}
    reused = 0
    hits = 0
    cache.db.commit()
    required = ("sample_id", "pixel_sha256", "caption", "image_sha256", "image_bytes", "_path", "_base")
    for index, start in enumerate(range(0, len(candidates), shard_size)):
        missing: list[tuple[Row, str]] = []
        for row in candidates[start : start + shard_size]:
            if fixtures is not None and row["sample_id"] not in fixtures:
                raise ValueError(f"No fixture score for: {row['sample_id']}")
            key = decision_key(profile, row, fixtures)
            decision = cache.decision(key, mode)
            if decision is None:
                missing.append((row, key))
            else:
                hits += 1
                classify(row, *decision, threshold)
        if missing:
            indices[index] = missing
            fields = required if mode == "clip" else ("sample_id",)
            work.append((index, [{field: row[field] for field in fields} for row, _ in missing]))
        else:
            reused += 1

    computed = 0
    scored = 0
    if progress:
        progress({"stage": "score", "candidates": len(candidates), "reused": hits, "shards": len(work)})
    if work:
        for index, decisions in execute(work, mode, fixtures):
            if type(index) is not int or index not in indices:
                raise ValueError("Scoring executor returned a duplicate or unknown shard.")
            shard = indices.pop(index)
            if not isinstance(decisions, list) or len(shard) != len(decisions):
                raise ValueError("Scoring executor returned the wrong number of decisions.")
            entries: list[tuple[str, Decision]] = []
            for (row, key), result in zip(shard, decisions, strict=True):
                if (
                    not isinstance(result, dict)
                    or result.get("sample_id") != row["sample_id"]
                    or "score" not in result
                ):
                    raise ValueError("Shard checkpoint does not match its input sample IDs.")
                decision = validate_decision(mode, result["score"], result.get("truncated", False))
                if fixtures is not None and decision[0] != fixtures[row["sample_id"]]:
                    raise ValueError("Executor returned a score different from the supplied fixture.")
                entries.append((key, decision))
                classify(row, *decision, threshold)
            cache.commit_shard(index, entries, on_shard_written)
            computed += 1
            if mode != "rules":
                scored += len(shard)
            if progress:
                progress(
                    {"stage": "score", "completed": computed, "shards": len(work), "rows_scored": scored}
                )
        if indices:
            raise ValueError("Scoring executor omitted one or more shards.")
    return {
        "shards_reused": reused,
        "shards_computed": computed,
        "rows_scored_this_run": scored,
        "rows_reused": hits,
        "image_cache_hits": cache.feature_hits,
        "image_signatures_computed": cache.features_computed,
        "invalid_cache_entries": cache.invalid_entries,
    }
