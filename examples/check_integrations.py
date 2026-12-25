"""Run optional integrations against small, real or deterministic inputs."""

import argparse
import json
from pathlib import Path
from typing import Any

from pairforge.benchmark import evaluate, fetch_benchmark
from pairforge.pipeline import build, verify

FIXTURE = Path(__file__).resolve().parent / "demo-data"


def ray_smoke(output: Path) -> dict[str, Any]:
    args = (FIXTURE / "samples.jsonl", "fixture", 0.2, 3, FIXTURE / "fixture_scores.json")
    manifest, scorer, threshold, shard_size, fixtures = args
    reference = build(manifest, output / "local", scorer, threshold, shard_size, fixtures)
    parallel = build(
        manifest, output / "ray", scorer, threshold, shard_size, fixtures, executor="ray", workers=2
    )
    normal_path, ray_path = Path(reference["release"]), Path(parallel["release"])
    if parallel["shards_computed"] != 3 or parallel["rows_scored_this_run"] != 8:
        raise RuntimeError("Ray did not execute the expected three fresh shards.")
    assert parallel["score_cache_id"] == reference["score_cache_id"]
    for name in ("audit.jsonl", "review.jsonl", "quality.json"):
        if (normal_path / name).read_bytes() != (ray_path / name).read_bytes():
            raise RuntimeError(f"Ray and local output differ: {name}")
    return {"parallel": parallel, "verification": verify(ray_path)}


def clip_smoke(output: Path) -> dict[str, Any]:
    dataset = fetch_benchmark(output / "dataset", pairs=8, seed=42)
    assert fetch_benchmark(output / "dataset", pairs=8, seed=42) == dataset
    result = build(Path(str(dataset["manifest"])), output / "clip", "clip", 0.20, 4, None)
    release = Path(result["release"])
    metrics = evaluate(release, Path(str(dataset["labels"])), budget=4, seed=2026)
    if result["rows_scored_this_run"] != 16 or metrics["holdout_pairs"] != 4:
        raise RuntimeError("The public benchmark did not score the expected 16 samples.")
    return {"benchmark": metrics, "scoring": result, "verification": verify(release)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("integration", choices=("ray", "clip"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = ray_smoke(args.output) if args.integration == "ray" else clip_smoke(args.output)
    text = json.dumps(result, indent=2)
    (args.output / "result.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
