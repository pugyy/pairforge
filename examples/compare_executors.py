"""Compare local and Ray execution on a fixed image-text input."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def run(manifest, target, backend):
    argv = [sys.executable, "-m", "pairforge.cli", "build", str(manifest),
            "--output", str(target), "--scorer", "clip",
            "--shard-size", "16", "--threshold", "0.20", "--executor", backend]
    if backend == "ray":
        argv += ["--workers", "2"]
    env = {**os.environ, "PYTHONUTF8": "1", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    started = time.perf_counter()
    outcome = subprocess.run(argv, encoding="utf-8", stdout=subprocess.PIPE,
                             env=env, check=True, timeout=480)
    result = json.loads(outcome.stdout)
    result["wall_seconds"] = round(time.perf_counter() - started, 3)
    return result


def index(release):
    audit = Path(release) / "audit.jsonl"
    return {row["sample_id"]: (row["status"], row["split"], row["score"])
            for row in map(json.loads, audit.read_text(encoding="utf-8").splitlines())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Choose a new performance output directory: {args.output}")
    args.output.mkdir(parents=True)
    local = run(args.manifest, args.output / "local", "local")
    ray = run(args.manifest, args.output / "ray", "ray")
    left, right = index(local["release"]), index(ray["release"])
    if left.keys() != right.keys():
        raise ValueError("Executors published different audit IDs.")
    deltas = [abs(left[key][2] - right[key][2]) for key in left
              if left[key][2] is not None and right[key][2] is not None]
    inconsistent_scores = sum((left[key][2] is None) != (right[key][2] is None) for key in left)
    result = {
        "configuration": "CPU two local threads versus two Ray actors; one full run per executor",
        "timing_scope": "Includes process and model startup, file I/O, and release verification",
        "local": local, "ray": ray,
        "matched_status_and_split": all(left[key][:2] == right[key][:2] for key in left),
        "max_abs_score_delta": max(deltas, default=0.0),
        "rows_with_missing_score_mismatch": inconsistent_scores,
    }
    (args.output / "comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["matched_status_and_split"] or inconsistent_scores or result["max_abs_score_delta"] > 0.0001:
        raise SystemExit("Executor equivalence check failed.")


if __name__ == "__main__":
    main()
