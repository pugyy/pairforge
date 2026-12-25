"""Run the same offline dataset through a crash, recovery, and human review."""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

from pairforge.pipeline import verify

BASE = Path(__file__).resolve().parent / "demo-data"


def run_command(command, expected_code=0):
    completed = subprocess.run(
        [sys.executable, *map(str, command)],
        capture_output=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONUTF8": "1"},
        timeout=60,
    )
    if completed.returncode != expected_code:
        raise RuntimeError(completed.stderr or completed.stdout)
    return completed.stdout.strip() if expected_code else json.loads(completed.stdout)


def cli(*arguments):
    return run_command(("-m", "pairforge.cli", *arguments))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    options = parser.parse_args()
    output = options.output.resolve()
    if output.exists():
        raise SystemExit(f"Choose a new output directory: {output}")
    output.mkdir(parents=True)
    args = (
        "build",
        BASE / "samples.jsonl",
        "--scorer",
        "fixture",
        "--threshold",
        "0.20",
        "--fixture-scores",
        BASE / "fixture_scores.json",
        "--shard-size",
        "3",
        "--split-strategy",
        "family",
        "--require-evaluation",
        "--review-previews",
        "12",
    )
    clean = cli(*args, "--output", output / "clean")
    interruption = run_command(
        (
            Path(__file__).with_name("crash_demo.py"),
            BASE / "samples.jsonl",
            output / "recovered",
            BASE / "fixture_scores.json",
        ),
        expected_code=75,
    )
    if (output / "recovered" / "releases").exists():
        raise RuntimeError("An interrupted build exposed a release.")
    recovered = cli(*args, "--output", output / "recovered")
    normal_release = Path(clean["release"])
    recovered_release = Path(recovered["release"])
    if (normal_release / "manifest.json").read_bytes() != (recovered_release / "manifest.json").read_bytes():
        raise RuntimeError("Normal and recovered releases differ.")
    with (recovered_release / "review-template.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    if {row["sample_id"] for row in rows} != {"blue-wrong"}:
        raise RuntimeError("The review fixture did not produce the expected queue.")
    rows[0].update(
        action="correct",
        replacement_caption="A blue square on white.",
        note="Example reviewer confirmed the image is blue and square.",
    )
    decisions = output / "review-decisions.csv"
    with decisions.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    revised = cli(*args, "--output", output / "recovered", "--reviews", decisions)
    revised_release = Path(revised["release"])
    comparison = cli("diff", recovered_release, revised_release, "--out", output / "version-diff.json")
    if revised["rows_scored_this_run"] != 0 or comparison["status_transitions"] != {"review → rejected": 1}:
        raise RuntimeError("Review did not use the cached scores or retain the canonical duplicate.")
    # Use the original holdouts as an immutable reference on the next intake.
    guarded = cli(
        "build",
        BASE / "samples.jsonl",
        "--output",
        output / "recovered",
        "--protect",
        recovered_release,
        "--protect-manifest-sha256",
        recovered["manifest_sha256"],
        "--split-strategy",
        "family",
    )
    protection = verify(Path(guarded["release"]), guarded["manifest_sha256"], protect=recovered_release)
    if not guarded["protected_rows"] or not protection.get("protected_release_verified"):
        raise RuntimeError("Known holdout samples were not protected.")
    summary = {
        "interruption": interruption,
        "original": verify(normal_release, deep=True),
        "protected_rows": guarded["protected_rows"],
        "guarded": protection,
        "recovered": recovered,
        "revised": revised,
        "report_before": str(recovered_release / "report.html"),
        "report_after": str(revised_release / "report.html"),
        "comparison": str(output / "version-diff.json"),
        "interpretation": "The corrected caption duplicated an already accepted pair, so only the existing pair was retained.",
    }
    summary_path = output / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
