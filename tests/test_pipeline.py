import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from pairforge import pipeline
from pairforge.cli import main
from pairforge.demo import make_demo
from pairforge.pipeline import verify


def test_release_recovers_after_a_shard_write(tmp_path):
    incoming = tmp_path / "fixture"
    manifest = make_demo(incoming)

    def run(directory):
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "pairforge.cli",
                "build",
                str(manifest),
                "--output",
                str(directory),
                "--scorer",
                "fixture",
                "--threshold",
                "0.20",
                "--fixture-scores",
                str(incoming / "fixture_scores.json"),
                "--shard-size",
                "3",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
        )
        assert completed.returncode == 0, completed.stderr
        return json.loads(completed.stdout)

    fresh = run(tmp_path / "fresh")
    interrupted_path = tmp_path / "interrupted"
    helper = Path(__file__).resolve().parents[1] / "examples" / "crash_demo.py"
    interrupted = subprocess.run(
        [
            sys.executable,
            str(helper),
            str(manifest),
            str(interrupted_path),
            str(incoming / "fixture_scores.json"),
        ],
        capture_output=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert interrupted.returncode == 75, interrupted.stderr
    assert not (interrupted_path / "releases").exists()
    resumed = run(interrupted_path)
    retries = run(interrupted_path)
    assert resumed["shards_reused"] == 1
    assert resumed["rows_scored_this_run"] == 5
    assert retries["rows_scored_this_run"] == 0

    first = Path(fresh["release"])
    second = Path(resumed["release"])
    assert verify(second)["published_rows"] == 7
    assert (first / "manifest.json").read_bytes() == (second / "manifest.json").read_bytes()

    rows = {
        row["sample_id"]: row for row in map(json.loads, (second / "audit.jsonl").read_text().splitlines())
    }
    assert rows["red-1"]["split"] == rows["red-2"]["split"]
    assert rows["red-copy"]["duplicate_of"] == "red-1"
    assert rows["blue-wrong"]["status"] == "review"
    assert rows["broken"]["reason"] == "image_decode_failed"

    (second / "review.jsonl").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        verify(second)


def test_incremental_reorder_edits_and_cache_repair(tmp_path):
    manifest = make_demo(tmp_path / "incoming")
    output = tmp_path / "out"
    scores = manifest.with_name("fixture_scores.json")

    def run(size=3, threshold=0.2, **kwargs):
        return pipeline.build(manifest, output, "fixture", threshold, size, scores, **kwargs)

    first = run()
    assert first["rows_scored_this_run"] == 8 and first["image_signatures_computed"] == 6
    lines = [json.loads(line) for line in manifest.read_bytes().splitlines()]
    lines[1]["caption"] = "One altered caption"
    # Preserve the canonical duplicate while reordering unrelated inputs.
    reordered = [lines[0], *reversed(lines[1:])]
    manifest.write_bytes(b"".join(pipeline.json_bytes(item) + b"\n" for item in reordered))
    changed = run(size=5, threshold=0.3)
    assert (changed["rows_scored_this_run"], changed["rows_reused"]) == (1, 7)
    assert changed["image_cache_hits"] == 6
    assert run(size=1, split_strategy="family")["rows_reused"] == 8

    values = pipeline.read_json(scores)
    values["red-1"] = 0.1
    scores.write_bytes(pipeline.json_bytes(values))
    revised = run()
    assert revised["rows_scored_this_run"] == 1
    assert revised["statuses"]["review"] == 2
    with sqlite3.connect(output / "state" / "cache-v2.sqlite3") as db:
        db.execute("UPDATE entries SET checksum='corrupt' WHERE key LIKE 'score:%'")
        db.execute("UPDATE entries SET payload=X'00' WHERE key NOT LIKE 'score:%'")
    db.close()
    repaired = run()
    assert repaired["rows_scored_this_run"] == 8 and repaired["invalid_cache_entries"] == 14
    assert repaired["manifest_sha256"] == revised["manifest_sha256"]
    assert run()["rows_scored_this_run"] == 0


def test_preview_gates_and_publication_reuse(tmp_path, monkeypatch, capsys):
    manifest = make_demo(tmp_path / "incoming")
    output = tmp_path / "out"
    args = [
        "pairforge",
        "build",
        str(manifest),
        "--output",
        str(output),
        "--scorer",
        "fixture",
        "--threshold",
        "0.2",
        "--fixture-scores",
        str(manifest.with_name("fixture_scores.json")),
        "--split-strategy",
        "family",
        "--min-eval-rows",
        "1",
    ]
    monkeypatch.setattr(
        sys, "argv", [*args, "--dry-run", "--min-accept-rate", "0.9", "--max-review-rate", "0", "--progress"]
    )
    assert main() == 3
    streams = capsys.readouterr()
    preview = json.loads(streams.out)
    assert len(preview["gates"]["violations"]) == 2
    assert preview["release"] is None and not (output / "releases").exists()
    assert {json.loads(line)["stage"] for line in streams.err.splitlines()} == {
        "ingest",
        "group",
        "score",
        "quality",
    }
    monkeypatch.setattr(sys, "argv", [*args, "--min-accept-rate", "0.9"])
    assert main() == 1 and "Acceptance rate" in capsys.readouterr().err
    assert not (output / "releases").exists()
    monkeypatch.setattr(sys, "argv", [*args, "--max-review-rate", "0.1"])
    assert main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["release_id"] == preview["release_id"]
    assert result["rows_reused"] == 8 and result["rows_scored_this_run"] == 0
    assert result["gates"]["passed"] and min(result["splits"].values()) >= 1
    monkeypatch.setattr(
        sys,
        "argv",
        ["pairforge", "verify", result["release"], "--deep", "--manifest-sha256", result["manifest_sha256"]],
    )
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["decoded_images"] == 6


def test_nested_writer_and_failed_executor_cannot_publish(tmp_path, monkeypatch):
    manifest = make_demo(tmp_path / "input")
    out = tmp_path / "out"

    def reenter(index):
        with pytest.raises(ValueError, match="Another PairForge build"):
            pipeline.build(manifest, out)
        raise RuntimeError("cancel first shard")

    with pytest.raises(RuntimeError, match="cancel first shard"):
        pipeline.build(manifest, out, on_shard_written=reenter)
    assert not (out / "releases").exists()
    monkeypatch.setattr(pipeline, "locally", lambda *args: [])
    with pytest.raises(ValueError, match="omitted"):
        pipeline.build(manifest, out)
    monkeypatch.setattr(pipeline, "locally", lambda *args: [(0, [])])
    with pytest.raises(ValueError, match="wrong number"):
        pipeline.build(manifest, out)
    assert not (out / "releases").exists()


@pytest.mark.parametrize(
    "options",
    [
        {"shard_size": 0},
        {"workers": 2},
        {"executor": "remote"},
        {"max_image_bytes": 0},
        {"max_isolation_rate": float("nan")},
        {"split_strategy": "unknown"},
        {"protect_splits": ("train",)},
        {"scorer_mode": "bad"},
        {"scorer_mode": "fixture", "threshold": 0.3},
        {"review_previews": 201},
        {"part_bytes": True},
        {"min_accept_rate": -0.1},
        {"max_review_rate": 1.1},
        {"threshold": False},
    ],
)
def test_bad_arguments_fail_before_writing(tmp_path, options):
    with pytest.raises(ValueError):
        pipeline.build(tmp_path / "missing", tmp_path / "out", **options)
    assert not (tmp_path / "out").exists()
