import json
import subprocess
import sys
from pathlib import Path

import pytest

from pairforge.demo import make_demo
from pairforge.pipeline import verify


def test_release_recovers_after_a_shard_write(tmp_path):
    incoming = tmp_path / "fixture"
    manifest = make_demo(incoming)

    def run(directory):
        completed = subprocess.run([
            sys.executable, "-m", "pairforge.cli", "build", str(manifest),
            "--output", str(directory), "--scorer", "fixture", "--threshold", "0.20", "--fixture-scores",
            str(incoming / "fixture_scores.json"), "--shard-size", "3",
        ], capture_output=True, text=True, encoding="utf-8", timeout=60)
        assert completed.returncode == 0, completed.stderr
        return json.loads(completed.stdout)

    fresh = run(tmp_path / "fresh")
    interrupted_path = tmp_path / "interrupted"
    helper = Path(__file__).resolve().parents[1] / "examples" / "crash_demo.py"
    interrupted = subprocess.run(
        [sys.executable, str(helper), str(manifest), str(interrupted_path),
         str(incoming / "fixture_scores.json")],
        capture_output=True, encoding="utf-8", timeout=60, check=False,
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

    rows = {row["sample_id"]: row for row in map(json.loads, (second / "audit.jsonl").read_text().splitlines())}
    assert rows["red-1"]["split"] == rows["red-2"]["split"]
    assert rows["red-copy"]["duplicate_of"] == "red-1"
    assert rows["blue-wrong"]["status"] == "review"
    assert rows["broken"]["reason"] == "image_decode_failed"

    (second / "review.jsonl").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        verify(second)
