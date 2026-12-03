from pathlib import Path

from pairforge.pipeline import build, verify


def test_offline_fixture_matches_pinned_manifest(tmp_path):
    tests = Path(__file__).resolve().parent
    fixture = tests.parent / "examples" / "demo-data"
    manifest_hash = (tests / "fixtures" / "reference_release.sha256").read_text().strip()
    result = build(
        fixture / "samples.jsonl", tmp_path / "reference", "fixture", 0.20, 3,
        fixture / "fixture_scores.json",
    )
    assert verify(Path(result["release"]), manifest_hash)["published_rows"] == 7
