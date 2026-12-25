"""Check scorer failures without downloading model assets."""

import sys

import pytest

from pairforge.models import Scorer


def test_clip_reports_missing_optional_dependencies(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ValueError, match="Install the optional model dependencies"):
        Scorer("clip")


def test_fixture_reports_missing_sample_id():
    scorer = Scorer("fixture", {"valid": 0.5})
    assert scorer.score([{"sample_id": "valid"}]) == [0.5]
    with pytest.raises(ValueError, match="No fixture score for: .*missing"):
        scorer.score([{"sample_id": "valid"}, {"sample_id": "missing"}])


@pytest.mark.parametrize("value", [False, "0.2", float("inf"), float("nan"), 1.001])
def test_invalid_scores_never_enter_the_cache(value):
    from pairforge.cache import validate_decision

    with pytest.raises(ValueError, match="finite"):
        validate_decision("clip", value, False)
    with pytest.raises(ValueError, match="numbers"):
        Scorer("fixture", {"s": value}).score([{"sample_id": "s"}])


def test_truncated_captions_require_review_even_when_similarity_is_high(tmp_path, monkeypatch):
    from pathlib import Path

    from pairforge import pipeline
    from pairforge.demo import make_demo

    manifest = make_demo(tmp_path / "data")

    def mock_scoring(work, mode, fixtures):
        for index, records in work:
            yield (
                index,
                [
                    {"sample_id": item["sample_id"], "score": 0.9, "truncated": item["sample_id"] == "red-1"}
                    for item in records
                ],
            )

    monkeypatch.setattr(pipeline, "version", lambda name: "test")
    monkeypatch.setattr(pipeline, "locally", mock_scoring)
    first = pipeline.build(manifest, tmp_path / "run", "clip", 0.1)
    row = pipeline.read_audit(Path(first["release"]))[0]
    assert (row["status"], row["reason"], row["text_truncated"]) == ("review", "clip_text_truncated", True)
    second = pipeline.build(manifest, tmp_path / "run", "clip", -1)
    assert second["rows_reused"] == 8 and second["statuses"]["review"] == 1
