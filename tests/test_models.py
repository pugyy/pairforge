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
