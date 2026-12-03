"""Verify legacy compatibility against bundled and optional archived releases."""

from pathlib import Path

import pytest

from pairforge.pipeline import read_audit, verify
from pairforge.reporting import diff_releases, export_review_release

LEGACY_RELEASE = Path(__file__).parent / "fixtures" / "legacy-0.1.0"


def test_legacy_release_can_be_verified_and_compared():
    info = verify(LEGACY_RELEASE)
    assert (info["audit_rows"], info["published_rows"]) == (12, 7)
    comparison = diff_releases(LEGACY_RELEASE, LEGACY_RELEASE)
    assert comparison["audit_row_count"] == {"before": 12, "after": 12}
    assert comparison["added"] == comparison["removed"] == comparison["changed"] == []
    with pytest.raises(ValueError, match="does not include sample fingerprints"):
        export_review_release(LEGACY_RELEASE, ["red-1"])


def test_modern_audit_still_requires_fingerprint(tmp_path):
    (tmp_path / "audit.jsonl").write_bytes((LEGACY_RELEASE / "audit.jsonl").read_bytes())
    with pytest.raises(ValueError, match="sample_fingerprint is required"):
        read_audit(tmp_path, {"engine_version": "1.7.3"})


def test_archived_release(archived_release):
    assert verify(archived_release)["verified"]
