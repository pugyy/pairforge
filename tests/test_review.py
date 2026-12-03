import csv
from pathlib import Path

import pytest

from pairforge.demo import make_demo
from pairforge.pipeline import build, verify
from pairforge.reporting import diff_releases


def test_review_correction_creates_a_release_without_rescoring(tmp_path):
    inputs = tmp_path / "input"
    manifest = make_demo(inputs)
    output = tmp_path / "output"

    def produce(decisions=None):
        return build(manifest, output, "fixture", 0.2, 3, inputs / "fixture_scores.json",
                     reviews_path=decisions)

    original = Path(produce()["release"])
    with (original / "review-template.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields, pending = reader.fieldnames, list(reader)
    assert len(pending) == 1
    assert pending[0]["sample_id"] == "blue-wrong"
    before_id = pending[0]["sample_fingerprint"]
    pending[0].update(action="correct", replacement_caption="A blue square with straight sides.")
    decision = tmp_path / "decision.csv"

    def save():
        with decision.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows(pending)

    save()
    result = produce(decision)
    revised = Path(result["release"])
    assert revised != original
    assert result["rows_scored_this_run"] == 0
    assert verify(original)["published_rows"] == 7
    assert verify(revised)["published_rows"] == 8
    diff = diff_releases(original, revised)
    assert diff["status_transitions"] == {"review → accepted": 1}
    assert diff["changed"][0]["changes"]["caption"][1] == "A blue square with straight sides."

    pending[0]["sample_fingerprint"] = before_id[:-1]
    save()
    with pytest.raises(ValueError, match="stale"):
        produce(decision)
