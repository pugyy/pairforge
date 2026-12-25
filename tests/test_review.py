import csv
import json
from pathlib import Path

import pytest

from pairforge.demo import make_demo
from pairforge.pipeline import build, read_audit, verify
from pairforge.reporting import diff_releases


def test_review_correction_creates_a_release_without_rescoring(tmp_path):
    inputs = tmp_path / "input"
    manifest = make_demo(inputs)
    output = tmp_path / "output"

    def produce(decisions=None):
        return build(
            manifest, output, "fixture", 0.2, 3, inputs / "fixture_scores.json", reviews_path=decisions
        )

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
    corrected = next(row for row in read_audit(revised) if row["sample_id"] == "blue-wrong")
    assert corrected["score"] is None and corrected["original_score"] == 0.05
    diff = diff_releases(original, revised)
    assert diff["status_transitions"] == {"review → accepted": 1}
    assert diff["changed"][0]["changes"]["caption"][1] == "A blue square with straight sides."

    pending[0]["sample_fingerprint"] = before_id[:-1]
    save()
    with pytest.raises(ValueError, match="stale"):
        produce(decision)


def test_opt_in_preview_and_escaped_report_text(tmp_path):
    root = tmp_path / "input"
    manifest = make_demo(root)
    samples = list(map(json.loads, manifest.read_bytes().splitlines()))
    marker = "</script><img src=x onerror=alert(1)>"
    samples[3]["caption"] = marker
    manifest.write_text("\n".join(map(json.dumps, samples)), encoding="utf-8")

    def view(limit):
        result = build(
            manifest, tmp_path / "out", "fixture", 0.2, 3, root / "fixture_scores.json", review_previews=limit
        )
        return (Path(result["release"]) / "report.html").read_text(encoding="utf-8")

    plain = view(0)
    preview = view(1)
    assert marker not in plain and marker not in preview
    assert "Content-Security-Policy" in preview and "src=x" in preview
    assert "data:image/jpeg;base64," not in plain and "data:image/jpeg;base64," in preview
    assert str(root) not in preview


def test_report_decisions_are_reversible_and_disjoint(tmp_path):
    from pairforge.reviews import read_decisions

    manifest = make_demo(tmp_path / "data")
    result = build(manifest, tmp_path / "out")
    rows = read_audit(Path(result["release"]))

    def decisions(row, action, caption):
        path = tmp_path / (row["sample_id"] + ".csv")
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ("sample_id", "sample_fingerprint", "action", "replacement_caption", "note", "text_encoding")
            )
            writer.writerow(
                (row["sample_id"], row["sample_fingerprint"], action, caption, "", "pairforge-quoted/v1")
            )
        return path

    one = decisions(rows[0], "correct", "'=blue, 是一段文字")
    two = decisions(rows[1], "reject", "")
    revised = build(manifest, tmp_path / "out", reviews_path=[one, two])
    assert revised["reviews_applied"] == 2
    assert read_audit(Path(revised["release"]))[0]["caption"] == "=blue, 是一段文字"
    with pytest.raises(ValueError, match="Duplicate decisions"):
        build(manifest, tmp_path / "out", reviews_path=[one, one])
    with pytest.raises(ValueError, match="unique column"):
        read_decisions(b"sample_id,sample_fingerprint,action,replacement_caption,note,note\n")
    with pytest.raises(ValueError, match="Malformed review"):
        read_decisions(b"sample_id,sample_fingerprint,action,replacement_caption,note\nid,x,keep\n")
