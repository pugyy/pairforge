"""Regression tests for the dataset integrity audit."""

import csv
import json
import warnings
from io import StringIO
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from PIL import Image

from pairforge import pipeline, reporting
from pairforge.demo import make_demo
from pairforge.reporting import export_review_release


def load_audit(release):
    return list(map(json.loads, (release / "audit.jsonl").read_text(encoding="utf-8").splitlines()))


def test_transcodes_stay_together_and_invalid_row_does_not_reserve_id(tmp_path):
    root = tmp_path / "input"
    manifest = make_demo(root)
    with Image.open(root / "images/circle-red.png") as source:
        source.save(root / "images/recompressed.png", compress_level=4)
        source.save(root / "images/reencoded.jpg", quality=85)
    base = {"source": "audit", "source_image_id": "red-circle", "caption": "A red disk on white"}
    with manifest.open("a", encoding="utf-8") as stream:
        for sample_id, img in (
            ("recover-id", "images/missing-duplicate.png"),
            ("recover-id", "images/recompressed.png"),
            ("jpeg-red", "images/reencoded.jpg"),
        ):
            stream.write(json.dumps({**base, "sample_id": sample_id, "image_path": img}) + "\n")
    release = Path(pipeline.build(manifest, tmp_path / "out", "rules", None, 3, None)["release"])
    result = load_audit(release)
    candidate = next(row for row in result if row["sample_id"] == "red-1")
    variants = [row for row in result if row["sample_id"] in ("recover-id", "jpeg-red")]
    assert [row["status"] for row in variants] == ["rejected", "accepted", "accepted"]
    assert candidate["image_sha256"] != variants[1]["image_sha256"]
    assert candidate["pixel_sha256"] == variants[1]["pixel_sha256"] != variants[2]["pixel_sha256"]
    assert {row["image_group_id"] for row in [candidate, *variants[1:]]} == {candidate["image_group_id"]}
    assert {row["split"] for row in [candidate, *variants[1:]]} == {candidate["split"]}
    assert (
        next(row for row in result if row["sample_id"] == "blue-good")["image_group_id"]
        != candidate["image_group_id"]
    )


def test_verify_checks_training_fields_and_trusted_manifest(tmp_path):
    manifest = make_demo(tmp_path / "input")
    release = Path(pipeline.build(manifest, tmp_path / "out", "rules", None, 3, None)["release"])
    result = pipeline.verify(release)
    shard = next(file for file in release.glob("*.parquet") if pq.ParquetFile(file).metadata.num_rows)
    table = pq.read_table(shard)
    captions = table["caption"].to_pylist()
    captions[0] = "A different caption for the same ID"
    import pyarrow as pa

    column = table.schema.get_field_index("caption")
    pq.write_table(table.set_column(column, "caption", pa.array(captions)), shard)
    manifest_path = release / "manifest.json"
    info = pipeline.read_json(manifest_path)
    info["sha256"][shard.name] = pipeline.digest_file(shard)
    manifest_path.write_bytes(pipeline.json_bytes(info))
    with pytest.raises(ValueError, match="field caption"):
        pipeline.verify(release)
    with pytest.raises(ValueError, match="independently provided"):
        pipeline.verify(release, result["manifest_sha256"])


def test_accepted_sample_can_be_retracted_and_fixture_cache_is_executor_agnostic(tmp_path, monkeypatch):
    root = tmp_path / "input"
    manifest = make_demo(root)
    target = tmp_path / "out"
    scores = root / "fixture_scores.json"
    original = pipeline.build(manifest, target, "fixture", 0.2, 3, scores)
    exported = export_review_release(Path(original["release"]), ["red-1"]).decode("utf-8-sig")
    reader = csv.DictReader(StringIO(exported))
    row = next(reader)
    assert row["status"] == "accepted" and row["caption"]
    row["action"] = "reject"
    decision_path = root / "review.csv"
    with decision_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, reader.fieldnames)
        writer.writeheader()
        writer.writerow(row)

    def never_run(*args, **kwargs):
        pytest.fail("A fixture build with another executor should reuse all cached scores.")

    monkeypatch.setattr(pipeline, "with_ray", never_run)
    monkeypatch.setattr(pipeline, "version", lambda _: "test")
    revised = pipeline.build(
        manifest, target, "fixture", 0.2, 3, scores, reviews_path=decision_path, executor="ray", workers=2
    )
    assert revised["score_cache_id"] == original["score_cache_id"]
    assert revised["rows_scored_this_run"] == 0 and revised["reviews_applied"] == 1
    assert pipeline.verify(Path(revised["release"]))["published_rows"] == 6


def test_image_limit_is_checked_before_signature_and_recorded(tmp_path, monkeypatch):
    root = tmp_path / "input"
    root.mkdir()
    samples = [
        ("within", (10, 10), "red"),
        ("over", (10, 11), "blue"),
    ]
    entries = []
    for sample_id, size, color in samples:
        filename = f"{sample_id}.png"
        Image.new("RGB", size, color).save(root / filename)
        entries.append(
            {
                "sample_id": sample_id,
                "source": "fixture",
                "source_image_id": sample_id,
                "image_path": filename,
                "caption": color,
            }
        )
    manifest = root / "samples.jsonl"
    manifest.write_bytes(b"".join(pipeline.json_bytes(entry) + b"\n" for entry in entries))

    real_signature = pipeline.signature
    signed = []

    def record_signature(image):
        signed.append(image.size)
        return real_signature(image)

    monkeypatch.setattr(pipeline, "signature", record_signature)
    output = tmp_path / "out"
    strict = pipeline.build(manifest, output, "rules", None, 3, None, max_image_pixels=np.int64(100))
    release = Path(strict["release"])
    assert signed == [(10, 10)]
    audit = load_audit(release)
    assert [(row["sample_id"], row["reason"]) for row in audit] == [
        ("within", "passed"),
        ("over", "image_too_large"),
    ]
    assert pipeline.read_json(release / "manifest.json")["config"]["max_image_pixels"] == 100
    assert [(row["image_width"], row["image_height"]) for row in audit] == [(10, 10), (10, 11)]
    assert pipeline.verify(release)["published_rows"] == 1
    partition = pq.read_table(release / f"{audit[0]['split']}.parquet")
    assert partition.select(["image_width", "image_height"]).to_pylist() == [
        {"image_width": 10, "image_height": 10}
    ]

    same_candidates = pipeline.build(manifest, output, "rules", None, 3, None, max_image_pixels=105)
    assert same_candidates["release_id"] != strict["release_id"]
    assert same_candidates["score_cache_id"] == strict["score_cache_id"]
    assert same_candidates["shards_reused"] == 1 and same_candidates["shards_computed"] == 0

    relaxed = pipeline.build(manifest, output, "rules", None, 3, None, max_image_pixels=110)
    assert relaxed["release_id"] != strict["release_id"]
    assert relaxed["score_cache_id"] != strict["score_cache_id"]
    assert pipeline.verify(Path(relaxed["release"]))["published_rows"] == 2


@pytest.mark.parametrize(
    ("record", "message"),
    [
        (None, "expected an object"),
        ({"status": "rejected", "sample_id": [], "split": None}, "sample_id"),
        ({"status": "accepted", "sample_id": None, "split": "train"}, "require a sample_id"),
        ({"status": "review", "sample_id": "sample", "split": "unknown"}, "invalid split"),
        (
            {
                "status": "rejected",
                "sample_id": "sample",
                "split": None,
                "reason": "image_decode_failed",
                "image_sha256": "bad",
            },
            "image_sha256",
        ),
        (
            {
                "status": "rejected",
                "sample_id": "sample",
                "split": None,
                "reason": "image_too_large",
                "image_width": 20,
                "score": None,
            },
            "image dimensions",
        ),
    ],
)
def test_read_audit_rejects_invalid_records(tmp_path, record, message):
    audit = tmp_path / "audit.jsonl"
    valid = {"status": "rejected", "sample_id": None, "split": None, "reason": "invalid_json", "score": None}
    audit.write_bytes(pipeline.json_bytes(valid) + b"\n")
    assert pipeline.read_audit(tmp_path) == [valid]
    with audit.open("ab") as stream:
        stream.write(pipeline.json_bytes(record) + b"\n")
    with pytest.raises(ValueError, match=f"line 2: .*{message}"):
        pipeline.read_audit(tmp_path)


@pytest.mark.parametrize("limit", [pipeline.MAX_CONFIGURED_IMAGE_PIXELS + 1, True, np.bool_(True), 1.0])
def test_invalid_pixel_limit_does_not_create_output(tmp_path, limit):
    output = tmp_path / "out"
    with pytest.raises(ValueError, match=f"1, {pipeline.MAX_CONFIGURED_IMAGE_PIXELS}"):
        pipeline.build(tmp_path / "input.jsonl", output, "rules", None, 3, None, max_image_pixels=limit)
    assert not output.exists()


def test_ingest_honors_pillow_warning_as_error(tmp_path, monkeypatch):
    image_path = tmp_path / "sample.png"
    Image.new("RGB", (10, 10)).save(image_path)
    manifest = tmp_path / "samples.jsonl"
    manifest.write_bytes(
        pipeline.json_bytes(
            {
                "sample_id": "sample",
                "source": "fixture",
                "source_image_id": "sample",
                "image_path": image_path.name,
                "caption": "Test image",
            }
        )
        + b"\n"
    )

    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 80)
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        rows, _ = pipeline.ingest(manifest, max_image_pixels=100)
    assert rows[0]["reason"] == "image_too_large"


def test_diff_prefers_the_published_row_when_an_id_occurs_twice(tmp_path, monkeypatch):
    before = tmp_path / "before"
    after = tmp_path / "after"
    accepted = {"sample_id": "example", "status": "accepted", "sample_fingerprint": "present"}
    rejected = {"sample_id": "example", "status": "rejected", "sample_fingerprint": "present"}
    audit = {before: [accepted], after: [accepted, rejected]}

    def verified(release):
        return {"release_id": release.name, "audit_rows": len(audit[release])}, audit[release]

    monkeypatch.setattr(reporting, "verify_with_audit", verified)
    assert reporting.diff_releases(before, after)["changed_count"] == 0
    audit[after] = [rejected]
    assert reporting.diff_releases(before, after)["status_transitions"] == {"accepted → rejected": 1}


def test_verify_compares_parquet_and_audit_dimensions(tmp_path, monkeypatch):
    manifest = make_demo(tmp_path / "input")
    release = Path(pipeline.build(manifest, tmp_path / "out", "rules", None, 3, None)["release"])
    read_audit = pipeline.read_audit

    def read_with_inconsistent_dimensions(path, config):
        rows = read_audit(path, config)
        accepted = next(row for row in rows if row["status"] == "accepted")
        accepted["image_width"] += 1
        return rows

    monkeypatch.setattr(pipeline, "read_audit", read_with_inconsistent_dimensions)
    with pytest.raises(ValueError, match="Parquet and audit disagree: .*field image_width"):
        pipeline.verify(release)


def test_diff_counts_invalid_input_without_creating_a_sample_id(tmp_path):
    manifest = make_demo(tmp_path / "input")
    output = tmp_path / "out"
    before = Path(pipeline.build(manifest, output, "rules", None, 3, None)["release"])
    with manifest.open("ab") as stream:
        stream.write(b"{\n")
    after = Path(pipeline.build(manifest, output, "rules", None, 3, None)["release"])

    diff = reporting.diff_releases(before, after)
    assert diff["audit_row_count"] == {"before": 12, "after": 13}
    assert diff["added"] == diff["removed"] == diff["changed"] == []


def test_limits_bad_encoding_and_path_validation_are_per_line(tmp_path):
    source = {
        "sample_id": "one",
        "source": "test",
        "source_image_id": "1",
        "image_path": "one.png",
        "caption": "a\u2028b",
    }
    Image.new("RGB", (3, 5), "cyan").save(tmp_path / "one.png")
    path = tmp_path / "input.jsonl"
    bad = [
        b"\x80",
        b'{"caption":"A", "caption":"B"}',
        b" " * 1_100_000,
        b'{"caption":"\\ud800"}',
        b'{"image_path":"a\\u0000b"}',
        *[
            pipeline.json_bytes({**source, "image_path": name})
            for name in ("../outside.jpg", "C:/image.jpg", "//server/file", "one.png:stream", "NUL")
        ],
        pipeline.json_bytes(source),
    ]
    path.write_bytes(b"\xef\xbb\xbf" + b"\r\n".join(bad))
    rows, checksum = pipeline.ingest(path)
    assert checksum == pipeline.digest_file(path)
    assert [r["reason"] for r in rows] == [
        "invalid_utf8",
        "invalid_json",
        "record_too_large",
        "invalid_text",
        "invalid_text",
        *(["path_outside_input_directory"] * 5),
        None,
    ]
    assert rows[-1]["line"] == len(bad) and rows[-1]["caption"] == "a\u2028b"
    release = Path(pipeline.build(path, tmp_path / "out")["release"])
    assert pipeline.verify(release, deep=True)["published_rows"] == 1
    assert pipeline.ingest(path, max_image_bytes=1)[0][-1]["reason"] == "image_byte_limit"


def test_oriented_dimensions_and_multiframe_rejection(tmp_path):
    from pairforge.images import display_rgb, signature

    path = tmp_path / "samples.jsonl"
    with Image.new("RGB", (5, 8), "blue") as image:
        exif = Image.Exif()
        exif[274] = 6
        image.save(tmp_path / "rotated.jpg", exif=exif)
        image.save(tmp_path / "anim.gif", save_all=True, append_images=[Image.new("RGB", (5, 8), "red")])
    with Image.open(tmp_path / "rotated.jpg") as raw, display_rgb(raw) as rgb:
        assert rgb.size == (8, 5)
        assert signature(raw) == signature(rgb)
    path.write_bytes(
        b"".join(
            pipeline.json_bytes(
                {
                    "sample_id": file,
                    "source": "test",
                    "source_image_id": file,
                    "image_path": file,
                    "caption": "image",
                }
            )
            + b"\n"
            for file in ("rotated.jpg", "anim.gif")
        )
    )
    release = Path(pipeline.build(path, tmp_path / "out")["release"])
    assert pipeline.verify(release, deep=True)["decoded_images"] == 1
    first, second = pipeline.read_audit(release)
    assert (first["image_width"], first["image_height"]) == (8, 5)
    assert second["reason"] == "multiple_frames"


def test_corrupt_manifest_field_types_have_actionable_errors(tmp_path):
    root = tmp_path / "release"
    root.mkdir()
    path = root / "manifest.json"
    for value in [None, [], {"config": None}, {"config": {}, "sha256": []}]:
        path.write_bytes(pipeline.json_bytes(value))
        with pytest.raises(ValueError, match="manifest"):
            pipeline.verify(root)


def test_diff_detects_renamed_holdout_pixels(tmp_path, monkeypatch):
    old, new = tmp_path / "old", tmp_path / "new"
    records = {
        old: [{"sample_id": "held", "status": "accepted", "split": "test", "pixel_sha256": "a" * 64}],
        new: [{"sample_id": "renamed", "status": "accepted", "split": "train", "pixel_sha256": "a" * 64}],
    }

    def verified(path):
        return {"release_id": path.name, "audit_rows": len(records[path])}, records[path]

    monkeypatch.setattr(reporting, "verify_with_audit", verified)
    changes = reporting.diff_releases(old, new)
    assert changes["holdout_to_train"] == []
    assert changes["holdout_overlap"] == [
        {"sample_id": "renamed", "prior_sample_id": "held", "matched_by": "pixel_sha256"}
    ]


def test_cache_hit_and_cold_header_rejection_are_identical_for_exif(tmp_path):
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (8, 6), "red").save(tmp_path / "pic.jpg", exif=exif)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_bytes(
        pipeline.json_bytes(
            {
                "sample_id": "s",
                "source": "test",
                "source_image_id": "i",
                "image_path": "pic.jpg",
                "caption": "x",
            }
        )
    )
    pipeline.build(manifest, tmp_path / "warm")
    warm = pipeline.build(manifest, tmp_path / "warm", max_image_pixels=40)
    cold = pipeline.build(manifest, tmp_path / "cold", max_image_pixels=40)
    assert warm["manifest_sha256"] == cold["manifest_sha256"]
    assert warm["statuses"] == {"rejected": 1}
