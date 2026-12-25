"""Prevent repeated reads and oversized Arrow batches during publication."""

from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from pairforge import pipeline
from pairforge.demo import make_demo


def test_oversized_publication_image_is_read_once_and_written_in_separate_batches(tmp_path, monkeypatch):
    reads = Counter()
    large = b"a" * 64
    small = b"b" * 5

    def read(row):
        reads[row["_path"]] += 1
        return large if row["_path"] == "same-image" else small

    def record(number, path):
        return dict(
            sample_id=f"s-{number}",
            source="test",
            source_image_id=path,
            image_sha256=pipeline.digest(large if path == "same-image" else small),
            pixel_sha256="a" * 64,
            image_group_id="a" * 64,
            image_width=10,
            image_height=10,
            caption=f"Caption {number}",
            score=None,
            _path=path,
            image_path=path,
            line=number,
        )

    monkeypatch.setattr(pipeline, "checked_payload", read)
    monkeypatch.setattr(pipeline, "PARQUET_BATCH_BYTES", 16)
    destination = tmp_path / "shard.parquet"
    pipeline.write_split(
        destination,
        [record(1, "same-image"), record(2, "different"), record(3, "same-image")],
        pipeline.PublicationImages(limit=16),
    )
    assert reads == {"same-image": 1, "different": 1}
    file = pq.ParquetFile(destination)
    assert file.metadata.num_row_groups == 3
    assert sorted(file.read()["sample_id"].to_pylist()) == ["s-1", "s-2", "s-3"]


def test_multipart_streaming_and_manifest_allowlist(tmp_path):
    manifest = make_demo(tmp_path / "data")
    first = pipeline.build(manifest, tmp_path / "many", part_bytes=600)
    release = Path(first["release"])
    assert first["parquet_files"] > 3
    all_ids = []
    for split in pipeline.SPLITS:
        for batch in pipeline.iter_split_batches(release, split, columns=["sample_id"], batch_size=1):
            assert batch.num_rows <= 1
            all_ids.extend(batch.column("sample_id").to_pylist())
    assert len(all_ids) == len(set(all_ids)) == 8
    assert pipeline.verify(release, deep=True)["decoded_images"] == 6
    unknown = release / "train-extra.parquet"
    unknown.write_bytes(b"extra")
    with pytest.raises(ValueError, match="unlisted"):
        pipeline.verify(release)
    unknown.unlink()
    info = pipeline.read_json(release / "manifest.json")
    info["parts"]["train"][0]["file"] = "../outside.parquet"
    (release / "manifest.json").write_bytes(pipeline.json_bytes(info))
    with pytest.raises(ValueError, match="Invalid Parquet part"):
        pipeline.verify(release)
    with pytest.raises(ValueError, match="Invalid Parquet part"):
        pipeline.split_paths(release, "train")


@pytest.mark.parametrize(
    ("name", "error"),
    [
        ("quality.json", "Quality report"),
        ("review.jsonl", "Review queue"),
        ("review-template.csv", "Review queue"),
    ],
)
def test_rehashing_misleading_sidecars_does_not_validate_them(tmp_path, name, error):
    manifest = make_demo(tmp_path / "incoming")
    base = pipeline.build(
        manifest, tmp_path / "out", "fixture", 0.2, 3, manifest.with_name("fixture_scores.json")
    )
    release = Path(base["release"])
    if name == "quality.json":
        quality = pipeline.read_json(release / name)
        quality["statuses"]["accepted"] += 1
        (release / name).write_bytes(pipeline.json_bytes(quality))
    else:
        (release / name).write_bytes(b"")
    description = pipeline.read_json(release / "manifest.json")
    description["sha256"][name] = pipeline.digest_file(release / name)
    (release / "manifest.json").write_bytes(pipeline.json_bytes(description))
    with pytest.raises(ValueError, match=error):
        pipeline.verify(release)


def test_a_source_change_after_ingestion_aborts_publication(tmp_path):
    path = make_demo(tmp_path / "in")
    output = tmp_path / "out"

    def alter(_):
        (path.parent / "images" / "circle-red.png").write_bytes(b"changed")

    with pytest.raises(ValueError, match="Image changed"):
        pipeline.build(path, output, on_shard_written=alter)
    assert not list((output / "releases").iterdir())
    assert not list(output.glob(".publish-*"))
