"""Prevent repeated reads and oversized Arrow batches during publication."""
from collections import Counter

import pyarrow.parquet as pq

from pairforge import pipeline


def test_oversized_publication_image_is_read_once_and_written_in_separate_batches(tmp_path, monkeypatch):
    reads = Counter()
    large = b"a" * 64
    small = b"b" * 5

    def read(row):
        reads[row["_path"]] += 1
        return large if row["_path"] == "same-image" else small

    def record(number, path):
        return dict(
            sample_id=f"s-{number}", source="test", source_image_id=path,
            image_sha256=pipeline.digest(large if path == "same-image" else small),
            pixel_sha256="a" * 64, image_group_id="a" * 64,
            image_width=10, image_height=10, caption=f"Caption {number}", score=None, _path=path, image_path=path, line=number,
        )

    monkeypatch.setattr(pipeline, "checked_payload", read)
    monkeypatch.setattr(pipeline, "PARQUET_BATCH_BYTES", 16)
    destination = tmp_path / "shard.parquet"
    pipeline.write_split(
        destination, [record(1, "same-image"), record(2, "different"), record(3, "same-image")],
        pipeline.PublicationImages(limit=16),
    )
    assert reads == {"same-image": 1, "different": 1}
    file = pq.ParquetFile(destination)
    assert file.metadata.num_row_groups == 3
    assert sorted(file.read()["sample_id"].to_pylist()) == ["s-1", "s-2", "s-3"]
