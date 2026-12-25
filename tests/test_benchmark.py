"""Statistical checks with known answers and dependent labels."""

import pytest

from pairforge.benchmark import (
    confusion,
    grouped_precision_interval,
    random_tail,
    wilson95,
)


def test_audit_statistics():
    lower, upper = wilson95(26, 40)
    assert (lower, upper) == pytest.approx((0.4950588, 0.7786547))
    assert random_tail(17, 20, 32, 64) == pytest.approx(0.000155514839)
    assert confusion([("bad", 0.2, True), ("good", 0.5, False)], 0.30)["f1"] == 1.0


def test_precision_resamples_whole_image_groups():
    groups = [
        [("bad-1", 0.2, True), ("good-1", 0.15, False)],
        [("bad-2", 0.1, True), ("good-2", 0.19, False)],
    ]
    result = grouped_precision_interval(groups, 0.25, seed=42, trials=100)
    assert result == {"estimate_interval": [0.5, 0.5], "valid_resamples": 100, "resamples": 100}
    zero = grouped_precision_interval(groups, 0.05, seed=42, trials=100)
    assert zero["estimate_interval"] is None


def test_download_stages_inputs_and_reuses_only_intact_datasets(tmp_path, monkeypatch):
    import json
    from io import BytesIO
    from pathlib import Path

    from PIL import Image

    from pairforge import benchmark

    monkeypatch.chdir(tmp_path)
    target = Path("relative/benchmark")
    index = {
        str(number): {
            "filename": f"{number:012}.jpg",
            "caption": f"object {number}",
            "negative_caption": f"another object {number}",
        }
        for number in range(4)
    }

    def download(url):
        if url == benchmark.CAPTIONS:
            return json.dumps(index).encode()
        output = BytesIO()
        Image.new("RGB", (10, 10), (int(url[-5]) * 50, 0, 0)).save(output, "JPEG")
        return output.getvalue()

    monkeypatch.setattr(benchmark, "fetch_bytes", download)
    first = benchmark.fetch_benchmark(target, 4, 12)
    assert first["samples"] == 8
    assert len(list((target / "images").iterdir())) == 4
    monkeypatch.setattr(benchmark, "fetch_bytes", lambda url: pytest.fail("unexpected download"))
    assert benchmark.fetch_benchmark(target, 4, 12) == first
    with pytest.raises(ValueError, match="Different or edited"):
        benchmark.fetch_benchmark(target, 4, 99)
    photo = next((target / "images").iterdir())
    photo.write_bytes(b"replaced")
    with pytest.raises(ValueError, match="image changed"):
        benchmark.fetch_benchmark(target, 4, 12)
    assert photo.read_bytes() == b"replaced"
    manifest = target / "samples.jsonl"
    manifest.write_bytes(b"private manifest")
    with pytest.raises(ValueError, match="Different or edited"):
        benchmark.fetch_benchmark(target, 4, 12)
    assert manifest.read_bytes() == b"private manifest"


def test_generation_never_clobbers_existing_inputs(tmp_path, monkeypatch):
    from pairforge import benchmark
    from pairforge.demo import make_demo

    def interrupted(url):
        raise OSError("network interrupted")

    monkeypatch.setattr(benchmark, "fetch_bytes", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        benchmark.fetch_benchmark(tmp_path, 4, 1)
    assert not list(tmp_path.iterdir())
    images = tmp_path / "images"
    images.mkdir()
    photo = images / "circle-red.png"
    photo.write_bytes(b"original")
    with pytest.raises(ValueError, match="empty dataset"):
        make_demo(tmp_path)
    with pytest.raises(ValueError, match="empty dataset"):
        benchmark.fetch_benchmark(tmp_path, 4, 1)
    assert photo.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [images]
