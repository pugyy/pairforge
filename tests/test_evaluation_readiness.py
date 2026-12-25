"""Verify holdout claims and the optional publication gate."""

import random
import sys
from pathlib import Path

import pytest
from PIL import Image

from pairforge.cli import main
from pairforge.evaluation import evaluation_readiness
from pairforge.images import select_split, signature
from pairforge.pipeline import build, json_bytes, read_json, verify


def test_excluded_bridge_still_counts_when_checking_independence():
    def row(group, split, edges, status="accepted"):
        return {"image_group_id": group, "split": split, "related_image_group_ids": edges, "status": status}

    records = [
        row("early", "train", ["bridge"]),
        row("bridge", "train", ["early", "late"], "rejected"),
        row("late", "test", ["bridge"]),
        row("independent", "validation", []),
    ]
    readiness = evaluation_readiness(records)
    assert readiness["status"] == "shared_visual_families"
    assert readiness["shared_visual_families"] == 1
    assert readiness["empty_splits"] == []


@pytest.mark.parametrize(
    ("accepted_split", "status", "empty_splits"),
    [
        (None, "empty_release", ["train", "validation", "test"]),
        ("validation", "no_training_split", ["train", "test"]),
    ],
)
def test_evaluation_without_accepted_training_rows(accepted_split, status, empty_splits):
    rows = [
        {
            "image_group_id": split,
            "split": split,
            "related_image_group_ids": [],
            "status": "accepted" if split == accepted_split else "rejected",
        }
        for split in ("train", "validation", "test")
    ]
    readiness = evaluation_readiness(rows)
    assert readiness["status"] == status
    assert readiness["empty_splits"] == empty_splits


def test_strict_evaluation_gate_rejects_training_only_and_accepts_independent_families(
    tmp_path,
    monkeypatch,
    capsys,
):
    rng = random.Random(2026)
    chosen = {}
    for index in range(100):
        image = Image.frombytes("RGB", (24, 24), rng.randbytes(24 * 24 * 3))
        split = select_split(signature(image).pixels)
        if split in chosen:
            continue
        name = f"sample-{index}.png"
        image.save(tmp_path / name)
        chosen[split] = {
            "sample_id": f"sample-{index}",
            "source": "generated",
            "source_image_id": name,
            "image_path": name,
            "caption": f"Image {index}",
        }
        if len(chosen) == 3:
            break
    assert set(chosen) == {"train", "validation", "test"}
    manifest = tmp_path / "input.jsonl"
    manifest.write_bytes(json_bytes(chosen["train"]) + b"\n")
    output = tmp_path / "out"

    with pytest.raises(ValueError, match="Full evaluation is unavailable"):
        build(manifest, output, "rules", None, 3, None, require_evaluation=True)
    assert not (output / "releases").exists()

    training = build(manifest, output, "rules", None, 3, None)
    assert training["evaluation_status"] == "training_only"
    report = Path(training["release"]) / "report.html"
    assert "Training only." in report.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="Full evaluation is unavailable"):
        build(manifest, output, "rules", None, 3, None, min_eval_rows=1)

    manifest.write_bytes(b"".join(json_bytes(row) + b"\n" for row in chosen.values()))
    strict_output = tmp_path / "size-gate"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pairforge",
            "build",
            str(manifest),
            "--output",
            str(strict_output),
            "--shard-size",
            "3",
            "--min-eval-rows",
            "2",
        ],
    )
    assert main() == 1
    error = capsys.readouterr().err
    assert "at least 2 accepted rows in each" in error
    assert "validation=1, test=1" in error
    assert not (strict_output / "releases").exists()

    result = build(manifest, strict_output, "rules", None, 3, None, min_eval_rows=1)
    assert (result["shards_reused"], result["shards_computed"]) == (1, 0)
    release = Path(result["release"])
    assert verify(release)["evaluation_status"] == "family_disjoint_splits"
    readiness = read_json(release / "quality.json")["evaluation_readiness"]
    assert readiness["shared_visual_families"] == 0
    assert readiness["visual_families_per_split"] == {"train": 1, "validation": 1, "test": 1}


def test_minimum_evaluation_rows_must_be_positive(tmp_path):
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="positive integer"):
        build(tmp_path / "input.jsonl", output, "rules", None, 3, None, min_eval_rows=0)
    assert not output.exists()


@pytest.mark.parametrize("options", [{}, {"min_eval_rows": 1, "require_evaluation": True}])
def test_size_only_requires_an_explicit_floor_and_no_strict_flag(tmp_path, options):
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="Evaluation size only requires"):
        build(tmp_path / "input.jsonl", output, "rules", None, 3, None, eval_size_only=True, **options)
    assert not output.exists()
