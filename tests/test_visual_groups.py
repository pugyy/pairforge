"""Check the tradeoff between compact grouping and split isolation."""

import json
import sys
from itertools import combinations
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from pairforge.benchmark import evaluation_groups
from pairforge.cli import main
from pairforge.images import (
    ImageSignature,
    group_signatures,
    near_duplicate,
    select_split,
    signature,
)
from pairforge.pipeline import build, verify


def test_link_chain_does_not_merge_far_endpoints_or_publish_cross_split_neighbors():
    def gray(bucket, shade):
        key = f"{bucket:08x}" + "b" * 56
        return key, ImageSignature(key, 0, bytes([shade]) * 768, 160, 160)

    signatures = dict((gray(1, 100), gray(2, 104), gray(95, 108)))
    first, bridge, last = signatures
    assert near_duplicate(signatures[first], signatures[bridge])
    assert near_duplicate(signatures[bridge], signatures[last])
    assert not near_duplicate(signatures[first], signatures[last])
    result = group_signatures(signatures, max_isolation_rate=1.0)
    assert result.groups == {first: first, bridge: first, last: last}
    assert result.blocked_by == {bridge: last}
    assert group_signatures(dict(reversed(list(signatures.items()))), max_isolation_rate=1.0) == result
    assert evaluation_groups({first: {first, bridge}, last: {last}}, result.neighbors) == {
        first: {first, bridge, last}
    }


def test_product_colors_are_distinct_and_reports_flag_missing_splits(tmp_path):
    samples = {}
    for i, color in enumerate(("red", "blue", "lime", "black", "orange", "purple")):
        image = Image.new("RGB", (160, 160), "white")
        ImageDraw.Draw(image).rectangle((42, 42, 117, 117), fill=color)
        sig = signature(image)
        samples[sig.pixels] = sig
        if i == 0:
            for count in range(3):
                image.save(tmp_path / f"red-{count}.png", compress_level=count)
    visual = group_signatures(samples)
    assert len(set(visual.groups.values())) == 6
    assert all(not near_duplicate(a, b) for a, b in combinations(samples.values(), 2))
    rows = [
        {
            "sample_id": f"sample-{i}",
            "source": "test",
            "source_image_id": "same",
            "image_path": f"red-{i}.png",
            "caption": f"Description {i}",
        }
        for i in range(3)
    ]
    input_path = tmp_path / "samples.jsonl"
    input_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    result = build(input_path, tmp_path / "output", "rules", None, 3, None)
    quality = json.loads((Path(result["release"]) / "quality.json").read_text())
    assert sum(quality["groups_per_split"].values()) == 1
    assert sum(quality["splits"].values()) == 3
    assert any("Empty published splits" in line for line in quality["split_warnings"])


def test_invalid_split_id_has_a_contract_error():
    for bad in ("", "11111111", "g" * 64, "a" * 65):
        with pytest.raises(ValueError, match="64-character"):
            select_split(bad)


def test_gradient_release_isolates_only_direct_conflicts(tmp_path, monkeypatch, capsys):
    records = []
    for index in range(20):
        image = Image.new("RGB", (160, 160), "white")
        color = (round(255 * index / 19), 40, round(255 * (19 - index) / 19))
        ImageDraw.Draw(image).rectangle((40, 40, 119, 119), fill=color)
        filename = f"tone-{index}.png"
        image.save(tmp_path / filename)
        records.append(
            {
                "sample_id": f"tone-{index}",
                "source": "test",
                "source_image_id": filename,
                "image_path": filename,
                "caption": f"Gradient step {index}",
            }
        )
    manifest = tmp_path / "input.jsonl"
    manifest.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    release = Path(
        build(manifest, tmp_path / "output", "rules", None, 3, None, max_isolation_rate=1.0)["release"]
    )
    rows = [json.loads(line) for line in (release / "audit.jsonl").read_text().splitlines()]
    published = {row["pixel_sha256"]: row for row in rows if row["status"] == "accepted"}
    quarantined = [row for row in rows if row["reason"] == "cross_split_near_duplicate"]
    assert 10 < len(published) < 20
    assert len(published) + len(quarantined) == 20
    for row in quarantined:
        conflict = published[row["cross_split_blocked_by"]]
        assert conflict["split"] != row["split"]
        assert conflict["pixel_sha256"] in row["related_pixel_sha256"]
    for row in published.values():
        assert all(
            other not in published or published[other]["split"] == row["split"]
            for other in row["related_pixel_sha256"]
        )

    strict_out = tmp_path / "gate"
    with pytest.raises(ValueError, match="detected visual families appear"):
        build(manifest, strict_out, "rules", None, 3, None, max_isolation_rate=1.0, min_eval_rows=1)
    assert not (strict_out / "releases").exists()

    args = [
        "pairforge",
        "build",
        str(manifest),
        "--output",
        str(strict_out),
        "--shard-size",
        "3",
        "--max-isolation-rate",
        "1",
        "--eval-size-only",
        "--min-eval-rows",
    ]
    monkeypatch.setattr(sys, "argv", [*args, "2"])
    assert main() == 1
    assert "validation=1" in capsys.readouterr().err
    assert not (strict_out / "releases").exists()

    monkeypatch.setattr(sys, "argv", [*args, "1"])
    assert main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["shards_reused"] > 0 and result["shards_computed"] == 0
    assert result["release_id"] == release.name
    assert verify(Path(result["release"]))["evaluation_status"] == "shared_visual_families"

    default_out = Path(build(manifest, tmp_path / "budgeted", "rules", None, 3, None)["release"])
    quality = json.loads((default_out / "quality.json").read_text())
    change = quality["split_isolation"]
    assert change["initial_isolated_rows"] == len(quarantined)
    assert change["isolated_rows"] <= 2 and change["moved_rows"] > 0
    assert change["eligible_rows"] == len(records)
    assert any("reassigned" in line for line in quality["split_warnings"])


def test_index_is_identical_to_pairwise_oracle():
    import random

    from pairforge.images import visual_neighbors

    rng = random.Random(612)
    signatures = {}
    for index in range(81):
        base = rng.randrange(50, 130)
        rgb = bytearray([base, base + 16, base - 16] * 256)
        for _ in range(index % 12):
            location = rng.randrange(256) * 3
            rgb[location] = rng.randrange(256)
        key = f"{index:064x}"
        signatures[key] = ImageSignature(key, rng.randrange(64), bytes(rgb), 160, 160 + index % 9)
    expected = {key: set() for key in signatures}
    for first, second in combinations(signatures, 2):
        if near_duplicate(signatures[first], signatures[second]):
            expected[first].add(second)
            expected[second].add(first)
    assert any(expected.values())
    assert visual_neighbors(signatures) == expected


def test_loss_budget_keeps_connected_family_without_publishing_cross_split_edges():
    signatures = {}
    for number, shade in [(1, 100), (2, 104), (95, 108)]:
        key = f"{number:08x}" + "b" * 56
        signatures[key] = ImageSignature(key, 0, bytes([shade]) * 768, 160, 160)
    first, bridge, last = signatures
    result = group_signatures(signatures, {first: 8, bridge: 3, last: 1}, max_isolation_rate=0.10)
    assert result == group_signatures(signatures, {first: 8, bridge: 3, last: 1})
    assert result.initially_blocked == {bridge}
    assert result.blocked_by == {}
    assert len(set(result.groups.values())) == 2
    assert result.splits[result.groups[first]] == result.splits[result.groups[last]] == "train"


def test_protected_release_follows_near_neighbors_groups_and_excluded_bridges(tmp_path):
    from pairforge.pipeline import SPLITS, json_bytes, read_audit

    def item(key, color, group=None, level=6):
        path = tmp_path / f"{key}.png"
        with Image.new("RGB", (32, 32), color) as image:
            image.save(path, compress_level=level)
        return {
            "sample_id": key,
            "source": "catalog",
            "source_image_id": key,
            "image_path": path.name,
            "caption": "caption " + key,
            "group_id": group,
        }

    original = tmp_path / "protected.jsonl"
    original.write_bytes(json_bytes(item("ref", (100, 100, 100), "article-1", 0)) + b"\n")
    frozen = build(original, tmp_path / "first")
    reference = Path(frozen["release"])
    incoming = [
        item("new-id", (100, 100, 100)),
        item("near", (104, 104, 104)),
        item("bridge-child", (108, 108, 108)),
        item("group-peer", "red", "article-1"),
        item("other", "blue"),
    ]
    manifest = tmp_path / "new.jsonl"
    manifest.write_bytes(b"".join(json_bytes(row) + b"\n" for row in incoming))
    fixtures = tmp_path / "scores.json"
    # A protected sample must be excluded before model scoring.
    fixtures.write_bytes(json_bytes({"other": 0.8}))
    output = tmp_path / "next"
    result = build(
        manifest,
        output,
        "fixture",
        0.2,
        5,
        fixtures,
        protect=reference,
        protect_splits=SPLITS,
        protect_manifest_sha256=frozen["manifest_sha256"],
    )
    assert result["protected_rows"] == 4 and result["rows_scored_this_run"] == 1
    release = Path(result["release"])
    assert verify(release, protect=reference)["protected_release_verified"] == frozen["release_id"]
    audit = read_audit(release)
    assert [row["reason"] for row in audit] == [
        "protected_pixel",
        "protected_near",
        "protected_family",
        "protected_group",
        "passed",
    ]
    assert audit[2]["protected_match"]["distance"] == 2
    assert audit[2]["protected_match"]["via_pixel_sha256"] == audit[1]["pixel_sha256"]
    assert all(row["score"] is None for row in audit[:4])
    with pytest.raises(ValueError, match="independently provided"):
        build(manifest, output, protect=reference, protect_splits=SPLITS, protect_manifest_sha256="0" * 64)
    with pytest.raises(ValueError, match="independently provided"):
        verify(release, protect=release)
    with pytest.raises(ValueError, match="no accepted rows"):
        build(manifest, output, protect=reference, protect_splits=("validation",))
    with pytest.raises(ValueError, match="stale"):
        decisions = tmp_path / "decision.csv"
        decisions.write_text(
            "sample_id,sample_fingerprint,action,replacement_caption,note\n"
            f"near,{audit[1]['sample_fingerprint']},keep,,\n",
            encoding="utf-8",
        )
        build(manifest, output, protect=reference, protect_splits=SPLITS, reviews_path=decisions)


def test_grouped_allocation_is_order_independent_with_transitive_links(tmp_path):
    from pairforge.demo import make_demo
    from pairforge.pipeline import json_bytes, read_audit

    manifest = make_demo(tmp_path / "in")
    examples = list(map(json.loads, manifest.read_bytes().splitlines()))[:9]
    rows = [row for row in examples if row["sample_id"] != "red-copy"]
    # Red has two captions, each carrying a different upstream group.
    rows[0]["group_id"], rows[1]["group_id"] = "A", "B"
    rows[2]["group_id"], rows[4]["group_id"] = "A", "B"

    def assign(samples):
        manifest.write_bytes(b"".join(json_bytes(row) + b"\n" for row in samples))
        result = build(manifest, tmp_path / "run", require_evaluation=True)
        assert result["evaluation_status"] == "family_disjoint_splits"
        return {row["sample_id"]: row["split"] for row in read_audit(Path(result["release"]))}

    forward = assign(rows)
    assert assign(reversed(rows)) == forward
    assert len({forward[name] for name in ("red-1", "red-2", "blue-wrong", "green-good")}) == 1
    with pytest.raises(ValueError, match="group_id"):
        build(manifest, tmp_path / "run", split_strategy="adaptive")
