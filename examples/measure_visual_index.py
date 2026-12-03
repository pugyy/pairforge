"""Measure dense structural buckets and a sparse control without external data."""

import argparse
import json
import random
import time
from collections import Counter
from itertools import product
from pathlib import Path

from PIL import Image, ImageDraw

from pairforge.images import (
    ImageSignature,
    band_keys,
    group_signatures,
    signature,
    visual_neighbors,
)


def catalog(size: int) -> dict[str, ImageSignature]:
    palette = list(product(range(18, 247, 18), repeat=3))
    random.Random(42).shuffle(palette)
    if not 1 <= size <= len(palette):
        raise ValueError(f"Catalog size must be between 1 and {len(palette)}.")
    results = {}
    for color in palette[:size]:
        with Image.new("RGB", (96, 96), "white") as image:
            ImageDraw.Draw(image).rectangle((24, 24, 71, 71), fill=color)
            item = signature(image)
            results[item.pixels] = item
    return results


def noise(size: int) -> dict[str, ImageSignature]:
    rng = random.Random(42)
    results = {}
    for _ in range(size):
        with Image.frombytes("RGB", (24, 24), rng.randbytes(24 * 24 * 3)) as image:
            item = signature(image)
            results[item.pixels] = item
    return results


def measure(signatures: dict[str, ImageSignature]) -> dict[str, int | float]:
    started = time.perf_counter()
    edges = visual_neighbors(signatures)
    elapsed = time.perf_counter() - started
    buckets = Counter(band for item in signatures.values() for band in band_keys(item.difference_hash))
    before = group_signatures(signatures, max_isolation_rate=1.0)
    after = group_signatures(signatures, max_isolation_rate=0.10)
    return {
        "images": len(signatures),
        "largest_dhash_bucket": max(buckets.values()),
        "direct_visual_edges": sum(map(len, edges.values())) // 2,
        "index_seconds": round(elapsed, 6),
        "compact_groups": len(set(after.groups.values())),
        "isolated_before_budget": len(before.blocked_by),
        "isolated_after_budget": len(after.blocked_by),
        "changed_image_assignments": sum(
            after.splits[after.groups[key]] != before.splits[before.groups[key]] for key in signatures
        ),
        **{f"{split}_retained": sum(
            after.splits[after.groups[key]] == split for key in signatures if key not in after.blocked_by
        ) for split in ("train", "validation", "test")},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=int, default=2000)
    parser.add_argument("--noise", type=int, default=4000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {
        "same_structure": measure(catalog(args.catalog)),
        "noise": measure(noise(args.noise)),
        "scope": "Single binary graph search on generated images; timings exclude signature generation.",
    }
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
