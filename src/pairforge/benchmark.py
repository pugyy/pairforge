"""Download a pinned SugarCrepe slice and measure caption screening."""

import math
import random
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, quantiles
from typing import Any
from urllib.request import urlopen

from .common import dataset_staging, digest, digest_file, json_bytes, parse_json, read_json, write_atomic
from .pipeline import verify_with_audit

REVISION = "0047054b243992f0fad63d6f64f7544862daf846"
CAPTIONS = f"https://raw.githubusercontent.com/RAIVNLab/sugar-crepe/{REVISION}/data/replace_obj.json"
ScoredSample = tuple[str, float, bool]
IMAGES = "https://s3.amazonaws.com/images.cocodataset.org/val2017/"


def fetch_bytes(url: str) -> bytes:
    from time import sleep

    def request() -> bytes:
        with urlopen(url, timeout=20) as response:
            data = response.read(12_000_001)
        if len(data) > 12_000_000:
            raise ValueError(f"Download exceeds 12 MB: {url}")
        return data

    for delay in (1, 2):
        try:
            return request()
        except OSError:
            sleep(delay)
    return request()


def fetch_benchmark(target: Path, pairs: int, seed: int) -> dict[str, str | int]:
    if type(pairs) is not int or not 4 <= pairs <= 500:
        raise ValueError("Select between 4 and 500 distinct benchmark pairs.")
    if type(seed) is not int:
        raise ValueError("The benchmark seed must be an integer.")
    manifest, labels = target / "samples.jsonl", target / "benchmark.json"
    if manifest.is_file() and labels.is_file():
        _verify_download(target, pairs, seed)
    else:
        with dataset_staging(target) as stage:
            _download(stage, pairs, seed)
    return {"manifest": str(manifest), "labels": str(labels), "pairs": pairs, "samples": 2 * pairs}


def _verify_download(target: Path, pairs: int, seed: int) -> None:
    metadata = read_json(target / "benchmark.json")
    if (
        not isinstance(metadata, dict)
        or metadata.get("source_url") != CAPTIONS
        or metadata.get("pairs") != pairs
        or metadata.get("seed") != seed
        or metadata.get("input_sha256") != digest_file(target / "samples.jsonl")
        or not isinstance(metadata.get("labels"), dict)
        or len(metadata["labels"]) != pairs * 2
    ):
        raise ValueError("Different or edited benchmark. Choose an empty dataset directory.")
    verified: dict[str, str] = {}
    images = target / "images"
    for label in metadata["labels"].values():
        filename = label.get("image") if isinstance(label, dict) else None
        if not isinstance(filename, str) or not re.fullmatch(r"[0-9]{12}\.jpg", filename):
            raise ValueError("Invalid filename in cached benchmark.")
        path = images / filename
        if filename not in verified:
            if not path.is_file() or not path.resolve().is_relative_to(target.resolve()):
                raise ValueError("Missing or external cached benchmark image.")
            verified[filename] = digest_file(path)
        if verified[filename] != label.get("image_sha256"):
            raise ValueError("Cached benchmark image changed. Choose an empty dataset directory.")
    if len(verified) != pairs:
        raise ValueError("Unexpected image count in cached benchmark.")


def _download(target: Path, pairs: int, seed: int) -> None:
    images = target / "images"
    source_bytes = fetch_bytes(CAPTIONS)
    entries = parse_json(source_bytes)
    if not isinstance(entries, dict) or not all(isinstance(key, str) and key.isdecimal() for key in entries):
        raise ValueError("Malformed benchmark caption index.")
    pool = sorted(entries.items(), key=lambda item: int(item[0]))
    rng = random.Random(seed)
    rng.shuffle(pool)
    chosen: dict[str, tuple[str, dict[str, Any]]] = {}
    for key, item in pool:
        if not isinstance(item, dict) or not all(
            isinstance(item.get(key), str) and item[key].strip()
            for key in ("filename", "caption", "negative_caption")
        ):
            raise ValueError("Incomplete image or caption in benchmark.")
        filename = item["filename"]
        if not re.fullmatch(r"[0-9]{12}\.jpg", filename):
            raise ValueError("Unexpected COCO filename from benchmark.")
        chosen.setdefault(filename, (key, item))
        if len(chosen) == pairs:
            break
    if len(chosen) < pairs:
        raise ValueError("Not enough distinct images in the source benchmark.")

    def download(filename):
        from io import BytesIO

        from PIL import Image

        path = images / filename
        payload = fetch_bytes(IMAGES + filename)
        with Image.open(BytesIO(payload), formats=("JPEG",)) as image:
            if image.width * image.height > 16_000_000:
                raise ValueError("Unexpected benchmark image dimensions.")
            image.load()
        write_atomic(path, payload)
        return filename, digest(payload)

    with ThreadPoolExecutor(max_workers=6) as executor:
        image_hashes = dict(executor.map(download, chosen))
    manifest_rows = []
    labels = {}
    for filename, (key, item) in chosen.items():
        for field, suffix, mismatch in (("caption", "match", False), ("negative_caption", "mismatch", True)):
            sample_id = f"replace-obj-{key}-{suffix}"
            manifest_rows.append(
                {
                    "sample_id": sample_id,
                    "source": "sugarcrepe-replace-obj",
                    "source_image_id": filename,
                    "image_path": f"images/{filename}",
                    "caption": item[field],
                }
            )
            labels[sample_id] = {
                "image": filename,
                "mismatch": mismatch,
                "image_sha256": image_hashes[filename],
            }
    manifest_path = target / "samples.jsonl"
    write_atomic(manifest_path, b"".join(json_bytes(row) + b"\n" for row in manifest_rows))
    write_atomic(
        target / "benchmark.json",
        json_bytes(
            {
                "benchmark": "SugarCrepe/replace_obj",
                "source_url": CAPTIONS,
                "source_sha256": digest(source_bytes),
                "image_source": IMAGES,
                "pairs": pairs,
                "seed": seed,
                "labels": labels,
                "input_sha256": digest(manifest_path.read_bytes()),
            }
        ),
    )


def confusion(rows: list[ScoredSample], threshold: float) -> dict[str, int | float]:
    true_positive = sum(score < threshold and bad for _, score, bad in rows)
    false_positive = sum(score < threshold and not bad for _, score, bad in rows)
    false_negative = sum(score >= threshold and bad for _, score, bad in rows)
    true_negative = len(rows) - true_positive - false_positive - false_negative
    denominator = 2 * true_positive + false_positive + false_negative
    return dict(
        tp=true_positive,
        fp=false_positive,
        fn=false_negative,
        tn=true_negative,
        precision=true_positive / (true_positive + false_positive) if true_positive + false_positive else 0,
        recall=true_positive / (true_positive + false_negative) if true_positive + false_negative else 0,
        f1=(2 * true_positive / denominator) if denominator else 0,
    )


def wilson95(successes: int | float, count: int | float) -> list[float] | None:
    if not count:
        return None
    z = 1.959963984540054
    share = successes / count
    scale = 1 + z * z / count
    center = (share + z * z / (2 * count)) / scale
    radius = z * math.sqrt((share * (1 - share) + z * z / (4 * count)) / count) / scale
    return [max(0.0, center - radius), min(1.0, center + radius)]


def random_tail(found: int, budget: int, positives: int, total: int) -> float:
    low = max(found, budget - (total - positives))
    high = min(positives, budget)
    return sum(
        math.comb(positives, n) * math.comb(total - positives, budget - n) for n in range(low, high + 1)
    ) / math.comb(total, budget)


def grouped_precision_interval(
    groups: list[list[ScoredSample]],
    threshold: float,
    seed: int,
    trials: int = 2000,
) -> dict[str, Any]:
    """Resample complete image groups to preserve within-image dependence."""
    rng = random.Random(seed)
    counts = [
        (
            sum(score < threshold and bad for _, score, bad in group),
            sum(score < threshold for _, score, _ in group),
        )
        for group in groups
    ]
    all_samples = []
    for _ in range(trials):
        sampled = rng.choices(counts, k=len(counts))
        predicted = sum(total for _, total in sampled)
        if predicted:
            all_samples.append(sum(tp for tp, _ in sampled) / predicted)
    bounds = None
    if len(all_samples) >= 2:
        percentiles = quantiles(all_samples, n=40, method="inclusive")
        bounds = [percentiles[0], percentiles[-1]]
    return {"estimate_interval": bounds, "resamples": trials, "valid_resamples": len(all_samples)}


def evaluation_groups(
    images_by_group: dict[str, set[str]],
    edges: dict[str, set[str]],
) -> dict[str, set[str]]:
    """Keep neighboring compact groups together for calibration versus holdout."""
    merged: dict[str, set[str]] = {}
    visited: set[str] = set()
    for key in sorted(images_by_group):
        if key in visited:
            continue
        pending = [key]
        members: set[str] = set()
        while pending:
            group = pending.pop()
            if group in visited:
                continue
            visited.add(group)
            members.update(images_by_group[group])
            pending.extend(edges.get(group, set()) & (images_by_group.keys() - visited))
        merged[key] = members
    return merged


def evaluate(release: Path, label_path: Path, budget: int, seed: int) -> dict[str, Any]:
    _, audit = verify_with_audit(release)
    labels = read_json(label_path)
    if (
        not isinstance(labels, dict)
        or not isinstance(labels.get("labels"), dict)
        or not isinstance(labels.get("benchmark"), str)
        or type(labels.get("seed")) is not int
        or not isinstance(labels.get("input_sha256"), str)
    ):
        raise ValueError("Malformed benchmark labels. Use the benchmark.json generated with this dataset.")
    if type(budget) is not int or type(seed) is not int:
        raise ValueError("Budget and seed must be integers.")
    manifest = read_json(release / "manifest.json")
    if manifest["config"]["scorer"] != "clip" or "reviews_sha256" in manifest["config"]:
        raise ValueError("Benchmark evaluation requires an untouched CLIP scoring release.")
    if manifest["config"]["input_manifest_sha256"] != labels["input_sha256"]:
        raise ValueError("These labels belong to a different input manifest.")
    by_hash: dict[str, list[ScoredSample]] = defaultdict(list)
    by_visual_group: dict[str, set[str]] = defaultdict(set)
    visual_edges: dict[str, set[str]] = defaultdict(set)
    declared = labels["labels"]
    seen = set()
    for row in audit:
        label = declared.get(row["sample_id"])
        if not isinstance(label, dict) or row["sample_id"] in seen or row["score"] is None:
            raise ValueError("Benchmark requires exactly one model score for each labeled row.")
        actual_hash = row["image_sha256"]
        if type(label.get("mismatch")) is not bool:
            raise ValueError("Each mismatch label must be a boolean.")
        if label.get("image_sha256") != actual_hash or label.get("image") != row["source_image_id"]:
            raise ValueError("Benchmark image does not match its labels.")
        by_hash[actual_hash].append((row["sample_id"], row["score"], label["mismatch"]))
        group = row.get("image_group_id") or actual_hash
        by_visual_group[group].add(actual_hash)
        visual_edges[group].update(row.get("related_image_group_ids", ()))
        seen.add(row["sample_id"])
    if seen != declared.keys() or len(by_hash) < 4:
        raise ValueError("Benchmark requires at least four labeled image groups.")
    if any(len(group) != 2 or {row[2] for row in group} != {True, False} for group in by_hash.values()):
        raise ValueError("Each benchmark group needs one match and one mismatch.")

    rng = random.Random(seed)
    by_visual_group = evaluation_groups(by_visual_group, visual_edges)
    groups = sorted(by_visual_group)
    if len(groups) < 4:
        raise ValueError("Benchmark requires at least four separate visual groups.")
    rng.shuffle(groups)
    cut = len(groups) // 2
    calibration_keys = [key for group in groups[:cut] for key in sorted(by_visual_group[group])]
    test_keys = [key for group in groups[cut:] for key in sorted(by_visual_group[group])]
    calibration = [row for key in calibration_keys for row in by_hash[key]]
    testing = [row for key in test_keys for row in by_hash[key]]
    if not 1 <= budget <= len(testing):
        raise ValueError(f"Review budget must be in [1, {len(testing)}].")
    thresholds = sorted({-1.0, *(min(1.0, math.nextafter(score, math.inf)) for _, score, _ in calibration)})
    threshold = max(thresholds, key=lambda value: (confusion(calibration, value)["f1"], -value))
    low_scores = sorted(testing, key=lambda row: (row[1], row[0]))[:budget]
    baseline = [sum(row[2] for row in rng.sample(testing, budget)) for _ in range(100)]
    correct_pairs = sum(
        next(row[1] for row in by_hash[key] if not row[2]) > next(row[1] for row in by_hash[key] if row[2])
        for key in test_keys
    )
    holdout = confusion(testing, threshold)
    found = sum(row[2] for row in low_scores)
    independent_groups = len(test_keys) == len(groups) - cut
    return {
        "benchmark": labels["benchmark"],
        "dataset_seed": labels["seed"],
        "evaluation_seed": seed,
        "model": manifest["config"].get("model"),
        "model_revision": manifest["config"].get("model_revision"),
        "calibration_groups": cut,
        "holdout_groups": len(groups) - cut,
        "pairs_ordered_correctly": correct_pairs,
        "holdout_pairs": len(test_keys),
        "pair_accuracy": correct_pairs / len(test_keys),
        "pair_accuracy_wilson95_if_separate_groups": (
            wilson95(correct_pairs, len(test_keys)) if independent_groups else None
        ),
        "random_pair_order_one_sided_p_if_separate_groups": (
            sum(math.comb(len(test_keys), k) for k in range(correct_pairs, len(test_keys) + 1))
            / 2 ** len(test_keys)
            if independent_groups
            else None
        ),
        "threshold_selected_on_calibration": threshold,
        "holdout_at_calibrated_threshold": holdout,
        "holdout_precision_group_bootstrap95": grouped_precision_interval(
            [
                [row for key in sorted(by_visual_group[group]) for row in by_hash[key]]
                for group in groups[cut:]
            ],
            threshold,
            seed + 1,
        ),
        "holdout_precision_wilson95_iid_approximation": wilson95(
            holdout["tp"], holdout["tp"] + holdout["fp"]
        ),
        "review_budget": budget,
        "model_ranked_mismatches": found,
        "random_top_k_one_sided_p_on_fixed_pool": random_tail(
            found, budget, sum(row[2] for row in testing), len(testing)
        ),
        "random_mismatches_mean_100_trials": mean(baseline),
        "note": (
            "Balanced benchmark pairs. The top-k p-value is conditional on this fixed pool. "
            "The precision Wilson interval treats decisions as independent and is approximate for paired images. "
            "Results do not establish transfer of the threshold or a production error rate."
        ),
    }
