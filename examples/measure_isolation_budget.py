"""Compare adaptive isolation and family allocation on 20 linked image families."""

import argparse
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from pairforge.images import signature
from pairforge.pipeline import build, json_bytes, read_json

RATES = (1.0, 0.2, 0.1, 0.0)


def generate(folder: Path) -> Path:
    rng = random.Random(2026)
    rows = []
    structural_hashes: list[int] = []
    for family in range(20):
        while True:
            pattern = [rng.choice((35, 100)) for _ in range(64)]
            image = Image.frombytes("L", (8, 8), bytes(pattern)).resize((80, 80), Image.Resampling.NEAREST)
            h = signature(image).difference_hash
            if all((h ^ previous).bit_count() > 4 for previous in structural_hashes):
                structural_hashes.append(h)
                break
        for tone in range(50):
            item = Image.frombytes("L", (8, 8), bytes(value + 2 * tone for value in pattern))
            key = f"{family:02d}-{tone:02d}"
            path = f"{key}.png"
            item.resize((80, 80), Image.Resampling.NEAREST).save(folder / path)
            rows.append(
                {
                    "sample_id": key,
                    "source": "generated-family-fixture",
                    "source_image_id": key,
                    "image_path": path,
                    "caption": f"Sample {key}",
                }
            )
    manifest = folder / "samples.jsonl"
    manifest.write_bytes(b"".join(json_bytes(row) + b"\n" for row in rows))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cases = {}
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        manifest = generate(folder)
        for policy in (*RATES, "family"):
            rate = policy if isinstance(policy, float) else 0.10
            strategy = "family" if policy == "family" else "adaptive"
            result = build(
                manifest,
                folder / "releases-by-budget",
                "rules",
                None,
                64,
                None,
                max_isolation_rate=rate,
                split_strategy=strategy,
            )
            quality = read_json(Path(result["release"]) / "quality.json")
            cases[str(policy)] = {
                "samples_per_split": quality["splits"],
                "isolation": quality["split_isolation"],
                "evaluation": quality["evaluation_readiness"],
                "computed_shards": result["shards_computed"],
            }
    result_json = json.dumps({"families": 20, "images_per_family": 50, "runs": cases}, indent=2)
    if args.output:
        args.output.write_text(result_json + "\n", encoding="utf-8")
    print(result_json)


if __name__ == "__main__":
    main()
