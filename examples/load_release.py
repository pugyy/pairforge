"""Verify all parts and decode the first available pair from any split."""

import argparse
from io import BytesIO
from pathlib import Path

from PIL import Image

from pairforge.images import display_rgb
from pairforge.pipeline import SPLITS, iter_split_batches, verify


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("release", type=Path)
    parser.add_argument("--manifest-sha256")
    args = parser.parse_args()
    verify(args.release, args.manifest_sha256)
    for split in SPLITS:
        batches = iter_split_batches(args.release, split, batch_size=1)
        batch = next(batches, None)
        if batch is None:
            continue
        sample = batch.to_pylist()[0]
        with Image.open(BytesIO(sample["image"])) as image, display_rgb(image) as rgb:
            print(f"{split}: {sample['sample_id']}, {rgb.size}, {sample['caption']}")
        return
    raise SystemExit("No published samples found.")


if __name__ == "__main__":
    main()
