"""Read a bounded training batch from one or many PairForge Parquet parts."""

import argparse
from io import BytesIO
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from pairforge.images import display_rgb
from pairforge.pipeline import SPLITS, split_paths, verify
from pairforge.storage import file_batches


class ImageTextParquet(IterableDataset):
    def __init__(self, release: Path, split: str):
        self.parts = split_paths(release, split)

    def __iter__(self):
        worker = get_worker_info()
        # Each worker gets a disjoint set of files, including after repartitioning.
        parts = self.parts if worker is None else self.parts[worker.id :: worker.num_workers]
        for part in parts:
            for batch in file_batches(part, columns=["sample_id", "image", "caption"], batch_size=8):
                for row in batch.to_pylist():
                    with Image.open(BytesIO(row["image"])) as image, display_rgb(image) as rgb:
                        pixels = rgb.resize((64, 64)).tobytes()
                    tensor = torch.frombuffer(bytearray(pixels), dtype=torch.uint8)
                    yield {
                        "sample_id": row["sample_id"],
                        "caption": row["caption"],
                        "pixel_values": tensor.reshape(64, 64, 3).permute(2, 0, 1).float() / 255,
                    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("release", type=Path)
    parser.add_argument("--split", default="train", choices=SPLITS)
    options = parser.parse_args()
    verify(options.release)
    dataset = ImageTextParquet(options.release, options.split)
    batch = next(iter(DataLoader(dataset, batch_size=2)), None)
    if batch is None:
        raise SystemExit(f"No samples in {options.split}.")
    print(f"{options.split}: ids={batch['sample_id']} shape={tuple(batch['pixel_values'].shape)}")


if __name__ == "__main__":
    main()
