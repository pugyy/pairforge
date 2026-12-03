"""Read one training batch from a PairForge release with PyTorch."""
import argparse
from io import BytesIO
from pathlib import Path

import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from pairforge.pipeline import SPLITS, verify


class ImageTextParquet(Dataset):
    def __init__(self, shard):
        self.records = pq.read_table(shard, columns=["sample_id", "image", "caption"])

    def __len__(self):
        return self.records.num_rows

    def __getitem__(self, index):
        row = {name: self.records[name][index].as_py() for name in self.records.column_names}
        with Image.open(BytesIO(row["image"])) as image:
            pixels = image.convert("RGB").resize((64, 64)).tobytes()
        tensor = torch.frombuffer(bytearray(pixels), dtype=torch.uint8)
        return {
            "sample_id": row["sample_id"], "caption": row["caption"],
            "pixel_values": tensor.reshape(64, 64, 3).permute(2, 0, 1).float() / 255,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("release", type=Path)
    parser.add_argument("--split", default="train", choices=SPLITS)
    options = parser.parse_args()
    verify(options.release)
    dataset = ImageTextParquet(options.release / f"{options.split}.parquet")
    batch = next(iter(DataLoader(dataset, batch_size=2)), None)
    if batch is None:
        raise SystemExit(f"No samples in {options.split}.")
    print(f'{options.split}: ids={batch["sample_id"]} shape={tuple(batch["pixel_values"].shape)}')


if __name__ == "__main__":
    main()
