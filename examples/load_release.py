"""Decode a published image/caption pair with Arrow and Pillow."""
import argparse
from io import BytesIO
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from pairforge.pipeline import SPLITS, verify

parser = argparse.ArgumentParser()
parser.add_argument("release", type=Path)
args = parser.parse_args()
verify(args.release)
for split in SPLITS:
    parquet = pq.ParquetFile(args.release / f"{split}.parquet")
    batch = next(parquet.iter_batches(batch_size=1), None)
    if batch is not None:
        sample = batch.to_pylist()[0]
        with Image.open(BytesIO(sample["image"])) as image:
            image.load()
            print(f'{split}: {sample["sample_id"]}, {image.size}, {sample["caption"]}')
        break
else:
    raise SystemExit("No published samples found.")
