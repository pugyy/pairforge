"""Pinned optional CLIP scoring with bounded preprocessing and truncation audit."""

from io import BytesIO
from typing import Any

from PIL import Image

from .common import valid_score
from .images import display_rgb
from .ingestion import FORMATS, checked_payload

CLIP_MODEL = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
CLIP_PROFILE = "clip/exif-white+fixed-text+unique-images/v2"
CLIP_BATCH = 16


class Scorer:
    def __init__(self, mode: str, fixture_scores: dict[str, float] | None = None):
        self.mode = mode
        self.fixture_scores = fixture_scores or {}
        self.truncated: list[bool] = []
        if mode not in ("rules", "fixture", "clip"):
            raise ValueError(f"Unknown scorer: {mode}")
        if mode == "clip":
            try:
                import torch
                from transformers import CLIPModel, CLIPProcessor
            except ImportError as exc:
                raise ValueError(
                    "Install the optional model dependencies: uv sync --locked --extra clip"
                ) from exc
            self.torch = torch
            self.processor: Any = CLIPProcessor.from_pretrained(
                CLIP_MODEL, revision=CLIP_REVISION, use_fast=False
            )
            self.model = CLIPModel.from_pretrained(CLIP_MODEL, revision=CLIP_REVISION).eval()

    def score(self, rows: list[dict[str, Any]]) -> list[float | None]:
        self.truncated = [False] * len(rows)
        if self.mode == "rules":
            return [None] * len(rows)
        if self.mode == "fixture":
            missing = [row["sample_id"] for row in rows if row["sample_id"] not in self.fixture_scores]
            if missing:
                raise ValueError(f"No fixture score for: {missing}")
            values = [self.fixture_scores[row["sample_id"]] for row in rows]
            if not all(map(valid_score, values)):
                raise ValueError("Fixture scores must be numbers in [-1, 1].")
            return [float(value) for value in values]

        results: list[float | None] = []
        for start in range(0, len(rows), CLIP_BATCH):
            values, flags = self._clip_batch(rows[start : start + CLIP_BATCH])
            results.extend(values)
            self.truncated[start : start + len(flags)] = flags
        return results

    def _clip_batch(self, rows: list[dict[str, Any]]) -> tuple[list[float], list[bool]]:
        # Normalize one full-resolution image at a time. Keep only CLIP-sized
        # tensors and reuse them for multiple captions of the same pixel content.
        indices = []
        unique: dict[str, int] = {}
        tensors: list[Any] = []
        for row in rows:
            key = row["pixel_sha256"]
            if key not in unique:
                with Image.open(BytesIO(checked_payload(row)), formats=FORMATS) as opened:
                    with display_rgb(opened) as rgb:
                        item = self.processor.image_processor(images=rgb, return_tensors="pt")
                unique[key] = len(tensors)
                tensors.append(item["pixel_values"])
            indices.append(unique[key])
        texts = [row["caption"] for row in rows]
        tokenizer = self.processor.tokenizer
        limit = self.model.config.text_config.max_position_embeddings
        lengths = tokenizer(texts, padding=False, truncation=False, verbose=False)["input_ids"]
        flags = [len(ids) > limit for ids in lengths]
        tokens = tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=limit,
            return_tensors="pt",
        )
        with self.torch.inference_mode():
            image_features = self.model.get_image_features(pixel_values=self.torch.cat(tensors))
            text_features = self.model.get_text_features(**tokens)
            normalize = self.torch.nn.functional.normalize
            pairs = (normalize(image_features, dim=-1)[indices] * normalize(text_features, dim=-1)).sum(
                dim=-1
            )
        return [round(float(value), 6) for value in pairs.tolist()], flags
