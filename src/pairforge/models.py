"""Optional CLIP scoring and a deterministic scorer for the bundled fixture."""

CLIP_MODEL = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"


class Scorer:
    def __init__(self, mode, fixture_scores=None):
        self.mode = mode
        self.fixture_scores = fixture_scores
        if mode == "clip":
            try:
                import torch
                from transformers import CLIPModel, CLIPProcessor
            except ImportError as exc:
                raise ValueError("Install the optional model dependencies: uv sync --extra clip") from exc
            self.torch = torch
            self.processor = CLIPProcessor.from_pretrained(CLIP_MODEL, revision=CLIP_REVISION, use_fast=False)
            self.model = CLIPModel.from_pretrained(CLIP_MODEL, revision=CLIP_REVISION).eval()

    def score(self, rows):
        if self.mode == "rules":
            return [None] * len(rows)
        if self.mode == "fixture":
            missing = [row["sample_id"] for row in rows if row["sample_id"] not in self.fixture_scores]
            if missing:
                raise ValueError(f"No fixture score for: {missing}")
            return [float(self.fixture_scores[row["sample_id"]]) for row in rows]

        from io import BytesIO

        from PIL import Image

        from .pipeline import checked_payload

        images = []
        for row in rows:
            with Image.open(BytesIO(checked_payload(row))) as opened:
                images.append(opened.convert("RGB"))
        inputs = self.processor(
            images=images,
            text=[row["caption"] for row in rows],
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        with self.torch.inference_mode():
            output = self.model(**inputs)
            image_features = self.torch.nn.functional.normalize(output.image_embeds, dim=-1)
            text_features = self.torch.nn.functional.normalize(output.text_embeds, dim=-1)
            pairs = (image_features * text_features).sum(dim=-1)
        return [round(float(value), 6) for value in pairs.tolist()]
