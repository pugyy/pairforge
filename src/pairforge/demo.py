"""Generate a tiny fixture without downloads or production data."""

import json
from pathlib import Path

from PIL import Image, ImageDraw

from .common import dataset_staging


def make_demo(target: Path) -> Path:
    with dataset_staging(target) as stage:
        _generate(stage)
    return target / "samples.jsonl"


def _generate(target: Path) -> None:
    manifest = target / "samples.jsonl"
    images = target / "images"
    specs = [
        ("circle-red", "red", "circle"),
        ("square-blue", "blue", "square"),
        ("triangle-green", "green", "triangle"),
        ("circle-orange", "orange", "circle"),
        ("square-purple", "purple", "square"),
        ("triangle-black", "black", "triangle"),
    ]
    for name, color, shape in specs:
        canvas = Image.new("RGB", (160, 160), "white")
        draw = ImageDraw.Draw(canvas)
        if shape == "circle":
            draw.ellipse((25, 25, 135, 135), fill=color)
        elif shape == "square":
            draw.rectangle((25, 25, 135, 135), fill=color)
        else:
            draw.polygon([(80, 20), (25, 135), (135, 135)], fill=color)
        canvas.save(images / f"{name}.png")

    (images / "broken.png").write_bytes(b"intentionally broken image")
    records = [
        ("red-1", "circle-red", "A red circle on white."),
        ("red-2", "circle-red", "A scarlet disk centered on a white background."),
        ("red-copy", "circle-red", "  A RED circle on white. "),
        ("blue-wrong", "square-blue", "A green triangle on white."),
        ("blue-good", "square-blue", "A blue square on white."),
        ("green-good", "triangle-green", "A green triangle on white."),
        ("orange-good", "circle-orange", "An orange circle on white."),
        ("purple-good", "square-purple", "A purple square on white."),
        ("black-good", "triangle-black", "A black triangle on white."),
        ("empty", "triangle-green", "  "),
        ("missing", "not-present", "A sample with a missing image."),
        ("broken", "broken", "A sample with unreadable image data."),
    ]
    with manifest.open("w", encoding="utf-8") as output:
        for sample_id, image_id, description in records:
            output.write(
                json.dumps(
                    {
                        "sample_id": sample_id,
                        "source": "pairforge-generated",
                        "source_image_id": image_id,
                        "image_path": f"images/{image_id}.png",
                        "caption": description,
                    }
                )
                + "\n"
            )
    scores = {
        sample_id: (0.05 if sample_id == "blue-wrong" else 0.80)
        for sample_id, _, description in records
        if description.strip()
    }
    (target / "fixture_scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
