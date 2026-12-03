# PairForge

**Build auditable image–text training datasets from a JSONL manifest.**

PairForge validates image–caption pairs, checks for visual overlap between data splits, and publishes versioned Parquet datasets with row-level audit records. Add CLIP scoring and human review when caption quality matters. Resume interrupted scoring runs without recomputing committed shards.

[![PairForge checks](https://github.com/pugyy/pairforge/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/pugyy/pairforge/actions/workflows/check.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

[中文文档](docs/README.zh-CN.md) · [Quickstart](#quickstart) · [Use your own data](#use-your-own-data) · [Public benchmark](#public-benchmark)

## What PairForge does

| Capability | What you get |
| --- | --- |
| **Inspect data before training** | Validate images and manifests, guard image dimensions, and log a reason for each rejected row. |
| **Control visual overlap** | Remove exact duplicate pairs, group near-duplicate images, and report detected families shared across splits. |
| **Score and review captions** | Use the optional CLIP scorer, export a CSV review queue, and apply decisions tied to sample fingerprints. |
| **Resume and compare builds** | Reuse committed scoring shards after interruption or review, then compare releases with `pairforge diff`. |
| **Verify releases** | Check SHA-256 file checksums and cross-check published rows against the audit. Run scoring locally or with Ray Data. |

```mermaid
flowchart LR
    Input["Images + JSONL"] --> Check["Validate & deduplicate"]
    Check --> Split["Group & split"]
    Split --> Score["Score in shards"]
    Score --> Release["Publish & verify"]
    Score --> Review["Review CSV"]
    Review --> Release
    Release --> Output["Parquet + audit + HTML"]
```

## Quickstart

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). From a terminal:

```sh
git clone https://github.com/pugyy/pairforge.git
cd pairforge
uv sync --locked --python 3.12
uv run --locked python examples/workflow.py --output demo-output/quickstart
```

The demo uses generated images and fixed scores. It interrupts a scoring run, checks recovery against a clean run, and applies a review decision. The terminal prints the HTML report locations. The example also writes `summary.json` and `version-diff.json` under the output directory. Choose a fresh output directory when repeating the demo.

## Use your own data

Save one JSON object per line in `data/samples.jsonl`. Set image paths relative to the manifest directory.

```json
{"sample_id":"bike-001","source":"catalog","source_image_id":"photo-001","image_path":"images/photo-001.jpg","caption":"A red bicycle next to a wall."}
```

```sh
uv run --locked pairforge build data/samples.jsonl --output demo-output/dataset
```

Copy the `release` path from the JSON result, then verify or load it:

```sh
uv run --locked pairforge verify "<release-path>"
uv run --locked python examples/load_release.py "<release-path>"
```

| In each release | Purpose |
| --- | --- |
| `train.parquet`, `validation.parquet`, `test.parquet` | Accepted rows with image bytes, dimensions, captions, and available scores. |
| `manifest.json`, `audit.jsonl` | Build settings, file checksums, and row-level decisions. |
| `quality.json`, `report.html` | Review counts, split coverage, visual isolation, and evaluation readiness. |
| `review.jsonl`, `review-template.csv` | Pending items and a template for review decisions. |

To apply edits, fill in `keep`, `reject`, or `correct` in the CSV and rerun the original build with `--reviews <csv-path>`. For `correct`, supply a replacement caption. Reuse the original output directory to retain scoring checkpoints. Run `pairforge diff <before> <after>` to compare the releases.

## Evaluation splits

Use `--require-evaluation` to require nonempty train, validation, and test splits, with detected visual families confined to one split. Use `--min-eval-rows N` to also require at least N accepted rows in each holdout. Add `--eval-size-only` for workflows that allow shared families and only need a row-count gate. The report still records any overlap. See [evaluation and quality reports](docs/evaluation.md).

## Public benchmark

The SugarCrepe/COCO example scores matching captions and hard negatives. It keeps image groups together when separating threshold calibration from holdout evaluation.

```sh
uv run --locked --extra clip pairforge fetch-benchmark demo-output/benchmark --pairs 64 --seed 42
uv run --locked --extra clip pairforge build demo-output/benchmark/samples.jsonl --output demo-output/scored --scorer clip --threshold 0.20
uv run --locked --extra clip pairforge evaluate "<scored-release-path>" demo-output/benchmark/benchmark.json --budget 20
```

The example threshold is a starting configuration. Calibrate on representative labeled data before using a score to filter a new dataset. To run scoring with Ray Data, install the `ray` extra and add `--executor ray --workers 2`.

## Scope and verification

PairForge uses a single writer per output directory. The visual detector can miss crops, occlusions, or semantic near-duplicates. Dataset representativeness and multi-machine performance depend on the input and deployment. For implementation details, see the [architecture notes](docs/architecture.md).

```sh
uv run --locked pytest -q
uv run --locked pytest -q tests/test_release_compatibility.py --release-archive demo-output
```

The second command verifies an existing release archive. The standard suite also includes a synthetic legacy release fixture.

## License

[MIT](LICENSE) for project code and generated fixtures. Benchmark data and model weights retain their upstream terms.
