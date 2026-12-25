<div align="center">

<img src="docs/pairforge.svg" width="100%" alt="PairForge — Image–text dataset curation">

[![PairForge checks](https://github.com/pugyy/pairforge/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/pugyy/pairforge/actions/workflows/check.yml)
[![Version](https://img.shields.io/badge/version-2.0.0-315de4)](https://github.com/pugyy/pairforge/tags)
[![Python](https://img.shields.io/badge/python-3.11%E2%80%933.13-356599)](pyproject.toml)
[![License](https://img.shields.io/badge/license-MIT-00856c)](LICENSE)

**Build image–text datasets without training on your holdouts.**

[简体中文](README.zh-CN.md) · [Quickstart](#quickstart) · [Protect a benchmark](#protect-a-benchmark) · [How it works](docs/architecture.md#architecture) · [Evaluation](docs/evaluation.md#evaluation)

</div>

PairForge turns local images and a JSONL manifest into **versioned Parquet datasets** for vision–language training. Detect visual duplicates, keep related examples together, review questionable captions offline and verify every published pair.

**Start offline.** The core uses Pillow, NumPy and PyArrow. CLIP scoring and Ray Data are optional.

## Why PairForge

| When your data changes | What PairForge does |
| --- | --- |
| A benchmark photo returns under a different name and caption | `--protect` checks decoded pixels, visual neighbors, connected families and declared groups against a verified release. Each exclusion has a witness in the audit. |
| Only a few captions changed | Reuses committed decisions by sample content. Reordering the manifest, resizing scoring shards or changing a threshold keeps valid scores. |
| Products, scenes or people appear more than once | `group_id` keeps related rows together. The `family` strategy assigns whole families after filtering and review. |
| A reviewer replaces a caption | Keeps the previous score in the audit, clears the training score, checks for new duplicates and publishes a separate version. |
| A dataset is about to enter training | Preview quality gates, pin the manifest digest, and recheck the delivered image bytes, captions, split assignments and review queue. |

A **visual family** links images through chains of detected near-duplicates. Even a filtered image can connect two otherwise distant samples. These checks cover detected relationships. Crops, heavy edits and semantic equivalents may still escape detection.

## Quickstart

Install [uv](https://docs.astral.sh/uv/), then run the bundled example. It uses generated shapes and fixed scores. No API key, GPU or model download is required.

```sh
git clone https://github.com/pugyy/pairforge.git
cd pairforge
uv sync --locked --python 3.12
uv run --locked python examples/workflow.py --output demo-output/quickstart
```

Open the `report_before` path printed by the demo. The blue square is labeled as a green triangle. Correcting it to the existing blue-square caption creates a duplicate, so PairForge retains just the original pair.

| Input | Accepted | Review | Rejected | Train / validation / test |
| ---: | ---: | ---: | ---: | ---: |
| 12 | 7 | 1 | 4 | 5 / 1 / 1 |

The example also forces a process exit during a scoring transaction, checks that the resumed and uninterrupted releases are byte-identical, then protects the original holdouts on the next intake. See `summary.json` and `version-diff.json` in the output directory. Use a fresh path for another demo.

## Build a dataset

Save one UTF-8 JSON object per line in `data/samples.jsonl`. Resolve image paths relative to this file. Use a unique `sample_id` for each pair, including alternate captions of one photo.

```json
{"sample_id":"bike-01-a","source":"catalog","source_image_id":"photo-01","image_path":"images/bike.jpg","caption":"A red bicycle leaning against a brick wall.","group_id":"catalog:bike-01"}
```

`group_id` is optional and global across sources. Name it consistently across versions. With an explicit group, the default `auto` strategy selects `family`. Otherwise it uses the stable hash-based `adaptive` strategy.

```sh
uv run --locked pairforge build data/samples.jsonl --output out --split-strategy family --progress
```

Stdout contains one JSON result. Save `release` and `manifest_sha256` in your experiment record. Progress events go to stderr. Use the returned directory as `RELEASE` below.

```sh
uv run --locked pairforge verify RELEASE --deep --manifest-sha256 TRUSTED_SHA256
uv run --locked python examples/load_release.py RELEASE
```

### Protect a benchmark

Use an **existing, verified release** as the frozen reference for new training data. By default the accepted validation and test images are protected. Matching incoming rows are excluded before scoring, even if their captions changed.

```sh
uv run --locked pairforge build incoming/samples.jsonl --output out --protect RELEASE --protect-manifest-sha256 TRUSTED_SHA256 --dry-run
```

Inspect `quality.protection`. Remove `--dry-run` to publish. To protect an evaluation corpus stored in a single training split, pass `--protect-split train`. Repeat the flag to select multiple splits.

```sh
uv run --locked pairforge verify NEW_RELEASE --protect RELEASE
uv run --locked pairforge diff RELEASE NEW_RELEASE --out out/changes.json
```

The new release contains the incoming data only. Keep evaluating on the original reference. `diff` reports ID changes and exact holdout overlaps, including renamed samples. Use `--protect` for visual-neighbor checks.

### Score and review captions

```sh
uv run --locked --extra clip pairforge build data/samples.jsonl --output out --scorer clip --threshold 0.20 --review-previews 48
```

The example threshold is illustrative. [Calibrate on representative labels](docs/evaluation.md#evaluation) before filtering. Low scores and truncated text go to review. For local Ray Data workers, add `--extra ray` before `pairforge` and `--executor ray --workers 2` to the build options.

Open `report.html` in a browser. Filter by source or caption, choose **Keep**, **Correct** or **Reject**, and export the decisions. Rerun the same build with `--reviews decisions.csv`. The report needs no server. Edits stay in the tab until exported.

- **Private by default.** Review thumbnails are opt-in. The report still includes pending captions and IDs. Share audit and review files only with authorized readers.
- **Large queues.** The report shows up to 200 lowest-scoring rows. `review-template.csv` covers the entire queue. Use `review-export RELEASE --sample-id ID --out review.csv` to audit accepted examples.
- **Multiple reviewers.** Repeat `--reviews` with disjoint CSVs, including previous decisions that should remain in effect. Conflicting decisions and changed input fingerprints stop the build.

### Gate and load a release

```sh
uv run --locked pairforge build data/samples.jsonl --output out --split-strategy family --min-eval-rows 100 --min-accept-rate 0.85 --max-review-rate 0.05 --dry-run
```

These are example operating limits. `--dry-run` performs scoring and stores reusable cache entries. It never publishes files. Exit code `3` indicates unmet preview gates. [Gate semantics and exit codes](docs/evaluation.md#evaluation)

Read any number of Parquet parts in bounded Arrow batches.

```python
from pathlib import Path
from pairforge.pipeline import iter_split_batches, verify

release = Path("RELEASE")
verify(release)
for batch in iter_split_batches(release, "train", columns=["sample_id", "caption", "image"]):
    print(batch.num_rows)
    break
```

A small split is a single `train.parquet`, `validation.parquet` or `test.parquet` file. Larger splits rotate into numbered parts listed in `manifest.json`. See [streaming PyTorch batches](examples/load_training_batch.py) and the [release contract](docs/architecture.md#architecture).

## Reproducible checks

On the bundled **1,000-image synthetic chain** experiment, all 20 detected families stayed intact with family allocation. Try it locally.

```sh
uv run --locked python examples/measure_isolation_budget.py
```

| Strategy | Accepted | Train / validation / test | Families spanning splits |
| --- | ---: | ---: | ---: |
| Adaptive, 10% isolation budget | 905 | 834 / 29 / 42 | 12 |
| Adaptive, 0% isolation budget | 1,000 | 1,000 / 0 / 0 | 0 |
| **Family** | **1,000** | **800 / 100 / 100** | **0** |

These counts describe this generated fixture. Actual proportions depend on family sizes and filtering. A single connected family cannot supply three independent splits.

For a real-image example, the pinned [SugarCrepe](https://github.com/RAIVNLab/sugar-crepe) slice uses 64 COCO photographs with one matching caption and one hard negative each. In our CPU run, CLIP ranked the matching caption higher on **28 of 32** held-out images. This measures pair ranking on that slice. [Protocol, uncertainty and reproduction](docs/evaluation.md#evaluation)

## Project guide

- [Architecture and migration from 1.x](docs/architecture.md#architecture) covers memory limits, score identity, file layout and legacy verification.
- [Evaluation and quality gates](docs/evaluation.md#evaluation) covers independence, false negatives and reproducible experiments.
- [End-to-end example](examples/workflow.py) demonstrates recovery, review, release comparison and holdout protection.

Run `uv run --locked pytest -q`, `uv run --locked ruff check src tests examples` and `uv run --locked mypy src/pairforge` to check local changes.

[MIT](LICENSE) · Models and benchmark data retain their upstream terms.
