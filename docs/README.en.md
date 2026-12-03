# PairForge 1.7.3

PairForge turns a local image–caption manifest into a versioned Parquet dataset. It validates images, removes exact duplicate pairs, forms compact groups of pixel-identical and detected near-duplicate images, optionally scores image–text alignment with CLIP, and creates a review queue. Review decisions produce a separate release and can reuse committed scores.

## Quickstart

With uv and Python 3.12:

```sh
uv sync --locked --python 3.12
uv run --locked python examples/workflow.py --output demo-output/my-first-run
uv run --locked pytest -q
```

The demo uses generated images and fixture scores. It deliberately interrupts shard publication, checks recovery against a clean build, revises a caption, and produces an HTML report and a release diff.

For real scoring, install the `clip` extra and use `pairforge build ... --scorer clip --threshold <calibrated-threshold>`. Install the `ray` extra for optional local Ray Data execution. Run `pairforge --help` for the available subcommands. The [main README](../README.md) includes the full SugarCrepe/COCO benchmark recipe.

The default pixel limit is 25 million pixels per image. Set `--max-image-pixels N` to a value from 1 to 50 million. PairForge checks image dimensions before pixel decoding, records the dimensions when available, and marks oversized images as `image_too_large`.

## Release contents

- Train, validation and test Parquet files with embedded image bytes and source image dimensions.
- A source- and configuration-bound manifest with SHA-256 file checksums.
- Row-level audit, a review queue and a portable CSV decision template.
- A static HTML quality report.

Calibrate dataset quality thresholds for the target corpus. Reports show each split's sample and group counts and disclose visual isolation before and after the default 10% budget. Keeping connected image families together may leave holdout splits empty. The evaluation readiness section identifies empty splits and detected families shared across splits. Use `pairforge build ... --require-evaluation` to require three nonempty splits with no detected family shared between them. Use `--min-eval-rows N` to enforce that structure and require at least N accepted rows in each of validation and test after review. Add `--eval-size-only` when counting rows without enforcing split independence. Reports continue to display detected overlap. The minimum is opt-in. Choose it for your evaluation and check representativeness separately.

Project code and generated fixture assets are [MIT licensed](../LICENSE). Third-party benchmark data and model weights follow their upstream terms.
