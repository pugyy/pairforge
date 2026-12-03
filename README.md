<div align="center">

# PairForge

**从原始图文清单生成可复核、可验证的训练数据集。**<br>
**Build auditable, versioned training datasets from images and captions.**

[![PairForge checks](https://github.com/pugyy/pairforge/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/pugyy/pairforge/actions/workflows/check.yml)
[![MIT license](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)

**[中文](#中文) · [English](#english)**

</div>

---

## 中文

[功能概览](#功能概览) · [快速开始](#快速开始) · [使用指南](#使用指南) · [公开基准](#公开基准) · [版本更新](#版本更新) · [English](#english)

PairForge 面向需要清洗和交付图文训练数据的工程与研究团队。一份清单就能描述图片、文本及来源。PairForge 将其转换为带训练、验证和测试划分的 Parquet 数据集，并交付逐条审计记录、人工复核表和 HTML 质量报告。

交付前可以检查被拒绝的样本、训练集与验证集共享的视觉家族，以及人工复核改变了哪些记录。交付后可以校验文件是否与发布时一致。

### 功能概览

| 能力 | 使用场景 |
| --- | --- |
| **导入校验与去重** | 发现坏图、缺失图片、缺少描述和重复图文对。超限图片会在解码前拒绝，并在审计中记录原因。 |
| **视觉分组与数据划分** | 识别视觉上接近的图片，尽量避免同一视觉家族跨集合。报告显示隔离比例、集合覆盖和不同集合共享的家族。 |
| **图文匹配评分** | 可选用 CLIP 给图片和描述打分，将低于阈值的样本送审。可单进程运行，也可用 Ray Data 并行评分。 |
| **人工复核与回写** | 通过 CSV 保留、拒绝或修正描述。决定绑定样本指纹，人工修订生成新的发布版本。 |
| **中断恢复和版本对比** | 沿用同一输出目录可复用已经完成的评分分片。用 `diff` 查看样本增删、状态和描述变化。 |
| **可校验的数据交付** | 用 `verify` 检查文件 SHA-256、已发布样本归属以及 Parquet 和审计中的图像尺寸。 |

```mermaid
flowchart LR
  A["图片 + JSONL 清单"] --> B["校验、去重与划分"]
  B --> C["分片评分"]
  C --> D["版本化交付"]
  C --> E["CSV 人工复核"]
  E --> D
  D --> F["Parquet + 审计 + 质量报告"]
```

### 快速开始

安装 [uv](https://docs.astral.sh/uv/)，在终端运行以下命令。示例使用 Python 3.12。

```powershell
git clone https://github.com/pugyy/pairforge.git
cd pairforge
uv sync --locked --python 3.12
uv run --locked python examples/workflow.py --output demo-output/quickstart
```

示例使用合成图片和固定评分。它会演示评分中断、恢复验证、复核回写和版本对比。终端打印两份 HTML 报告的位置。输出目录中的 `summary.json` 汇总演示结果，`version-diff.json` 记录样本级变化。重复演示时指定新的输出目录。

### 使用指南

#### 1. 准备清单并构建

把图片放在输入目录中，将下面的记录保存为 `data/samples.jsonl`。每行一个 JSON 对象，图片路径相对于清单所在目录，`sample_id` 在清单内唯一。

```json
{"sample_id":"bike-001","source":"catalog","source_image_id":"photo-001","image_path":"images/photo-001.jpg","caption":"A red bicycle next to a wall."}
```

下面用 PowerShell 构建、校验并读取发布物。

```powershell
$release = uv run --locked pairforge build data/samples.jsonl --output demo-output/dataset | ConvertFrom-Json
uv run --locked pairforge verify $release.release
uv run --locked python examples/load_release.py $release.release
```

默认模式检查数据和图片结构，适合先跑通自己的数据。单图像素上限默认 2,500 万，可用 `--max-image-pixels N` 设置为 1 到 5,000 万。需要 CLIP 评分时，在执行命令时加 `--extra clip`，并给 `build` 加上 `--scorer clip --threshold <阈值>`。

#### 2. 看报告，再回写复核决定

| 交付文件 | 怎么用 |
| --- | --- |
| `train.parquet`、`validation.parquet`、`test.parquet` | 读取已接收样本的原始图片字节、尺寸、描述和可用评分。 |
| `report.html`、`quality.json` | 查看集合规模、视觉隔离、评估就绪状态和待审样本。 |
| `audit.jsonl` | 追查单条记录的来源、状态、划分和处理原因。 |
| `review.jsonl`、`review-template.csv` | 查看待复核队列，填写人工决定。 |
| `manifest.json` | 确认发布版本、构建配置和交付文件的 SHA-256。 |

打开 `review-template.csv`，保留 `sample_id` 和 `sample_fingerprint`，在 `action` 填 `keep`、`reject` 或 `correct`。修正描述时，在 `replacement_caption` 填新文本。要抽查已接收样本，可先用 `review-export` 生成复核表。

```powershell
uv run --locked pairforge review-export $release.release --sample-id bike-001 --out demo-output/review.csv
```

完成复核后，沿用原始输入、评分设置和输出目录，在原构建命令后加 `--reviews demo-output/review.csv`。拿到新旧两个发布路径后运行 `pairforge diff <旧版本路径> <新版本路径>`。输出含状态变化、描述修订及审计行数。

#### 3. 明确评估要求

| 需求 | 参数 |
| --- | --- |
| 三个集合均有样本，且检测到的视觉家族不跨集合 | `--require-evaluation` |
| 家族独立，并且验证集和测试集各有至少 N 条已接收样本 | `--min-eval-rows N` |
| 只约束验证和测试集行数，家族重叠继续留在报告中 | `--eval-size-only --min-eval-rows N` |
| 控制视觉冲突造成的隔离比例 | `--max-isolation-rate`，默认 `0.10` |

对于由相似图片主导的语料，先检查报告中的空集合和共享家族，再选择是否作为独立评估集。最终比例随数据分布而变。检测结果也需要结合目标数据的覆盖度判断。[评估与质量报告](docs/evaluation.md)

### 公开基准

使用 SugarCrepe 的匹配描述和困难负例，以及对应的 COCO 图片，评估 CLIP 对图文匹配的区分能力。阈值校准和留出评估按检测到的图像家族分开。

```powershell
uv run --locked --extra clip pairforge fetch-benchmark demo-output/benchmark --pairs 64 --seed 42
$scored = uv run --locked --extra clip pairforge build demo-output/benchmark/samples.jsonl --output demo-output/scored --scorer clip --threshold 0.20 | ConvertFrom-Json
uv run --locked --extra clip pairforge evaluate $scored.release demo-output/benchmark/benchmark.json --budget 20
```

`0.20` 是示例评分设置。正式过滤前，用目标语料的人工标注数据校准阈值。并行评分时可安装 `ray` 额外依赖，并用 `--executor ray --workers 2` 启用两名评分 worker。

### 常见问题

- **复核后需要重跑所有评分吗？** 沿用原评分设置和原输出目录时，已提交的评分分片通常可复用。
- **为什么没有达到 80/10/10？** 这是分桶目标。家族重叠、隔离预算和过滤会改变最终分布。
- **只有训练集还能发布吗？** 默认允许，报告会显示评估状态。使用独立评估门槛时，集合缺失会阻止发布。
- **部署前需要确认什么？** 每个输出目录同时由一个写入者管理。裁剪、遮挡和语义近似可能超出视觉去重能力。多机吞吐和下游模型效果需要用目标数据实测。[系统设计与单图内存参考](docs/architecture.md)

### 版本更新

以下为软件版本的用户可见变化。

| 版本 | 用户可见变化 |
| --- | --- |
| **1.7.3** | 恢复对 0.1.0 发布物的校验与版本对比。无样本指纹的旧产物需要从源数据重新构建后再导出人工复核。 |
| **1.7.2** | 新发布物的 Parquet 包含图像宽高，校验会对照审计记录。版本对比新增审计行数。 |
| **1.7.1** | 审计记录补充可读取的图像尺寸。像素上限可设为 1 到 5,000 万，版本对比优先采用同 ID 的已接收记录。 |
| **1.7.0** | 增加可配置的单图像素上限，以及带行号的审计记录校验错误。 |
| **1.6.0** | 增加只检查留出集行数的发布模式。允许共享视觉家族时，报告仍展示重叠情况。 |
| **1.5.0** | 可分别为验证集和测试集要求最低接受行数。 |
| **1.4.0** | 报告新增评估就绪状态，并可将视觉家族独立设为发布条件。 |
| **1.3.0** | 为视觉冲突引入隔离预算，并改善密集图库的近重复检查速度。 |
| **1.2.0 及更早版本** | 支持图文校验、CLIP 评分、人工复核和 Parquet 交付。1.2.0 增加对跨集合直接近重复的检查。 |

---

## English

[Features](#features) · [Quickstart](#quickstart) · [Usage guide](#usage-guide) · [Public benchmark](#public-benchmark) · [Version history](#version-history) · [中文](#中文)

PairForge is for teams and researchers who need to clean and deliver image–text training data. An input manifest identifies each image, caption, and source. The pipeline delivers train, validation, and test Parquet files with a row-level audit, a human review queue, and an HTML quality report.

Use it to answer concrete questions before handing off a dataset. Which rows were rejected? Do visually related images cross the train and holdout splits? What changed during review? Can the delivered files be verified against the release manifest?

### Features

| Capability | How it helps |
| --- | --- |
| **Validate and deduplicate** | Detect malformed records, missing captions, missing or unreadable images, and exact duplicate image–caption pairs. Reject oversized images before decoding and record the reason. |
| **Group and split** | Detect visually similar images and inspect which families overlap across splits. Reports show isolation, split coverage, and detected family overlap. |
| **Score image–caption alignment** | Use optional CLIP scores to prioritize low-scoring pairs for review. Score in one process or with Ray Data. |
| **Review and revise** | Keep, reject, or correct pairs using CSV. Decisions are tied to sample fingerprints and produce a separate release. |
| **Resume and compare** | Reuse committed score shards when resuming interrupted work. Compare dataset versions with `pairforge diff`. |
| **Verify delivery** | Check SHA-256 file hashes, release membership, and agreement between image dimensions in Parquet and the audit. |

```mermaid
flowchart LR
  A["Images + JSONL manifest"] --> B["Validate, deduplicate & split"]
  B --> C["Score in shards"]
  C --> D["Publish a dataset version"]
  C --> E["Human review CSV"]
  E --> D
  D --> F["Parquet + audit + quality report"]
```

### Quickstart

Install [uv](https://docs.astral.sh/uv/) and run the demo with Python 3.12.

```sh
git clone https://github.com/pugyy/pairforge.git
cd pairforge
uv sync --locked --python 3.12
uv run --locked python examples/workflow.py --output demo-output/quickstart
```

The demo uses generated images and fixed scores. It interrupts and resumes a build, verifies the output, and applies a human review decision. It prints the two HTML report locations and writes a `summary.json` and a sample-level `version-diff.json`. Choose a fresh output directory for each repeat.

### Usage guide

#### 1. Create a manifest and build

Place the images in your input directory. Save one JSON object per line in `data/samples.jsonl`. Each `sample_id` must be unique, and image paths must be relative to the manifest.

```json
{"sample_id":"bike-001","source":"catalog","source_image_id":"photo-001","image_path":"images/photo-001.jpg","caption":"A red bicycle next to a wall."}
```

```sh
uv run --locked pairforge build data/samples.jsonl --output demo-output/dataset
uv run --locked pairforge verify "<release-path>"
uv run --locked python examples/load_release.py "<release-path>"
```

Use the `release` path returned by the build. The default rules mode checks the input without loading a model. The default image limit is 25 million pixels. Configure it with `--max-image-pixels N` within the supported range of 1 to 50 million. To score with CLIP, use the `clip` extra and set both `--scorer clip` and an explicit `--threshold`.

#### 2. Inspect the release and apply review decisions

| Output | When to open it |
| --- | --- |
| `train.parquet`, `validation.parquet`, `test.parquet` | Load accepted samples with image bytes, dimensions, captions, and available scores. |
| `report.html`, `quality.json` | Inspect split coverage, visual isolation, evaluation readiness, and samples queued for review. |
| `audit.jsonl` | Trace an individual row to its source, split, status, and decision reason. |
| `review.jsonl`, `review-template.csv` | Inspect the pending queue and record review decisions. |
| `manifest.json` | Confirm the release ID, build settings, and SHA-256 hashes for the output files. |

In the CSV, keep `sample_id` and `sample_fingerprint` intact. Set the action to `keep`, `reject`, or `correct`, and provide a `replacement_caption` when correcting. Use `review-export` to inspect an accepted sample.

```sh
uv run --locked pairforge review-export "<release-path>" --sample-id bike-001 --out demo-output/review.csv
```

Rerun the original build in the same output directory with `--reviews demo-output/review.csv`. After it returns the revised release path, use `pairforge diff <before> <after>` to see added and removed IDs, changes to samples, and the audit row counts.

#### 3. Select an evaluation policy

| Requirement | Option |
| --- | --- |
| All three splits must contain samples and detected visual families may appear in only one split. | `--require-evaluation` |
| Also require at least N accepted rows in each holdout. | `--min-eval-rows N` |
| Enforce holdout sizes and keep reporting any family overlap. | `--eval-size-only --min-eval-rows N` |
| Set how much data can be isolated because of visual conflicts. | `--max-isolation-rate`, default `0.10` |

When a dataset is dominated by visually similar images, check the report for empty splits and shared families before relying on the holdouts. Actual proportions depend on the dataset. [Evaluation and quality reports](docs/evaluation.md#evaluation-and-quality-reports)

### Public benchmark

The SugarCrepe/COCO benchmark evaluates whether CLIP ranks matching captions above hard negatives. Calibration and holdout evaluation keep detected image families together.

```sh
uv run --locked --extra clip pairforge fetch-benchmark demo-output/benchmark --pairs 64 --seed 42
uv run --locked --extra clip pairforge build demo-output/benchmark/samples.jsonl --output demo-output/scored --scorer clip --threshold 0.20
uv run --locked --extra clip pairforge evaluate "<scored-release-path>" demo-output/benchmark/benchmark.json --budget 20
```

The benchmark uses 0.20 as an example scoring threshold. Use representative labeled data to calibrate a filtering threshold for a new dataset. For parallel scoring, install the `ray` extra and pass `--executor ray --workers 2`.

### FAQ

- **Does review require a full rescore?** The original output directory can reuse committed scores when scoring inputs and settings still match.
- **Why did the splits differ from 80/10/10?** These are target proportions. Family overlap, isolation, and filtering affect the final counts.
- **Can a dataset be published with only a training split?** The default policy permits it and reports the evaluation status. A strict evaluation policy blocks publication when a split is empty.
- **What should I validate before deploying?** PairForge uses one writer per output directory. Visual matching can miss crops, occlusions, and semantic near-duplicates. Measure multi-machine throughput and downstream model effects with your own data. [Architecture and ingestion memory measurements](docs/architecture.md#architecture)

### Version history

| Version | User-facing changes |
| --- | --- |
| **1.7.3** | Restored verification and comparison for 0.1.0 releases. Rebuild a fingerprint-free legacy dataset from its source before exporting review decisions. |
| **1.7.2** | Added dimensions to new Parquet releases and verified them against the audit. Release diffs now include audit row counts. |
| **1.7.1** | Added source dimensions to audit rows when readable, bounded the configurable pixel limit, and made accepted records take precedence in release diffs. |
| **1.7.0** | Added a configurable per-image pixel limit and line-numbered errors for invalid audit records. |
| **1.6.0** | Added a holdout size-only policy that continues to report detected visual overlap. |
| **1.5.0** | Added a minimum accepted row count for each holdout split. |
| **1.4.0** | Added evaluation readiness in reports and an option to require detected visual families to stay within one split. |
| **1.3.0** | Added a visual isolation budget and improved near-duplicate search on dense image collections. |
| **1.2.0 and earlier** | Established validation, CLIP scoring, human review, and Parquet delivery. Version 1.2.0 added checks for direct near-duplicates across splits. |

---

**License / 许可证** · [MIT](LICENSE)

Benchmark data and model weights retain their upstream terms. 基准数据与模型权重沿用各自的使用条款。
