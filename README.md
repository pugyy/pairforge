<div align="center">

# PairForge

**把图文清单编译成可复核、可追溯版本的数据集。**<br>
**Build auditable, versioned training datasets from images and captions.**

[![PairForge checks](https://github.com/pugyy/pairforge/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/pugyy/pairforge/actions/workflows/check.yml)
[![MIT license](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)

**[中文](#中文) · [English](#english)**

</div>

---

## 中文

[功能概览](#功能概览) · [快速开始](#快速开始) · [使用指南](#使用指南) · [公开基准](#公开基准) · [版本更新](#版本更新) · [English](#english)

PairForge 读取一份图文清单，输出可直接用于训练的 Parquet 数据集。清单每行描述一张图片、对应文本和来源；输出包含训练、验证、测试三个划分，外加逐条审计记录、人工复核表和 HTML 质量报告。

数据集交出去之前，需要确认三件事：哪些样本被拒绝、相似图片是否分散在不同划分、人工复核改动过什么。交出去之后，需要确认文件与发布时一致。`verify` 分别对应后两件事。

### 功能概览

| 能力 | 做什么 |
| --- | --- |
| **导入校验与去重** | 拦下坏图、缺失图片、空描述和完全重复的图文对，逐条记入审计并注明原因。超过像素上限的图片在解码前即被拒绝。 |
| **视觉分组与数据划分** | 把视觉上接近的图片归入同一分组（下称视觉家族），尽量让同一家族只出现在一个划分里。报告给出隔离比例、各划分的家族数，以及仍跨划分的家族数。 |
| **图文匹配评分** | 可选。用 CLIP 为每对图文打分，低于阈值的样本进入复核队列。单进程即可运行；需要并行时改用 Ray Data。 |
| **人工复核与回写** | 用 CSV 逐条填写保留、拒绝或修正描述。决定与样本内容指纹绑定，旧决定不会误用到改过的样本上。修订后生成新的发布版本。 |
| **中断恢复和版本对比** | 中断后沿用同一输出目录重新构建，已提交的评分分片直接复用。`diff` 给出样本增删、状态变化和描述修改。 |
| **可校验的交付** | `verify` 依次检查文件 SHA-256、已发布样本归属，以及 Parquet 与审计记录中的图像尺寸是否一致。 |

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

先安装 [uv](https://docs.astral.sh/uv/)。以下命令使用 Python 3.12。

```powershell
git clone https://github.com/pugyy/pairforge.git
cd pairforge
uv sync --locked --python 3.12
uv run --locked python examples/workflow.py --output demo-output/quickstart
```

示例使用合成图片和固定评分，完整走一遍中断、恢复、复核回写和版本对比。运行结束会打印两份 HTML 报告的路径，输出目录下的 `summary.json` 汇总结果，`version-diff.json` 记录样本级变化。重复运行时换一个新目录。

### 使用指南

#### 1. 准备清单并构建

图片放在输入目录下，清单存为 `data/samples.jsonl`，每行一个 JSON 对象。图片路径相对清单所在目录，`sample_id` 在同一清单内不能重复。

```json
{"sample_id":"bike-001","source":"catalog","source_image_id":"photo-001","image_path":"images/photo-001.jpg","caption":"A red bicycle next to a wall."}
```

构建、校验、读取发布物：

```powershell
$release = uv run --locked pairforge build data/samples.jsonl --output demo-output/dataset | ConvertFrom-Json
uv run --locked pairforge verify $release.release
uv run --locked python examples/load_release.py $release.release
```

默认的规则模式只检查数据和图片结构，不加载模型，适合先用少量数据跑通。单图像素上限默认 2500 万，`--max-image-pixels N` 可在 1 至 5000 万之间调整。启用 CLIP 评分时，命令前加 `--extra clip`，并给 `build` 传 `--scorer clip --threshold <阈值>`。

#### 2. 看报告，再回写复核决定

| 交付文件 | 里面是什么 |
| --- | --- |
| `train.parquet`、`validation.parquet`、`test.parquet` | 已接收样本的原始图片字节、图像尺寸、描述和评分。 |
| `report.html`、`quality.json` | 各划分的规模、视觉隔离情况、评估状态、待审样本清单。 |
| `audit.jsonl` | 每条样本的来源、状态、划分和判定原因。 |
| `review.jsonl`、`review-template.csv` | 待复核队列，以及填写人工决定的表格。 |
| `manifest.json` | 发布版本、构建配置，以及各交付文件的 SHA-256。 |

复核时打开 `review-template.csv`，保留 `sample_id` 和 `sample_fingerprint` 两列，在 `action` 填 `keep`、`reject` 或 `correct`；填 `correct` 时在 `replacement_caption` 写新描述。要抽检已经接收的样本，先用 `review-export` 导出一份复核表。

```powershell
uv run --locked pairforge review-export $release.release --sample-id bike-001 --out demo-output/review.csv
```

填完后，用原始输入、相同评分设置和原输出目录重新构建，命令末尾加 `--reviews demo-output/review.csv`。得到新旧两个发布路径后，运行 `pairforge diff <旧版本路径> <新版本路径>`，输出含状态变化、描述修订和审计行数。

#### 3. 明确评估要求

| 需求 | 参数 |
| --- | --- |
| 三个划分都有样本，且每个视觉家族只出现在一个划分 | `--require-evaluation` |
| 在家族独立的基础上，验证集和测试集各至少 N 条已接收样本 | `--min-eval-rows N` |
| 只约束验证集和测试集的行数，家族重叠仍写入报告 | `--eval-size-only --min-eval-rows N` |
| 限制视觉冲突导致的数据隔离比例 | `--max-isolation-rate`，默认 `0.10` |

如果语料里相似图片占比高，先看报告中的空划分和跨划分家族，再决定是否把它当作独立评估集。最终比例取决于数据分布，检测结果也要结合目标数据的覆盖情况判断。详见[评估与质量报告](docs/evaluation.md)。

### 公开基准

SugarCrepe 提供匹配描述与困难负例，配 COCO 图片，用来衡量 CLIP 区分图文是否匹配的能力。阈值校准和留出评估都以检测到的图像家族为单位切分，同一家族不会横跨两侧。

```powershell
uv run --locked --extra clip pairforge fetch-benchmark demo-output/benchmark --pairs 64 --seed 42
$scored = uv run --locked --extra clip pairforge build demo-output/benchmark/samples.jsonl --output demo-output/scored --scorer clip --threshold 0.20 | ConvertFrom-Json
uv run --locked --extra clip pairforge evaluate $scored.release demo-output/benchmark/benchmark.json --budget 20
```

`0.20` 只是示例取值。正式过滤前，用目标语料的人工标注数据重新校准。需要并行评分时安装 `ray` 额外依赖，并加 `--executor ray --workers 2` 启动两个评分 worker。

### 常见问题

- **复核后要重跑全部评分吗？** 沿用原评分设置和原输出目录时，已提交的分片直接复用。
- **为什么划分比例不是 80/10/10？** 80/10/10 是分桶目标，不是配额。家族重叠、隔离预算和筛选都会改变最终分布。
- **只有训练集能发布吗？** 默认允许，报告会写明评估状态。启用独立评估门槛时，任一划分缺失都会阻止发布。
- **部署前要确认什么？** 一个输出目录同时只能有一个写入进程。视觉去重对裁剪、遮挡和语义近似的图片可能失效。多机吞吐和下游模型效果都需要用目标数据实测。

### 版本更新

| 版本 | 变化 |
| --- | --- |
| **1.7.3** | 恢复对 0.1.0 发布物的校验与版本对比。不含样本指纹的旧产物需从源数据重新构建后才能导出复核表。 |
| **1.7.2** | 新发布物的 Parquet 记录图像宽高，`verify` 会与审计记录逐条比对。版本对比新增审计行数。 |
| **1.7.1** | 审计记录补充可读取的图像尺寸。像素上限限定在 1 至 5000 万。版本对比优先采用同一 ID 下已接收的记录。 |
| **1.7.0** | 新增可配置的单图像素上限。审计记录校验失败时报出行号。 |
| **1.6.0** | 可只按行数约束验证集和测试集。报告仍显示家族重叠。 |
| **1.5.0** | 可为验证集和测试集分别设定已接收样本的下限。 |
| **1.4.0** | 报告新增评估状态，并可将家族独立设为发布条件。 |
| **1.3.0** | 引入视觉冲突的隔离预算，并提升密集图库的近重复检测速度。 |
| **1.2.0 及更早版本** | 建立图文校验、CLIP 评分、人工复核和 Parquet 交付。1.2.0 增加跨划分直接近重复的检查。 |

---

## English

[Features](#features) · [Quickstart](#quickstart) · [Usage guide](#usage-guide) · [Public benchmark](#public-benchmark) · [Version history](#version-history) · [中文](#中文)

PairForge is for teams and researchers who need to clean and deliver image–text training data. An input manifest identifies each image, caption, and source. The pipeline delivers train, validation, and test Parquet files with a row-level audit, a human review queue, and an HTML quality report.

Use it to answer concrete questions before handing off a dataset. Which rows were rejected? Do visually related images cross the train and holdout splits? What changed during review? Can the delivered files be verified against the release manifest?

### Features

| Capability | How it helps |
| --- | --- |
| **Validate and deduplicate** | Detect malformed records, missing captions, missing or unreadable images, and exact duplicate image–caption pairs. Reject oversized images before decoding and record the reason. |
| **Group and split** | Detect visually similar images and place each into one group, called a visual family. Reports show isolation, split coverage, and families that still cross splits. |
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
