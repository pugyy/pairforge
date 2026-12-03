<h1 align="center">PairForge</h1>

<p align="center">
  <strong>Auditable image–text training datasets</strong><br>
  图文训练数据的清洗、复核与版本化交付
</p>

<p align="center">
  <a href="#zh"><strong>中文</strong></a> · <a href="#en"><strong>English</strong></a>
</p>

<p align="center">
  <a href="https://github.com/pugyy/pairforge/actions/workflows/check.yml"><img src="https://github.com/pugyy/pairforge/actions/workflows/check.yml/badge.svg?branch=main" alt="PairForge checks"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"></a>
</p>

<a name="zh"></a>

## 中文

[快速开始](#快速开始) · [处理自己的数据](#处理自己的数据) · [公开基准](#公开基准) · [English](#en)

PairForge 将图片和 JSONL 描述清单转换成可校验的 Parquet 训练集。每条输入都留下处理记录，可追查样本为什么被接收、拒绝或送审。人工修订生成独立的数据版本，已提交的评分分片可在断点恢复或重建时复用。

| 能力 | 解决的问题 |
| --- | --- |
| **导入校验与去重** | 检查清单和图片，隔离超限图片，删除完全重复的图文对。 |
| **视觉分组与划分** | 识别视觉近重复，记录家族跨集合情况，并可将独立评估条件设为发布门槛。 |
| **CLIP 评分与人工复核** | 用可选模型给图文匹配打分，导出 CSV 复核队列，按样本指纹回写决定。 |
| **版本发布与验收** | 对比两个数据版本，核验文件 SHA-256、样本归属和图像尺寸。评分可使用 Ray Data。 |

```mermaid
flowchart LR
  A["图片 + JSONL"] --> B["校验 · 去重 · 划分"]
  B --> C["分片评分"]
  C --> D["构建并校验发布物"]
  C --> E["人工复核 CSV"]
  E --> D
  D --> F["Parquet · 审计 · HTML"]
```

### 快速开始

安装 [uv](https://docs.astral.sh/uv/)，然后运行：

```sh
git clone https://github.com/pugyy/pairforge.git
cd pairforge
uv sync --locked --python 3.12
uv run --locked python examples/workflow.py --output demo-output/quickstart
```

示例使用合成图片和固定评分。运行结束后，可查看恢复前后的校验结果、复核前后的 HTML 报告，以及 `version-diff.json`。重复运行请指定新的输出目录。

### 处理自己的数据

将清单保存为 `data/samples.jsonl`，每行一个 JSON 对象。图片路径相对于清单所在目录。

```json
{"sample_id":"bike-001","source":"catalog","source_image_id":"photo-001","image_path":"images/photo-001.jpg","caption":"A red bicycle next to a wall."}
```

```powershell
$result = uv run --locked pairforge build data/samples.jsonl --output demo-output/dataset | ConvertFrom-Json
uv run --locked pairforge verify $result.release
uv run --locked python examples/load_release.py $result.release
```

每个发布版本包含三组 Parquet、带文件校验值的 `manifest.json`、逐行审计 `audit.jsonl`、`report.html` 以及复核模板。规则模式默认不加载模型。选用 CLIP 时，须显式设置评分阈值。

在 `review-template.csv` 填写 `keep`、`reject` 或 `correct`，修订描述时提供替换文本。沿用原输出目录，以 `--reviews <CSV路径>` 重跑原构建，再用 `pairforge diff <旧版本> <新版本>` 查看变化。

需要独立评估时，用 `--require-evaluation` 要求训练、验证、测试集均有样本，且已检测的视觉家族不跨集合。用 `--min-eval-rows N` 还可以要求验证和测试集分别达到最低行数。[评估与质量报告](docs/evaluation.md)

### 公开基准

基准使用 SugarCrepe 的匹配描述和困难负例，两者共享对应的 COCO 图片。阈值校准与留出测试按检测到的图像家族分开。

```powershell
uv run --locked --extra clip pairforge fetch-benchmark demo-output/benchmark --pairs 64 --seed 42
$scored = uv run --locked --extra clip pairforge build demo-output/benchmark/samples.jsonl --output demo-output/scored --scorer clip --threshold 0.20 | ConvertFrom-Json
uv run --locked --extra clip pairforge evaluate $scored.release demo-output/benchmark/benchmark.json --budget 20
```

使用自己的标注数据校准过滤阈值。近重复检测可能漏掉裁剪、遮挡或语义相似图片。每个输出目录同一时间由单个写入者管理。[系统设计与单图内存参考](docs/architecture.md)

---

<a name="en"></a>

## English

[Quickstart](#quickstart) · [Use your own data](#use-your-own-data) · [Public benchmark](#public-benchmark) · [中文](#zh)

PairForge builds versioned Parquet datasets from images and a JSONL caption manifest. Each input row gets an audit record, so you can see why a pair was accepted, rejected, or queued for review. Apply human decisions in a new release and reuse committed score shards when resuming a build.

| Capability | What it delivers |
| --- | --- |
| **Validate and deduplicate** | Check manifests and images, reject inputs above the pixel limit, and remove exact duplicate pairs. |
| **Group and split** | Detect visually similar images, report families that span splits, and enforce optional holdout requirements. |
| **Score and review** | Use optional CLIP scoring, export a CSV review queue, and tie decisions to sample fingerprints. |
| **Publish and verify** | Compare releases, check SHA-256 file digests, and cross-check published rows and image dimensions. Score locally or with Ray Data. |

### Quickstart

Install [uv](https://docs.astral.sh/uv/), then run:

```sh
git clone https://github.com/pugyy/pairforge.git
cd pairforge
uv sync --locked --python 3.12
uv run --locked python examples/workflow.py --output demo-output/quickstart
```

The demo uses generated images and fixed scores. It compares an interrupted and resumed build with a clean run, then applies a review decision. The output includes before-and-after HTML reports and a machine-readable `version-diff.json`. Choose a fresh directory for repeat runs.

### Use your own data

Save one JSON object per line in `data/samples.jsonl`. Resolve image paths relative to the manifest.

```json
{"sample_id":"bike-001","source":"catalog","source_image_id":"photo-001","image_path":"images/photo-001.jpg","caption":"A red bicycle next to a wall."}
```

```sh
uv run --locked pairforge build data/samples.jsonl --output demo-output/dataset
uv run --locked pairforge verify "<release-path>"
uv run --locked python examples/load_release.py "<release-path>"
```

Use the `release` path returned by the build. Each release contains train, validation, and test Parquet files, a SHA-256 manifest, a row-level audit, an HTML report, and a review template.

Enter `keep`, `reject`, or `correct` in `review-template.csv`. Provide a replacement caption for `correct`. Rerun the original build with `--reviews <csv-path>` in the same output directory, then use `pairforge diff <before> <after>` to inspect the changes.

Use `--require-evaluation` to require three nonempty splits with detected visual families confined to one split. With `--min-eval-rows N`, each holdout must also contain at least N accepted rows. [Evaluation and quality report details](docs/evaluation.md)

### Public benchmark

The SugarCrepe/COCO benchmark scores matching captions and hard negatives. Detected image families stay together when separating threshold calibration from holdout evaluation.

```sh
uv run --locked --extra clip pairforge fetch-benchmark demo-output/benchmark --pairs 64 --seed 42
uv run --locked --extra clip pairforge build demo-output/benchmark/samples.jsonl --output demo-output/scored --scorer clip --threshold 0.20
uv run --locked --extra clip pairforge evaluate "<scored-release-path>" demo-output/benchmark/benchmark.json --budget 20
```

Calibrate filtering thresholds for your own data. Visual matching can miss crops, occlusions, and semantic near-duplicates. PairForge uses one writer per output directory. [Architecture and ingestion memory measurements](docs/architecture.md)

---

**License / 许可证** · [MIT](LICENSE)

Benchmark data and model weights retain their upstream terms. 基准数据与模型权重沿用各自的使用条款。
