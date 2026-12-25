<div align="center">

<img src="docs/pairforge.svg" width="100%" alt="PairForge — Image–text dataset curation">

[![PairForge checks](https://github.com/pugyy/pairforge/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/pugyy/pairforge/actions/workflows/check.yml)
[![Version](https://img.shields.io/badge/version-2.0.0-315de4)](https://github.com/pugyy/pairforge/tags)
[![Python](https://img.shields.io/badge/python-3.11%E2%80%933.13-356599)](pyproject.toml)
[![License](https://img.shields.io/badge/license-MIT-00856c)](LICENSE)

**清洗图文训练数据，让已知评估样本远离训练集。**

[English](README.md) · [快速开始](#快速开始) · [保护评估集](#保护评估集) · [系统设计](docs/architecture.md#系统设计) · [评估方法](docs/evaluation.md#评估方法)

</div>

PairForge 把本地图片和 JSONL 清单转换为**可追溯的 Parquet 训练数据集**。它能检测近重复图片，将相关样本放在同一集合，支持离线复核图文描述，并在交付前逐条核对数据。

**离线即可起步。** 核心依赖只有 Pillow、NumPy 和 PyArrow。需要模型评分或并行执行时，再启用 CLIP 或 Ray Data。

## 为什么用 PairForge

| 数据迭代中遇到的问题 | PairForge 的处理方式 |
| --- | --- |
| 评估集照片换了文件名和描述，又进了训练清单 | `--protect` 针对已校验的发布物检查相同像素、视觉近邻、间接关联和业务分组，逐行记录拦截依据。 |
| 只改了几条描述，却要重新评分 | 按样本内容复用已提交的结果。清单重排、调整评分分片和修改阈值时，仍可复用有效分数。 |
| 同一个商品、场景或人物有多张照片 | `group_id` 绑定相关记录。`family` 策略在筛选和人工复核后按完整家族划分。 |
| 人工修正了描述 | 旧分数留在审计中，训练数据里的评分置空。重新查重后生成新版本。 |
| 数据马上要交给训练团队 | 预演发布门槛，固定清单摘要，重新检查交付图片、描述、集合归属和复核队列。 |

若甲图接近乙图，乙图又接近丙图，它们就属于同一**视觉家族**。即使中间的乙图未被接收，仍可能暴露甲、丙之间的关联。大幅裁剪、遮挡、强编辑和语义相似的内容可能漏检。

## 快速开始

安装 [uv](https://docs.astral.sh/uv/)，在 PowerShell 中运行以下命令。示例使用仓库内的合成图片和固定分数，无需 API 密钥、GPU 或模型下载。

```powershell
git clone https://github.com/pugyy/pairforge.git
cd pairforge
uv sync --locked --python 3.12
$demo = uv run --locked python examples/workflow.py --output demo-output/quickstart | ConvertFrom-Json
$demo.report_before
```

打开最后一行输出的 HTML 文件，找到蓝色方块。原始描述把它写成了绿色三角形。示例把文字改成已有的蓝色方块描述，触发修订后查重，因此只保留原有图文对。

| 输入 | 接收 | 待复核 | 拒绝 | 训练 / 验证 / 测试 |
| ---: | ---: | ---: | ---: | ---: |
| 12 | 7 | 1 | 4 | 5 / 1 / 1 |

示例还会在一笔评分事务中强制中断进程，比对恢复构建和正常构建的文件摘要，再用原版留出集保护下一批数据。结果保存在 `summary.json` 和 `version-diff.json`。重复运行演示时换一个输出路径。

## 处理自己的数据

把清单保存为 `data/samples.jsonl`，使用 UTF-8 编码，每行一个 JSON 对象。图片路径相对清单所在目录。同一图片配多条描述时，每条图文对使用不同的 `sample_id`。

```json
{"sample_id":"bike-01-a","source":"catalog","source_image_id":"photo-01","image_path":"images/bike.jpg","caption":"一辆红色自行车斜靠在砖墙边。","group_id":"catalog:bike-01"}
```

`group_id` 是可选字段，在全部来源之间共享，建议跨版本保持一致。默认 `auto` 策略在有效记录中存在业务分组时选择 `family`，否则使用基于哈希分桶的 `adaptive`。

```powershell
$base = uv run --locked pairforge build data/samples.jsonl --output out --split-strategy family --progress | ConvertFrom-Json
uv run --locked pairforge verify $base.release --deep --manifest-sha256 $base.manifest_sha256
uv run --locked python examples/load_release.py $base.release
```

标准输出只有一份 JSON，进度写入标准错误。把 `release` 和 `manifest_sha256` 记录到训练任务中，单独保存可信摘要，便于交付后核验。

### 保护评估集

以一份已校验的发布物为参考。默认保护其验证集和测试集内已接收的图片。新清单中命中的关联样本会在评分前被排除，换描述也不会放行。

```powershell
$protect = @("incoming/samples.jsonl", "--output", "out", "--protect", $base.release, "--protect-manifest-sha256", $base.manifest_sha256)
$plan = uv run --locked pairforge build @protect --dry-run | ConvertFrom-Json
$plan.quality.protection
```

检查计划后移除 `--dry-run` 发布。若专门的评估语料全部存于参考版本的训练集，可用 `--protect-split train`。重复该参数可同时选择多个集合。

```powershell
$next = uv run --locked pairforge build @protect | ConvertFrom-Json
uv run --locked pairforge verify $next.release --protect $base.release
uv run --locked pairforge diff $base.release $next.release --out out/changes.json
```

新版本只包含本次输入的数据，原评估集继续单独使用。`diff` 会显示同 ID 的变化，也会按像素、文件和业务组查找旧留出集进入新训练集的记录。要拦下视觉近邻，请在构建时使用 `--protect`。

### 评分与人工复核

```powershell
$score = @("data/samples.jsonl", "--output", "out", "--scorer", "clip", "--threshold", "0.20", "--review-previews", "48")
$scored = uv run --locked --extra clip pairforge build @score | ConvertFrom-Json
$scored.report
```

`0.20` 是演示阈值。正式筛选前，请用[目标语料的标注数据校准](docs/evaluation.md#评估方法)。低分样本和被模型截断的描述会进入复核。若需要并行评分，在 `pairforge` 前再加 `--extra ray`，构建参数中加 `--executor ray --workers 2`。

在离线报告里按来源或描述搜索，选择**保留、修正、拒绝**，然后导出 CSV。把下载的文件保存为 `decisions.csv`，沿用原构建配置。

```powershell
$revised = uv run --locked --extra clip pairforge build @score --reviews decisions.csv | ConvertFrom-Json
uv run --locked pairforge diff $scored.release $revised.release
```

- **预览和隐私**。默认不嵌入待审图片。启用 `--review-previews` 后会加入指定数量的缩略图。报告仍包含待审描述和编号，审计与复核材料只应交给有权限的读者。
- **大规模队列**。报告最多展示分数最低的 200 条，`review-template.csv` 包含完整待审清单。用 `review-export RELEASE --sample-id ID --out review.csv` 抽查已接收样本。
- **多人协作**。可重复传入 `--reviews` 合并互不重叠的 CSV。需要继续生效的旧决定也应一并传入。重复决策或过期指纹会阻止构建。

### 设置发布条件

```powershell
uv run --locked pairforge build data/samples.jsonl --output out --split-strategy family --min-eval-rows 100 --min-accept-rate 0.85 --max-review-rate 0.05 --dry-run
```

上面的例子要求验证和测试集各至少 100 条，视觉家族不交叉，接收率至少 85%，待审率最多 5%。`--dry-run` 会评分并保存可复用的缓存，不会生成发布目录。预演未达标时退出码为 `3`。[门槛与退出码说明](docs/evaluation.md#评估方法)

### 分批读取

```python
from pathlib import Path
from pairforge.pipeline import iter_split_batches, verify

release = Path("替换为构建返回的 release 路径")
verify(release)
for batch in iter_split_batches(release, "train", columns=["sample_id", "caption", "image"]):
    print(batch.num_rows)
    break
```

小数据集保留 `train.parquet`、`validation.parquet`、`test.parquet` 三个文件。较大的集合按图片字节量分卷，清单按读取顺序列出全部文件。可直接参考 [PyTorch 流式读取](examples/load_training_batch.py)和[交付格式](docs/architecture.md#系统设计)。

## 可复现实验

以仓库内的脚本生成 **20 个视觉家族、1,000 张图片**，比较两种策略。

```powershell
uv run --locked python examples/measure_isolation_budget.py
```

| 策略 | 保留样本 | 训练 / 验证 / 测试 | 跨集合家族 |
| --- | ---: | ---: | ---: |
| 自适应，隔离预算 10% | 905 | 834 / 29 / 42 | 12 |
| 自适应，隔离预算 0% | 1,000 | 1,000 / 0 / 0 | 0 |
| **完整家族划分** | **1,000** | **800 / 100 / 100** | **0** |

这组结果来自指定合成数据。真实比例会受家族大小和过滤结果影响。若全部图片属于一个家族，无法从中生成三个独立集合。

公开图文基准使用 [SugarCrepe](https://github.com/RAIVNLab/sugar-crepe) 中的 64 张 COCO 图片，每张配一条正确描述和一条困难负例。本次 CPU 实测，CLIP 在 **32 张留出图片中有 28 张**将正确描述排在前面。这个指标衡量该切片上的配对排序能力。[实验设置、区间和复现命令](docs/evaluation.md#评估方法)

## 工程文档

- [系统设计与 1.x 迁移](docs/architecture.md#系统设计)介绍资源边界、缓存身份、交付结构和旧版本兼容。
- [评估方法与质量门槛](docs/evaluation.md#评估方法)说明集合独立性、漏检风险和复现实验。
- [完整示例](examples/workflow.py)演示中断恢复、人工复核、版本对比和评估集保护。

本地开发检查可运行 `uv run --locked pytest -q`、`uv run --locked ruff check src tests examples` 和 `uv run --locked mypy src/pairforge`。

[MIT 许可证](LICENSE) · 模型与基准数据沿用各自的上游使用条款。
