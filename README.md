# PairForge 1.7.3 · 图文训练数据生产管线

从图片与描述清单构建可追溯的训练数据集。支持规则校验、完全重复图文去重、CLIP 图文评分、人工复核回写、断点续跑、数据版本对比和 Ray Data 批量处理。发布结果包含 Parquet、审计记录、复核表、HTML 质量报告和带校验和的发布清单。

[English quickstart](docs/README.en.md) · [系统设计](docs/architecture.md) · [评估与质量报告](docs/evaluation.md)

## 从这里开始

准备 Python 3.12 和 uv。以下 PowerShell 示例在项目根目录运行。第一次安装依赖需要联网，示例本身使用合成图片和固定分数。每次运行请选择新的输出目录。

```powershell
uv sync --locked --python 3.12
uv run --locked python examples/workflow.py --output demo-output/my-first-run
uv run --locked pytest -q
```

示例模拟分片中断，校验断点恢复结果，再回写一次人工修订并比较两个版本。输出目录中的 `summary.json` 提供报告位置，`version-diff.json` 记录样本变化。

## 用自己的文件

输入为 JSONL，每行一个对象，图片路径相对清单所在目录。`sample_id` 要唯一，由 1–160 个 ASCII 字母、数字或 `._:/-` 组成，并以字母或数字开头。

```json
{"sample_id":"set-a-001","source":"set-a","source_image_id":"photo-001","image_path":"images/photo-001.jpg","caption":"A red bicycle next to a wall."}
```

```powershell
$release = uv run --locked pairforge build my-data/samples.jsonl --output demo-output/my-data | ConvertFrom-Json
uv run --locked pairforge verify $release.release
uv run --locked python examples/load_release.py $release.release
```

默认单张图片上限为 2,500 万像素，以宽乘高计。`--max-image-pixels N` 可设为 1 到 5,000 万。超限图片在解码和评分前隔离，审计原因为 `image_too_large`。审计记录包含可读取的宽和高，发布清单记录所用上限。已发布样本的尺寸也写入 Parquet，由 `verify` 与审计记录交叉校验。[单图导入内存参考](docs/architecture.md#导入内存参考)

默认模式只检查结构。真实评分增加 `--extra clip` 与 `--scorer clip`。CLIP 和固定分数模式都必须显式设定 `--threshold`，低于阈值的样本暂不进入发布集合。规则模式不使用阈值。请用自己的人工标注样本校准阈值。CLIP 模式首次会下载固定版本的 CPU 模型。

在发布目录打开 `review-template.csv`，保留 `sample_id` 和 `sample_fingerprint` 两列。动作填 `keep`、`reject` 或 `correct`；修订时填写 `replacement_caption`，可加 `note`。保存副本，然后用**原始输入、相同的评分配置和原输出目录**重新执行 build，加上 `--reviews <决定表路径>`。项目生成新版，保持初版可读。低分清单来自首版；内容或状态变动导致决定过期时会拒绝回写。

```powershell
uv run --locked pairforge diff "<旧版路径>" "<新版路径>" --out demo-output/review-diff.json
```

`audit_row_count` 显示两个版本各自的审计总行数，包括无法解析出样本 ID 的行。

抽检已通过的样本时，先用下面的命令生成决定表，再按相同方法回写。CSV 包含来源图片的相对路径、描述、分数、原因和原状态。

```powershell
uv run --locked pairforge review-export "<发布路径>" --sample-id "set-a-001" --out demo-output/spot-check.csv
```

## 复现真实图文实验

下面下载固定版本 SugarCrepe 的 64 组配对及对应 COCO 图像。每张图对应一条匹配描述和一条困难负例。评估按图片分成两半，一半选阈值，另一半对比命中数。

```powershell
uv sync --locked --python 3.12 --extra clip --extra ray
uv run --locked --extra clip --extra ray pairforge fetch-benchmark demo-output/my-benchmark --pairs 64 --seed 42
$scored = uv run --locked --extra clip --extra ray pairforge build demo-output/my-benchmark/samples.jsonl --output demo-output/my-scores --scorer clip --threshold 0.20 --shard-size 16 | ConvertFrom-Json
uv run --locked --extra clip --extra ray pairforge evaluate $scored.release demo-output/my-benchmark/benchmark.json --budget 20 --out demo-output/my-benchmark/evaluation.json
uv run --locked --extra clip --extra ray python examples/load_training_batch.py $scored.release
```

评分实验保留包含错配的候选，用于评价模型；评分产物和人工审核后的训练数据承担不同用途。需要并行对照时使用下面这条命令，给它一个全新的输出目录。

```powershell
uv run --locked --extra clip --extra ray python examples/compare_executors.py demo-output/my-benchmark/samples.jsonl demo-output/my-executors
```

也可以直接在 build 里指定 `--executor ray --workers 2`。模型在 worker 初始化时加载，主进程负责提交评分分片。

## 控制视觉隔离

`--max-isolation-rate` 默认 0.10，按前置校验和去重后的候选行计量。设为 0 时，因视觉冲突的行不会被隔离，连通家族可能集中到单个集合。设为 1 时保持初始划分，通过隔离阻止直接相似的图片跨集合。评估前看 HTML 报告顶部的 **Evaluation readiness**。它会标出空集合和跨集合的视觉家族，并在 `quality.json` 中列出各集合的家族数。视觉家族由直接近邻关系连接而成，计算包含连接不同组的已隔离样本。

需要发布具备三路评估结构的数据时，给 build 加上 `--require-evaluation`。只有训练、验证、测试三个集合均非空，且任何已检测的视觉家族都只出现在一个集合中，才会发布。训练集可正常单独发布，评估数据可以从独立来源准备。

需要最低样本量时，可给 build 单独指定 `--min-eval-rows N`。它会同时检查三路家族独立结构，并要求验证集和测试集**各自**至少有 N 条最终接受的图文样本。例如 `--min-eval-rows 100` 要求两个集合各 100 条。构建默认不设最低行数，阈值按评估目标选择。类别覆盖和检测器之外的泄漏仍需另行检查。

用于内部分析等允许共享家族的场景，可以同时指定 `--eval-size-only --min-eval-rows N`。此时只按验证集和测试集各自的行数决定是否发布，报告仍显示空集合、家族交叉和真实评估状态。

用 `uv run --locked python examples/measure_isolation_budget.py` 复现 20 个家族的预算对照。

## 代码入口

| 文件 | 负责 |
| --- | --- |
| [cli.py](src/pairforge/cli.py) | 导入、构建、校验、版本对比和基准评估的命令行接口 |
| [pipeline.py](src/pairforge/pipeline.py) | 数据校验、图像分组、分片恢复、写 Parquet、提交发布 |
| [models.py](src/pairforge/models.py) · [executors.py](src/pairforge/executors.py) | 固定或真实评分，以及本地和 Ray 两种执行 |
| [reviews.py](src/pairforge/reviews.py) · [reporting.py](src/pairforge/reporting.py) | 人工确认、版本差异、HTML 和 CSV |
| [benchmark.py](src/pairforge/benchmark.py) | 公开数据来源、按图校准、留出评估和随机基线 |

构建按输出目录实施单写入者约束。80/10/10 是初始分桶目标，最终比例受数据分布和隔离预算影响。近重复检测可能漏掉裁剪、遮挡或语义近似。分布式存储、多机吞吐和下游模型效果需要针对部署环境与数据独立验证。

## 校验发布归档

常规测试含一份由合成图片生成的旧格式发布物。持有历史输出时，可逐个校验指定目录下的所有发布目录。

```powershell
uv run --locked pytest -q tests/test_release_compatibility.py --release-archive demo-output
```

`verify` 和 `diff` 支持读取 0.1.0 发布物。人工复核导出需要样本指纹。要复核没有指纹的旧版样本，请先从源数据重新构建。

## 许可证

项目代码和自生成示例使用 [MIT 许可证](LICENSE)。CLIP、SugarCrepe 和 COCO 等外部资源遵循各自的说明与使用条款。
