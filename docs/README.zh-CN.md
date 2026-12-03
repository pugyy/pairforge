# PairForge

**从图文清单生成可追溯、可复核的训练数据集。**

PairForge 对图片和描述进行校验、去重和视觉分组，输出按版本管理的 Parquet 数据集。可选用 CLIP 给图文配对打分，将低分样本交给人工复核。评分分片支持断点恢复。

[English](../README.md) · [系统设计](architecture.md) · [评估与质量报告](evaluation.md)

## 快速开始

准备 Python 3.12 和 [uv](https://docs.astral.sh/uv/)。

```powershell
git clone https://github.com/pugyy/pairforge.git
cd pairforge
uv sync --locked --python 3.12
uv run --locked python examples/workflow.py --output demo-output/quickstart
```

示例使用合成图片和固定分数，演示分片中断、恢复校验、人工复核和版本对比。终端会打印 HTML 报告的位置，输出目录也包含 `summary.json` 和 `version-diff.json`。重复运行时选择新的输出目录。

## 使用自己的数据

在 `data/samples.jsonl` 中每行写一个 JSON 对象，图片路径相对于清单所在目录。

```json
{"sample_id":"bike-001","source":"catalog","source_image_id":"photo-001","image_path":"images/photo-001.jpg","caption":"A red bicycle next to a wall."}
```

```powershell
$result = uv run --locked pairforge build data/samples.jsonl --output demo-output/dataset | ConvertFrom-Json
uv run --locked pairforge verify $result.release
uv run --locked python examples/load_release.py $result.release
```

| 产物 | 用途 |
| --- | --- |
| `train.parquet`、`validation.parquet`、`test.parquet` | 发布样本，包含图片字节、尺寸、描述及可用的评分。 |
| `manifest.json`、`audit.jsonl` | 构建配置、文件校验值及逐行处理结果。 |
| `quality.json`、`report.html` | 拒绝与隔离统计、数据划分覆盖及评估可用性。 |
| `review.jsonl`、`review-template.csv` | 待复核样本及人工决策模板。 |

默认评分模式执行数据规则校验。单图默认上限为 2,500 万像素，可用 `--max-image-pixels N` 设置为 1 到 5,000 万。已发布样本的图片尺寸会在审计记录和 Parquet 之间交叉核对。

复核时，在模板中填写 `keep`、`reject` 或 `correct`，并为 `correct` 提供新描述。沿用原始输入、评分配置和输出目录，加 `--reviews <CSV 路径>` 重跑构建。使用 `pairforge diff <旧版本> <新版本>` 对比发布结果。比较结果也包含审计总行数。

## 划分与评估

使用 `--require-evaluation` 要求训练、验证、测试三个集合均有样本，且已检测到的视觉家族不跨集合。用 `--min-eval-rows N` 可进一步要求验证集和测试集各有至少 N 条样本。允许共享视觉家族的内部分析可加 `--eval-size-only`，报告仍会保留重叠信息。详情见[评估与质量报告](evaluation.md)。

## 公开数据基准

使用 SugarCrepe 的匹配描述与困难负例，结合 COCO 图片测试 CLIP 评分。阈值校准和留出评估按图像家族划分。

```powershell
uv run --locked --extra clip pairforge fetch-benchmark demo-output/benchmark --pairs 64 --seed 42
$scored = uv run --locked --extra clip pairforge build demo-output/benchmark/samples.jsonl --output demo-output/scored --scorer clip --threshold 0.20 | ConvertFrom-Json
uv run --locked --extra clip pairforge evaluate $scored.release demo-output/benchmark/benchmark.json --budget 20
```

示例阈值用于跑通流程。正式过滤前，用目标语料的人工标注样本校准阈值。可安装 `ray` 额外依赖，并用 `--executor ray --workers 2` 并行评分。

## 使用边界与验证

一个输出目录同一时间由一个写入进程管理。近重复检测可能漏过裁剪、遮挡或语义相似图片。数据代表性和多机性能需要针对实际部署验证。[系统设计与单图内存参考](architecture.md)

```powershell
uv run --locked pytest -q
uv run --locked pytest -q tests/test_release_compatibility.py --release-archive demo-output
```

第二条命令用于校验已有发布归档。常规回归测试包含合成数据生成的旧格式发布物。

## 许可证

代码和合成示例采用 [MIT](../LICENSE)。公开基准数据和模型权重沿用各自的使用条款。
