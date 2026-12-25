# 评估方法

[中文首页](../README.zh-CN.md) · [English](#evaluation) · [系统设计](architecture.md#系统设计)

## 先确定评估边界

**在同一批次内划分**时，`--split-strategy family` 把视觉家族与 `group_id` 形成的关联一起考虑。它按最终接收行数从大到小分配完整单元，目标比例为 80 / 10 / 10。只要有至少三个独立且非空的单元，每个集合都会获得样本。增加新图片或修改复核决定可能改变最优先分配的单元，所以结果不保证跨版本固定。

**需要跨版本保持独立**时，用 `--protect RELEASE` 指定固定评估集，并保存其清单摘要。默认选取参考发布物的验证集和测试集。若两个集合均无已接收记录，构建失败。报告中的拦截数按候选行计，已因完全重复被拒绝的记录不会重复计入。

| 审计原因 | 判定依据 |
| --- | --- |
| `protected_pixel` | EXIF 校正后的像素指纹相同，可覆盖无损转码和更换描述。 |
| `protected_near` | 满足结构、宽高比、整体颜色与局部颜色约束的直接近邻。 |
| `protected_group` | 业务组关联。分组键应当跨数据来源保持唯一。 |
| `protected_family` | 经过中间图片或业务分组传播的关联。 |

`protected_match` 给出参考集合、参考像素摘要、关联距离和上一跳像素摘要，便于沿审计记录追查误拦截。`verify NEW_RELEASE --protect RELEASE` 会核对参考版本并复查实际发布图片。

视觉近邻检测使用 64 位差值哈希，汉明距离不超过 4，宽高比相对差不超过 5%。16 × 16 白底 RGB 缩略图的平均通道差不超过 5，任一通道差大于 24 的位置最多 8 个。算法适合检测近重复。裁剪、遮挡、镜像和语义近似仍可能漏检。相似度链条也可能把不同样本连接到同一家族，重要身份边界应显式提供 `group_id`。

## 门槛和退出码

| 参数 | 发布要求 |
| --- | --- |
| 默认 | 允许发布只有训练集或未接收任何记录的结果。检查 `evaluation_readiness`。 |
| `--require-evaluation` | 训练、验证、测试均有样本，且已检测家族不跨集合。 |
| `--min-eval-rows N` | 在独立性要求之上，验证、测试各至少 N 条已接收记录。 |
| `--eval-size-only --min-eval-rows N` | 仅约束两个留出集的大小，仍报告家族交叉。 |
| `--min-accept-rate R` | 接收行数除以全部输入行数，必须大于等于 R。 |
| `--max-review-rate R` | 未处理的待审行数除以全部输入行数，必须小于等于 R。 |

所有门槛在人工复核后计算。`--max-isolation-rate` 单独限制自适应策略中因视觉冲突被隔离的候选行占比，默认 0.10。它不控制坏图、重复、保护集命中或人工拒绝的比例。`family` 策略把关联单元整体移动，不需要消耗此预算。

退出码 `0` 表示成功，`1` 表示构建或验证失败，`2` 表示命令解析失败，`3` 表示预演完成但门槛未通过，`130` 表示用户中断。预演的 `gates.violations` 会列出全部未通过项。

## 可复现实验

### 1. 视觉家族和业务分组

```powershell
uv run --locked python examples/measure_isolation_budget.py
uv run --locked python examples/measure_visual_index.py --catalog 1800 --noise 4000
```

第一条命令使用固定种子生成 20 个结构不同的家族，每个家族有 50 张颜色渐变图。自适应策略在 10% 预算下保留 905 条，12 个家族跨集合。完整家族划分保留 1,000 条，16 / 2 / 2 个家族分别进入训练、验证和测试集合。第二条命令对比密集结构桶与随机噪声，不包含图片解码时间。

### 2. CLIP 图文排序

首次下载请用空目录。相同参数再次运行时，程序核对已有清单与图片摘要并离线复用。更换种子、数量或遇到文件改动时，请指定另一个空目录。生成中断后，尚未完成的下载不会出现在清单里。

```powershell
uv run --locked pairforge fetch-benchmark demo-output/benchmark --pairs 64 --seed 42
$job = uv run --locked --extra clip pairforge build demo-output/benchmark/samples.jsonl --output demo-output/scored --scorer clip --threshold 0.30 --split-strategy family
$release = ($job | ConvertFrom-Json).release
uv run --locked pairforge evaluate $release demo-output/benchmark/benchmark.json --budget 20 --seed 2026
```

固定 [SugarCrepe replace_obj 版本](https://github.com/RAIVNLab/sugar-crepe/tree/0047054b243992f0fad63d6f64f7544862daf846) 和 [CLIP ViT-B/32 权重](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268)。64 张 COCO 图片各带一条匹配描述和一条困难负例。评估器使用全部原始评分，另按完整家族分成 32 个校准组和 32 个留出组。构建阈值决定待审队列，评估阈值仅在校准组上按 F1 选取。

| 指标 | 本次 CPU 运行 |
| --- | ---: |
| 留出集正确描述得分更高 | 28 / 32，即 87.5% |
| 配对排序准确率 Wilson 95% 区间 | 71.9%–95.0% |
| 校准阈值下留出集精确率 / 召回率 | 0.75 / 0.75 |
| 留出集最低分的 20 条中实际负例数 | 18 |

负例与正例等量，且来自特定任务。不要把这个阈值或精确率直接用于新语料。正式评估时应保留独立标注集，按来源、语言和图像类型抽查误判。

### 3. 运行边界

本地 Windows 11、i7-12700H、Python 3.12.13，使用锁文件依赖和 CPU 评分。在上面的 128 条图文对中，反转输入顺序并修改一条描述，复用 127 条、重算 1 条。只改阈值和评分分片大小时，全部 128 条命中。

另一批规则模式检查使用 12,000 张 32 × 32 RGB 随机 PNG，按每三张共享一个 `group_id`，分卷目标 4 MiB，评分事务 256 条。10 个分卷通过深度校验，集合大小为 9,600 / 1,200 / 1,200。两次热缓存复跑约 15 秒，包含重新读取文件和校验已有发布物。该结果不代表高分辨率图片、网络文件系统或多机性能。

---

# Evaluation

[English home](../README.md) · [中文](#评估方法) · [Architecture](architecture.md#architecture)

## Decide what must stay independent

**Within one intake**, `--split-strategy family` joins visual families connected by `group_id` and assigns whole units by descending accepted row count. It targets 80 / 10 / 10 and reserves a row-bearing unit for each split when three are available. New data or review changes can shift assignments between releases.

**Across versions**, use `--protect RELEASE` and pin the reference manifest digest. Validation and test are selected by default. An empty selection fails the build. Counts include candidates excluded by the reference, so an exact duplicate already rejected during ingestion is not counted twice.

| Reason | Evidence |
| --- | --- |
| `protected_pixel` | Identical EXIF-oriented pixels, including lossless transcodes with new captions. |
| `protected_near` | A direct visual match passing structure, aspect ratio and global and local color checks. |
| `protected_group` | A shared declared group. Keep the namespace consistent across sources. |
| `protected_family` | An indirect relationship through another image or declared group. |

Look at `protected_match` for the reference split, reference pixel digest, distance and preceding pixel. Use `verify NEW_RELEASE --protect RELEASE` to recheck published payloads against the pinned reference.

Visual neighbors must be within four bits of a 64-bit difference hash and within 5% relative aspect ratio. Their white-backed 16 × 16 RGB thumbnails must have a mean channel difference at most five, with at most eight locations differing by more than 24 in any channel. Crops, occlusions, mirroring and semantic equivalents can escape detection. Long chains may also connect distinct objects. Supply stable `group_id` values for known identity boundaries.

## Publication gates and exit codes

| Option | Requirement |
| --- | --- |
| Default | Training-only and empty results may be published. Read `evaluation_readiness`. |
| `--require-evaluation` | All three splits contain accepted rows and no detected family appears in multiple splits. |
| `--min-eval-rows N` | Require independence plus at least N accepted rows in each holdout. |
| `--eval-size-only --min-eval-rows N` | Enforce holdout sizes only. Family overlap stays visible. |
| `--min-accept-rate R` | Accepted rows divided by all input lines must be at least R. |
| `--max-review-rate R` | Pending rows divided by all input lines must be at most R. |

All gates use post-review data. The adaptive isolation budget `--max-isolation-rate` bounds the share of eligible candidates isolated for visual conflicts, default 0.10. It excludes other losses such as bad images, reference matches and human rejections. Family allocation moves complete units without spending this budget.

Exit codes are `0` for success, `1` for operational errors or blocked publication, `2` for command parsing errors, `3` for unmet dry-run requirements and `130` for interruption. A dry run reports all unmet conditions in `gates.violations`.

## Reproduction

### 1. Visual isolation

```sh
uv run --locked python examples/measure_isolation_budget.py
uv run --locked python examples/measure_visual_index.py --catalog 1800 --noise 4000
```

The first experiment generates 20 distinct structures, each with 50 tonal variants. The adaptive strategy retained 905 rows with a 10% budget and 12 families spanning splits. Family allocation retained all 1,000 rows with 16 / 2 / 2 families across train, validation and test. The second experiment measures dense structural buckets and random noise separately from decoding.

### 2. CLIP image–caption ranking

Start with an empty directory. Repeating the same command checks manifest and image digests and reuses the local dataset offline. Choose a fresh directory if the seed, sample count or files change. An interrupted download leaves no incomplete manifest.

```sh
uv run --locked pairforge fetch-benchmark demo-output/benchmark --pairs 64 --seed 42
uv run --locked --extra clip pairforge build demo-output/benchmark/samples.jsonl --output demo-output/scored --scorer clip --threshold 0.30 --split-strategy family
uv run --locked pairforge evaluate RELEASE demo-output/benchmark/benchmark.json --budget 20 --seed 2026
```

Replace `RELEASE` with the directory returned by the build. Each of 64 COCO images has a matching caption and a hard negative from the pinned [SugarCrepe replace_obj revision](https://github.com/RAIVNLab/sugar-crepe/tree/0047054b243992f0fad63d6f64f7544862daf846). We used the pinned [CLIP ViT-B/32 weights](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268). The evaluator considers every untouched score and separately partitions visual families into 32 calibration and 32 holdout groups. The build threshold controls the review queue. Only calibration labels select the evaluation threshold by F1.

| Metric | Observed CPU run |
| --- | ---: |
| Higher score for the matching caption on holdout | 28 / 32 (87.5%) |
| Wilson 95% interval for pair ordering | 71.9%–95.0% |
| Holdout precision / recall at the calibrated threshold | 0.75 / 0.75 |
| Mismatches among the 20 lowest holdout scores | 18 |

These balanced pairs represent one task. Recalibrate on representative data and audit false positives and misses by source, language and image type.

### 3. Operating envelope

Local Windows 11, i7-12700H, Python 3.12.13, locked dependencies and CPU scoring. Reversing the above 128 records and editing one caption reused 127 decisions and recomputed one. Changing only threshold and shard size reused all 128.

A separate rules-mode check used 12,000 random 32 × 32 RGB PNGs with one shared `group_id` per three images, 4 MiB part targets and 256-row transactions. Deep verification passed on ten parts containing 9,600 / 1,200 / 1,200 rows. Two warm runs took about 15 seconds each, including rehashing inputs and verifying the existing release. Measure full-resolution data, network filesystems and distributed training separately.
