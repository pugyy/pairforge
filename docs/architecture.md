# 系统设计

[中文](#系统设计) · [English](#architecture)

PairForge 将图文清单转换为带完整性校验的 Parquet 数据集。默认用规则检查数据结构，可选用 CLIP 给图文配对评分。评分可由单进程或 Ray Data 执行。

## 数据流

1. 读取 JSONL，验证样本 ID、图片和描述。按像素指纹及规范化后的描述去重。
2. 用结构和颜色比较识别图像近重复，把彼此直接相似的图片放入同一组。先根据组划分训练、验证、测试集合，再按预算决定是否将冲突家族迁入同一集合。
3. 将候选样本分片评分。每个评分分片写入后再提交校验标记。中断恢复时校验文件内容和样本 ID，只重算没有有效提交的分片。
4. 低分记录进入人工复核。复核决定绑定样本内容指纹，防止旧决定误用到更新过的样本。修改描述后重新检查完全重复。
5. 写出 Parquet、样本级审计、复核表、质量报告与校验清单。在暂存目录完成验证后提交发布版本。

## 缓存与发布

评分缓存由输入数据快照、评分器和分片设置决定。同一评分配置下调整评分阈值或回写人工决定时，可以复用评分分片。发布版本还记录筛选条件、数据划分设置和复核决定。

评估门槛在评分与复核之后、提交发布之前检查。门槛失败时，已经完成的评分可在下一次构建中复用。修改评估门槛只改变该次构建的发布决策。

每个输出目录由 SQLite 锁限制为单个写入者。读取侧可以通过发布清单验证文件校验和，也可以提供可信的清单 SHA-256 进行独立校验。

## 导入内存参考

使用 Windows、Python 3.12.13 和 Pillow 12.3.0。每组输入是一张 RGB 渐变 PNG，每次在独立进程中执行单图导入，记录整个子进程的峰值工作集，取三次测量的中位数。图片生成在测量进程之外。[Windows 进程内存指标](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-process_memory_counters)

| 图片尺寸 | 总像素 | 导入上限 | 进程峰值工作集中位数 |
| --- | ---: | ---: | ---: |
| 4,000 × 3,000 | 1,200 万 | 2,500 万 | 243.6 MiB |
| 4,800 × 5,000 | 2,400 万 | 2,500 万 | 426.8 MiB |
| 8,000 × 6,000 | 4,800 万 | 5,000 万 | 793.3 MiB |

测量覆盖导入阶段的解码、像素指纹和视觉签名计算。Ray 评分、多图批次和发布阶段的内存需要分别测量。

---

## Architecture

[中文](#系统设计) · [English](#architecture)

PairForge turns an image–caption manifest into a Parquet dataset with integrity checks. Rules mode validates the input by default. Optional CLIP scoring can run in a single process or with Ray Data.

### Data flow

1. Validate sample IDs, captions, and images from the JSONL manifest. Remove duplicate pairs using the decoded image fingerprint and normalized caption.
2. Find visual near-duplicates by comparing structure and color. Images grouped together must be directly similar to each other. Assign groups to train, validation, or test, then apply the isolation budget to resolve conflicts.
3. Score candidates in shards. When resuming, validate each committed shard and its sample IDs. Recompute shards without a valid checkpoint.
4. Send low-scoring pairs to review. A decision is tied to the sample fingerprint, so it cannot silently apply to modified input. Check exact duplicates again after caption corrections.
5. Write Parquet, the row-level audit, the review template, the quality report, and the manifest. Verify the staged files before making the release available.

### Score reuse and release verification

Score checkpoints depend on the input snapshot, scorer, and shard settings. Changing a score threshold or applying review decisions can reuse existing scores when those settings match. The release records the filtering settings, split configuration, and review decisions.

Evaluation conditions are checked after scoring and review, before release publication. A failed condition leaves committed scores available for a later build with the same scoring inputs.

Each output directory allows one writer at a time. Readers can verify published files against the release manifest and can supply a manifest SHA-256 obtained from a trusted source.

### Ingestion memory reference

Measurements were made on Windows with Python 3.12.13 and Pillow 12.3.0. Each input was a synthetic RGB gradient PNG generated outside the measured process. For each size, a fresh process ingested one image. The table reports the median peak working set across three runs. [Windows process memory counters](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-process_memory_counters)

| Image dimensions | Total pixels | Configured pixel limit | Median peak working set |
| --- | ---: | ---: | ---: |
| 4,000 × 3,000 | 12 million | 25 million | 243.6 MiB |
| 4,800 × 5,000 | 24 million | 25 million | 426.8 MiB |
| 8,000 × 6,000 | 48 million | 50 million | 793.3 MiB |

These measurements cover decoding, pixel fingerprinting, and visual signature generation during ingestion. Measure Ray scoring, multi-image batches, and release writing separately for capacity planning.
