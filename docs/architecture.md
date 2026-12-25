# 系统设计

[中文首页](../README.zh-CN.md) · [English](#architecture) · [评估方法](evaluation.md#评估方法)

## 一次构建如何完成

1. 逐行读取 UTF-8 JSONL，同时计算原始字节摘要。保留每个物理行的审计记录，包括空行、编码错误、重复 JSON 键和无效记录。首行可带 BOM。
2. 在清单所在目录内查找普通图片文件。先检查压缩文件字节数，再按图片头检查像素数。相同路径只读取一次用于导入，同一文件摘要可命中跨构建的特征缓存。
3. 将 EXIF 方向应用到图像，按宽高和 RGBA 像素生成指纹。计算视觉特征、CLIP 评分和预览时均使用白底 RGB。图文精确查重使用像素指纹和经过大小写折叠、NFC 及空白归一化的描述。
4. 若启用参考集保护，先校验参考发布物，从指定集合的已接收图片重建索引，找出相同像素、直接近邻、业务组和间接关联。拦截发生在模型评分前，人工复核不能绕过保护。
5. 按内容查询评分缓存，只提交缺失记录。低分或被截断的描述进入人工复核。校验复核指纹，处理修订后重复，再按所选策略确定集合归属。
6. 计算质量统计并检查门槛。用暂存目录写出文件，回读校验后在同一文件系统内重命名。已存在的同 ID 发布物必须校验通过才能复用。

## 输入契约

| 字段 | 约束 |
| --- | --- |
| `sample_id` | 必填，1 至 160 个字符，以 ASCII 字母或数字开头，其余允许字母、数字及 `._:/-`。同一图片的多条描述使用不同 ID。 |
| `source`、`source_image_id` | 必填，分别标明来源和上游图片标识。它们参与复核指纹。 |
| `image_path` | 必填，相对路径。拒绝绝对路径、目录外路径、Windows 设备名和备用数据流。 |
| `caption` | 必填，去掉首尾空白后非空，最多 32,768 个字符。 |
| `group_id` | 可选，全局业务分组。可为同一商品、受试者或拍摄序列指定稳定标识，建议加来源前缀。 |

每个物理行最多 1 MiB，含行尾。其他文本字段最多 4,096 个字符，另有更小上限时以较小值为准。图片文件上限默认 64 MiB，`--max-image-bytes` 最大 512 MiB。像素上限默认 2,500 万，`--max-image-pixels` 最大 5,000 万。支持当前 Pillow 可用的 JPEG、PNG、WebP、AVIF、GIF、BMP、TIFF、PPM 和 JPEG 2000 解码器。多帧图像单独拒绝。

## 交付契约

| 文件 | 内容 |
| --- | --- |
| `manifest.json` | `release_id`、构建配置、按集合排列的 `parts`、文件 SHA-256。通过独立渠道保存这个文件的摘要。 |
| `train.parquet` 等 | 已接收图文对。超过分卷目标的集合改用 `train-00000.parquet` 等编号文件。空集合仍有合法的空表。 |
| `audit.jsonl` | 输入行号、图片相对路径、来源、原始文件与像素摘要、家族、划分、分数、决策和原因。命中保护时增加 `protected_match`。 |
| `review.jsonl`、`review-template.csv` | 完整待审队列和带指纹的决定模板。 |
| `quality.json`、`report.html` | 最终统计和离线复核界面。界面仅显示最多 200 条待审记录和前 200 个来源，完整统计以 JSON 为准。 |

每个 Parquet 行包含 `sample_id`、`source`、`source_image_id`、`image_sha256`、`pixel_sha256`、`image_group_id`、`visual_family_id`、`group_id`、`image_width`、`image_height`、`image`、`caption`、`score`。`image` 保留原文件字节，可能包含 EXIF。宽高对应显示方向。读取示例使用 `display_rgb` 统一方向和透明背景。规则模式和人工修订后的描述允许空分数。

`--part-size-mib` 默认为 512，按图片负载累计，不等同于精确文件大小。单条超限样本会独占一卷。行组最多 32 条，目标图片负载为 32 MiB，超大单图独占一个行组。训练程序先 `verify`，再用 `iter_split_batches` 或 `split_paths` 消费已声明的分卷。

## 缓存和运维

- 一个输出目录同时只允许一个写入者。使用支持可靠文件锁和同卷重命名的本地文件系统。Ray 执行器启动本地实例，最多 8 名 worker，模型按 worker 单独加载。
- `state/cache-v2.sqlite3` 存储图像签名和评分，内容包括小尺寸图像特征。每次导入仍计算文件摘要。评分缓存绑定样本指纹、模型修订、预处理和数值配置。调整阈值、分片大小和人工决定可以复用原分数。损坏的条目按未命中处理。整库损坏时，确认无构建运行后移除缓存库，再从源文件重建。
- `release_id` 绑定构建配置和规范化审计摘要。输入顺序、依赖版本、划分、分卷和复核会影响版本身份。发布门槛只决定是否放行，保存在命令结果的 `gates` 中。保留该结果作为作业记录。
- `verify` 检查文件、原始图片字节摘要、样本归属、评分、复核队列、划分和质量统计。`--deep` 重新解码发布图片，检查像素指纹、显示宽高和跨集合近邻。`--protect` 额外核对指定参考集。离线交付物无法重建已排除的原图，完整复演需保留输入快照。
- 独立可信摘要才能确认发布物来源。未经授权不要分享原图、缓存、审计、复核文件、报告或报告中的缩略图。临时 CSV、版本对比和人工修订请写在发布目录之外。
- 解码和 Parquet 读写按批进行，元数据和视觉关系图驻留内存。极密集图像集的边数可能呈平方增长。按实际图库测量容量，避免按行数简单外推或将同一家族拆分到独立任务中。

## 从 1.x 迁移

Windows 上优先使用快速开始中的 Python 3.12。如果 Python 3.11 在中文项目路径上读取开发安装的 `.pth` 文件时出现 GBK 解码错误，请在干净环境执行 `uv sync --locked --python 3.11 --no-editable`，再用 `uv run --no-sync pairforge --version` 检查。后续命令沿用 `uv run --no-sync`，可选依赖在同步时添加。源码变更后需要重新同步。

`verify` 与 `diff` 保留旧版读取路径，已用 0.1.0 和 1.x 归档检查。没有样本指纹的早期发布物需从原始输入重建后才能导出决定。1.x 分片缓存不作为 2.0 评分依据。改用按清单读取分卷的接口，注意 EXIF 方向、人工修订的空分数和新版图片上限。相同输入重新构建会生成不同的 2.0 发布版本。

---

# Architecture

[English home](../README.md) · [中文](#系统设计) · [Evaluation](evaluation.md#evaluation)

## Build flow

1. Stream physical UTF-8 JSONL lines and hash the original bytes. Preserve an audit row for blanks, malformed records, invalid UTF-8 and duplicate JSON keys. An initial BOM is allowed.
2. Resolve regular image files relative to the manifest. Check compressed bytes and header dimensions before full decoding. Hash the current file even when reusing its features.
3. Apply EXIF orientation. Hash dimensions and RGBA pixels in strips. Use RGB on white for visual matching, CLIP and previews. Deduplicate on pixel identity and a case-folded, NFC-normalized caption with collapsed whitespace.
4. Optionally verify a frozen reference and rebuild signatures from its accepted images in selected splits. Exclude matches through pixels, direct neighbors, declared groups and transitive links before scoring. Human decisions cannot override an exclusion.
5. Query the per-sample cache. Score only misses and commit each shard atomically. Review low or truncated scores, validate decisions, check corrected duplicates and finalize split assignments.
6. Compute quality after review and evaluate publication gates. Read back the staged files before renaming the release directory on the same filesystem. Verify a pre-existing release before returning it.

## Input contract

| Field | Contract |
| --- | --- |
| `sample_id` | Required. 1–160 characters. Start with an ASCII letter or digit, then letters, digits or `._:/-`. Each caption of one photo needs its own ID. |
| `source`, `source_image_id` | Required source name and upstream image identity. Both are bound to the review fingerprint. |
| `image_path` | Required relative file. Absolute paths, escapes, Windows device names and alternate streams are rejected. |
| `caption` | Required nonempty text, at most 32,768 characters after trimming. |
| `group_id` | Optional global grouping key, stable across versions. Use source prefixes for unrelated namespaces. |

Each physical line is limited to 1 MiB including the newline. Other text fields allow up to 4,096 characters unless a smaller limit applies. Defaults are 64 MiB per compressed image and 25 million pixels. The maximums for `--max-image-bytes` and `--max-image-pixels` are 512 MiB and 50 million pixels. Single-frame JPEG, PNG, WebP, AVIF, GIF, BMP, TIFF, PPM and JPEG 2000 are supported when the corresponding Pillow decoder is available.

## Release contract

| Artifact | Contents |
| --- | --- |
| `manifest.json` | Release identity, configuration, ordered `parts` by split and file SHA-256 digests. Keep an independent copy of the manifest digest. |
| `train.parquet` and peers | Accepted samples. Multipart splits use numbered names such as `train-00000.parquet`. An empty split has a valid empty table. |
| `audit.jsonl` | Input line number, relative path, provenance, image digests, family, split, score, decision and reason. `protected_match` records the reference witness when present. |
| `review.jsonl` and `review-template.csv` | Full pending queue and fingerprint-bound CSV template. |
| `quality.json` and `report.html` | Final metrics and offline review. The HTML view contains at most 200 pending pairs and 200 sources. JSON has the complete counts. |

Each Parquet row contains `sample_id`, `source`, `source_image_id`, `image_sha256`, `pixel_sha256`, `image_group_id`, `visual_family_id`, `group_id`, `image_width`, `image_height`, `image`, `caption` and `score`. The binary `image` preserves original bytes, possibly including EXIF. Dimensions describe the displayed orientation. The training examples use `display_rgb` to align orientation and transparency. Rules-only and corrected rows have null scores.

`--part-size-mib` defaults to 512 and measures image payload, so physical file size varies. An oversized record gets a part of its own. Row groups hold at most 32 rows and target 32 MiB of image bytes. Oversized images have dedicated row groups. Verify first, then use `iter_split_batches` or `split_paths` to read the declared files.

## Operations and recovery

- Allow one writer per output root. Use a local filesystem with reliable file locking and same-volume rename. Ray starts a local instance with up to eight workers. Each worker loads its own model.
- `state/cache-v2.sqlite3` contains image signatures, including small visual features, and committed decisions. Keys bind sample content, model revision, preprocessing and numerical profile. Threshold, shard size and review changes can reuse scores. Invalid entries are recomputed. For a damaged database, stop writers, remove the disposable cache database and rebuild from the source snapshot.
- The release ID binds the configuration and canonical audit digest. Input order, dependency versions, allocation, partitioning and reviews can change it. Gate outcomes belong to the command's `gates` result. Archive it with the job record.
- `verify` checks checksums, payload identity, membership, scores, review queue, assignments and totals. `--deep` decodes published payloads to recompute pixel identity, dimensions and direct cross-split neighbors. `--protect` also checks the pinned reference. Retain input snapshots to reproduce excluded images that an offline release cannot reconstruct.
- Use a separately trusted digest to establish authenticity. Treat raw files, caches, audits, review documents and reports as sensitive. Keep edits and exports outside the immutable release directory.
- Image decoding and Arrow I/O are bounded in batches. Row metadata and the visual graph reside in memory. Dense neighborhoods can produce quadratic edge counts. Measure representative collections before scaling. Splitting connected families into independent jobs can undermine leakage checks.

## Migration from 1.x

On Windows, prefer Python 3.12 as in the quickstart. If Python 3.11 fails to decode an editable `.pth` on a non-ASCII project path, use `uv sync --locked --python 3.11 --no-editable` in a fresh environment. Check with `uv run --no-sync pairforge --version` and keep using `uv run --no-sync` for commands. Select extras at sync time and sync again after source edits.

Archived 0.1.0 and 1.x releases remain readable by `verify` and `diff`. Rebuild fingerprint-free legacy inputs before exporting review decisions. The 2.0 score cache starts fresh. Update readers to follow the part inventory, account for orientation-aware dimensions and nullable corrected scores, and check input limits. Rebuilding old inputs creates a new 2.0 release identity.
