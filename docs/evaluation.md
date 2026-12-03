# 评估与质量报告

[中文](#评估与质量报告) · [English](#evaluation-and-quality-reports)

HTML 报告和 `quality.json` 显示每个集合的样本数、视觉家族数、隔离比例和评估状态。视觉家族由直接近邻关系连接而成，例如甲与乙相似、乙与丙相似，三者属于同一家族。家族识别包含过滤掉的桥接样本。报告按最终接受的样本统计家族是否跨集合。

## 选择发布条件

| 参数 | 发布条件 |
| --- | --- |
| 默认 | 允许发布仅用于训练的数据，报告给出实际评估状态。 |
| `--require-evaluation` | 训练、验证、测试集合均非空，且任何已检测的视觉家族均不跨集合。 |
| `--min-eval-rows N` | 满足家族独立条件，且验证、测试集合分别至少有 N 条最终接受的样本。 |
| `--eval-size-only --min-eval-rows N` | 仅针对验证、测试集合分别检查最低样本量，报告继续显示家族交叉。 |

允许共享家族的模式适合样本浏览和定向分析。判断模型泛化能力时，还要考虑未检出的近重复、样本代表性和类别覆盖。

## 复现实验

```powershell
uv run --locked python examples/measure_isolation_budget.py
```

该实验生成 20 个视觉家族，每族 50 张图片，比较不同预算下的样本保留量、集合规模和跨集合家族数。使用真实图文对运行评分实验的命令见[公开基准](../README.md#公开基准)。

---

## Evaluation and quality reports

[中文](#评估与质量报告) · [English](#evaluation-and-quality-reports)

The HTML report and `quality.json` show sample counts, detected visual families per split, isolation rates, and evaluation readiness. A visual family is a connected set of similar images. If A is close to B and B is close to C, all three can belong to the same family. Excluded images still count as possible bridges when identifying families. The report uses the accepted rows to show whether a detected family spans published splits.

### Choose a publication policy

| Option | What publication requires |
| --- | --- |
| Default | A training-only dataset can be published. The report records its evaluation status. |
| `--require-evaluation` | Train, validation, and test must be nonempty. Each detected visual family must stay within one published split. |
| `--min-eval-rows N` | The family-independence condition must hold, and each of validation and test must have at least N accepted rows. |
| `--eval-size-only --min-eval-rows N` | Validation and test must each meet the row minimum. The report still shows any detected family overlap. |

Shared-family splits can be useful for inspecting samples or running targeted internal analyses. For generalization claims, also assess undetected duplicates, representativeness, and class coverage.

### Reproduce the isolation-budget example

```sh
uv run --locked python examples/measure_isolation_budget.py
```

The example creates 20 visual families of 50 images each. It compares retained rows, split sizes, and cross-split family counts across isolation budgets. See the [public benchmark](../README.md#public-benchmark) for the scoring workflow with real image–caption pairs.
