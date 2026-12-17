# CIFAR-100 模型改进实验

**一次结构化反思，能否让智能体在余下五轮做出更有效的改进？** 本批实验让两个独立运行的 GPT-6.3-Astra（Max）从同一个 SmallCNN 出发，各提交 10 次外层评测。只有 C 组在第 5 轮评分后收到反思指令，写下并在后五轮使用同一份 [Skill](experiments/C/reflection.md)。

[逐轮方案与源码](experiments/README.md) · [实验设计与异常处理](docs/method.md) · [离线复核](docs/reproduce.md) · [三组结果表](results/final/三组隐藏测试.csv)

## 第二批次：Qoder CN DeepSeek-Flash（course07）

在同一 V4.1 代码版本（`47cc740c…`）、同一数据/基线/初始提示（`94fa21bc…`）与同一 10 次外层评测协议下，新增一组由 **Qoder CN CLI 调用的 DeepSeek-Flash**（`--reasoning-effort max`，与 GPT 的 max 对齐）B/C 配对实验。全部材料（20 轮源码快照与逐轮计划/回执、隐藏测试回执、客户端差异、运行期空转看护变更与异常说明）见 **[deepseek-flash/](deepseek-flash/README.md)**。

| 模型批次 | B 隐藏测试 | C 隐藏测试 | C − B | B / C 最佳外层验证 |
|:---|---:|---:|---:|---:|
| [GPT-6.3-Astra（Max，course06）](#隐藏测试结果) | 85.44% | 85.51% | +0.07 个百分点（+7 张） | 85.64% / 85.02% |
| [Qoder CN DeepSeek-Flash（Max，course07）](deepseek-flash/README.md) | **82.16%** | **82.96%** | **+0.80 个百分点（+80 张）** | 82.58% / 83.52% |

- 两个模型批次中 C 的隐藏测试分数都略高于 B；DeepSeek-Flash 批次 C−B 更大（+0.80pp）但整体比 GPT 低约 2.5–3.3 个百分点。
- 每模型仅一对独立运行，且两个批次的**本地客户端入口不同**（Codex CLI vs Qoder CN CLI + loopback shim、系统提示与用量口径不同）；跨模型差异只能作描述性对照，详见 [deepseek-flash/docs/method.md](deepseek-flash/docs/method.md)。
- 离线复核：`python -I -B -X utf8 tools/verify.py`（course06）与 `python -I -B -X utf8 tools/verify_deepseek.py`（course07）。

## GPT-6.3-Astra 批次（course06）隐藏测试结果

| 方案 | 入选版本 | 外层验证 | 隐藏测试 | 答对 / 10,000 | 较 A 提升 | CPU 推理 |
|:---|:---:|---:|---:|---:|---:|---:|
| [A · SmallCNN](experiments/A/) | 初始 | 61.60% | **62.01%** | 6,201 | — | 3.98 秒 |
| [B · 固定流程](experiments/B/r10/) | 第 10 轮 | 85.64% | **85.44%** | 8,544 | +23.43 个百分点 | 86.30 秒 |
| [C · 第 5 轮后反思](experiments/C/r10/) | 第 10 轮 | 85.02% | **85.51%** | 8,551 | +23.50 个百分点 | 40.01 秒 |

两组都比起点提高了 23 个百分点以上。**C 在隐藏测试中多答对 7 张**，本次推理少用 46.29 秒。B 在外层验证上领先 0.62 个百分点。两组各运行一次，结果不足以说明反思具有稳定优势。

三份模型按外层成绩锁定后，在相同的 16 线程 CPU 环境中统一测试。推理时间包含加载模型。首次测试遇到累计 CPU 时间限制，调整后每份模型仍有 300 秒实际用时上限。[查看调整记录](docs/method.md#统一测试如何处理超时)

## 改进发生在哪几轮

![两组在五千张外层验证图像上的十轮准确率。C 在第八轮回落，第十轮两组均达到各自最高分。](docs/validation.svg)

从第 5 轮到第 10 轮，B 从 84.32% 提至 85.64%，C 从 84.68% 提至 85.02%。C 在第 8 轮尝试更轻的网络后降到 80.14%，最终保留第 7 轮的分支规则，只为难例增加一个模型。可对照 [C 的反思原文](experiments/C/reflection.md)、[第 8 轮计划](experiments/C/r08/plan.json)和[第 10 轮计划](experiments/C/r10/plan.json)阅读。

## 从哪里开始

| 想了解的问题 | 入口 |
|:---|:---|
| 两组看到了什么，怎样算一轮 | [共同首轮提示](protocol/initial.txt) · [C 组反思指令](protocol/intervention.txt) · [数据划分](protocol/data.json) |
| 本地智能体如何使用服务器 | [本地客户端](client/) · [训练和外层评分沙盒](sandbox/rsi_v4/) |
| 每轮具体改了什么 | [20 次提交索引](experiments/README.md) · [逐轮成绩](results/rounds/records.csv) · [重试记录](results/rounds/attempts.csv) |
| 两组花了多少资源 | [调用与计算统计](results/rounds/runs.csv) · [重复读取审计](results/interaction/重复读取审计.md) |
| 最终评了哪三份模型 | [锁定清单](results/final/selection.json) · [权重 SHA-256](results/final/SHA256SUMS) · [评分回执](results/final/test_results.json) |

下载仓库后可在本地打开 [HTML 评测报告](results/final/统一评测报告.html)。使用 Python 3.10 或更新版本，在仓库根目录运行以下命令即可离线核对归档。

```sh
python -I -B -X utf8 tools/verify.py            # course06（GPT-6.3-Astra）
python -I -B -X utf8 tools/verify_deepseek.py   # course07（Qoder CN DeepSeek-Flash）
```

仓库保存代码、实验记录、报告和权重哈希。训练数据、隐藏测试样本及模型文件留在实验服务器。离线核对使用已保存的评分回执，重新推理需要另行取得对应权重与评测环境。详见[复核说明](docs/reproduce.md)。
