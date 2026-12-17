# DeepSeek-Flash 配对实验（course07，Qoder CN）

**第二批 B/C 配对实验：沿用相同的任务、初始提示和服务端评分规则，改用不同的模型与客户端。** 本批由 **Qoder CN CLI 调用 `DeepSeek-Flash`**（`--reasoning-effort max`）独立运行 B、C 两组，各从同一个 SmallCNN 起点完成 10 次外层评测；C 组第 5 轮后收到与 course06 逐字节一致的反思指令并冻结一份 [Skill](experiments/C/reflection.md)。全部 20 轮代码快照、逐轮计划/回执、隐藏测试回执与客户端差异记录见本目录。

[逐轮方案与源码](experiments/README.md) · [实验设计与异常处理](docs/method.md) · [离线复核](docs/reproduce.md) · [三组结果表](results/final/三组隐藏测试.csv)

## 隐藏测试结果

| 方案 | 入选版本 | 外层验证 | 隐藏测试 | 答对 / 10,000 | 较 A 提升 | CPU 推理 |
|:---|:---:|---:|---:|---:|---:|---:|
| [A · SmallCNN](../experiments/A/) | 初始 | 61.60% | **62.01%** | 6,201 | — | 4.33 秒 |
| [B · 固定流程](experiments/B/r09/) | 第 9 轮 | 82.58% | **82.16%** | 8,216 | +20.15 个百分点 | 54.08 秒 |
| [C · 第 5 轮后反思](experiments/C/r09/) | 第 9 轮 | 83.52% | **82.96%** | 8,296 | +20.95 个百分点 | 52.19 秒 |

- 两组都比起点提高 20 个百分点以上；**C 在隐藏测试中比 B 多答对 80 张（+0.80 个百分点）**；外层验证上 C 第 5–10 轮最佳（83.52%）比 B（82.58%）高 0.94 个百分点。
- 两组都是单次运行（各 1 个 B/C 配对），结果只具描述性，不足以说明反思有稳定优势。
- 三份模型按外层成绩锁定（B、C 均为第 9 轮；B 第 10 轮外层同分 82.58%，按规则取更早的第 9 轮）后，在与 course06 **同一台 a100、同一 16 线程 CPU 评测协议**（墙钟 300 秒、累计 CPU 4800 秒、batch 512、10,000 张）下统一测试；推理时间含模型加载。

## 与 GPT-6.3-Astra 批次（[course06](../README.md)）对比

| 项目 | GPT-6.3-Astra（course06） | Qoder CN DeepSeek-Flash（course07） |
|:---|---:|---:|
| 模型入口 | 本机 Codex CLI（`codex-max`） | Qoder CN CLI 1.1.114（Linux）+ 本机 loopback shim；仓库原版 `client/local_agent.py`（`chat` 适配器） |
| 推理强度 | `model_reasoning_effort="max"` | `--reasoning-effort max` |
| 初始提示 / 服务端代码哈希 | 同一份（`94fa21bc…` / `47cc740c…`） | **完全相同** |
| 数据 / A 基线 / 外层 5000 验证 / 隐藏 10,000 测试 | 同一套 | **完全相同** |
| B 隐藏测试 | 85.44%（8,544） | **82.16%**（8,216） |
| C 隐藏测试 | 85.51%（8,551） | **82.96%**（8,296） |
| C − B（隐藏测试） | +0.07 个百分点（+7 张） | **+0.80 个百分点（+80 张）** |
| B / C 外层验证最佳 | 85.64% / 85.02% | 82.58% / 83.52% |
| 后五轮提升（B / C） | +1.32pp / +0.34pp（差值 −0.98pp） | **+1.06pp / +1.86pp（差值 +0.80pp）** |
| 第 5 轮起点差（C−B） | +0.36pp | +0.14pp |
| 调用次数（B / C） | 728 / 631 | 391 / 278 |
| GPU 命令累计（B / C） | 37,971.8s / 34,379.6s | 14,462.5s / 22,149.7s |
| 推理/交互耗时 ai_s（B / C） | 见 course06 报告 | 35,950.3s / 31,277.4s（Qoder 不返回 token 数，按 credits 计：本批共 3,129.48 credits / 667 次调用） |
| 失败尝试（不计轮次） | B 5 轮重建等 | B 4 次 / C 2 次（`results/rounds/attempts.csv`） |

**结论提示**
- 两个模型在两个批次中都表现出 C 略高于 B 的隐藏测试分数，但本次 DeepSeek-Flash 的 C−B 差距更大（+0.80pp），且 C 的外层验证也更高；同时它的整体分数低于 GPT-6.3-Astra 约 2.5–3.3 个百分点。
- 模型不同，**客户端/入口也不同**（Codex CLI vs Qoder CN CLI + shim、系统提示与交互开销不同），且每模型仅一对独立运行；因此差异不能直接归因于模型能力本身。对比时需同时披露调用/算力投入与客户端差异（详见 [docs/method.md](docs/method.md)）。

## 逐轮外层验证准确率

| 轮次 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B | 74.16 | 77.14 | 77.28 | 80.58 | 81.52 | 82.12 | 82.24 | 82.20 | **82.58** | 82.58 |
| C | 75.92 | 79.96 | 80.66 | 81.56 | 81.66 | 81.58 | 80.46 | 1.00 | **83.52** | 83.48 |

- **C 第 8 轮：** 内部验证触发了回退，但评测器拒绝重复提交已经评分的 R4。之后送评的是权重平均候选（Model Soup），外层准确率 1.00%。这个分数不是回退模型的分数。见[提交记录](results/rounds/attempts.csv)。
- **C 的入选部署：** [第 9 轮](experiments/C/r09/src/submit_r9.py)对 R4/R5/R6 的 logits 等权平均，不新增训练；翻转 TTA 只用于内部诊断，没有进入导出模型。第 10 轮才在部署中加入水平翻转，外层 83.48%，未超过第 9 轮的 83.52%，因此没有入选。
- **B 的入选部署：** 第 9 轮在带翻转 TTA 的集成中加入一个用知识蒸馏训练的成员。两组入选模型的差异见[最终评测说明](docs/method.md#5-统一隐藏测试)。

## 从哪里开始

| 想了解的问题 | 入口 |
|:---|:---|
| 两组看到了什么、怎样算一轮 | [共同首轮提示](protocol/initial.txt) · [C 组反思指令](protocol/intervention.txt) · [数据划分](protocol/data.json) |
| 模型与客户端差异、公平性、异常与偏离 | [docs/method.md](docs/method.md) · [客户端说明](client/README.md) |
| 每轮具体改了什么 | [20 次提交索引](experiments/README.md) · [逐轮成绩](results/rounds/records.csv) · [重试记录](results/rounds/attempts.csv) |
| 两组花了多少资源 | [调用与计算统计](results/rounds/runs.csv) · [配对汇总](results/rounds/pairs.csv) |
| 最终评了哪三份模型 | [锁定清单](results/final/selection.json) · [权重 SHA-256](results/final/SHA256SUMS) · [评分回执](results/final/test_results.json) · [协议记录](results/final/protocol.json) |

离线复核（仓库根目录，Python 3.10+）：

```sh
python -I -B -X utf8 tools/verify_deepseek.py
```

仓库保存代码、实验记录、报告与权重哈希；模型文件（B 第 9 轮 85.8MB、C 第 9 轮 137.3MB）与隐藏测试样本留在实验服务器上，不随仓库分发。详见 [docs/reproduce.md](docs/reproduce.md)。
