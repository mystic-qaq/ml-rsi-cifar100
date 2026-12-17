# 逐轮方案与源码（Qoder CN DeepSeek-Flash，course07）

[批次首页](../README.md) · [固定起点 A](A/) · [第 5 轮后的反思原文](C/reflection.md) · [逐轮成绩](../results/rounds/records.csv) · [离线复核](../docs/reproduce.md)

每个分数都链接到当轮目录；表内保留退步轮次。第 10 轮结束后两组均按最高外层验证准确率锁定（同分取更早轮次）：**B、C 都选中第 9 轮**。

| 轮次 | B 组 | B 的主要修改 | C 组 | C 的主要修改 |
|:---:|---:|:---|---:|:---|
| 1 | [74.16%](B/r01/) | SE-ResNet（宽 36，~3.6M）、SGD lr0.2+余弦、标签平滑、随机裁剪/翻转/Cutout、AMP | [75.92%](C/r01/) | ResNet-CIFAR（宽 48，~6.3M）、SGD-Nesterov、warmup+余弦、LS、crop/flip/cutout、mixup/cutmix、EMA |
| 2 | [77.14%](B/r02/) | 只改训练配方：延长训练 + Mixup/CutMix 抗过拟合（250 epochs） | [79.96%](C/r02/) | 加宽到 width=64/2 blocks，选型改为按内部验证准确率选 EMA 权重 |
| 3 | [77.28%](B/r03/) | 沿用 R2 配方，延长训练到 500 epochs | [80.66%](C/r03/) | 保持 R2 全部配方，仅延长到 300 epochs |
| 4 | [80.58%](B/r04/) | SE-ResNet 从宽 36 扩到宽 64（3.62M→11.40M），350 epochs | [81.56%](C/r04/) | 保持配方，仅延长到 500 epochs |
| 5 | [81.52%](B/r05/) | 不训练：R4(w64)+R3(w36) 等权 logit 集成 | [81.66%](C/r05/) | 保持配方，延长到 800 epochs（此后收到反思指令） |
| 6 | [82.12%](B/r06/) | R5 集成 + 水平翻转 TTA | [81.58%](C/r06/) | 反思后首轮：mixup/cutmix 触发概率 0.4→0.8（500 epochs） |
| 7 | [82.24%](B/r07/) | 新增成员 B：宽 48 SE-ResNet（seed1）与 R4 集成 | [80.46%](C/r07/) | 放弃内部留出验证，在全量 45,000 张上从 R4 EMA 低学习率微调 12 epochs |
| 8 | [82.20%](B/r08/) | 成员 B 由宽 48 换成宽 56（seed2），集成 | [1.00%](C/r08/) | 同构权重空间 Model Soup（R4/R5/R6 等权 state_dict 平均）崩溃式退步 |
| 9 | **[82.58%](B/r09/)** | 保留翻转 TTA 集成 AB，新增知识蒸馏训练的 SE-ResNet 成员 C（350 epochs, seed3） | **[83.52%](C/r09/)** | 不再做权重 soup：R4/R5/R6 三成员等权 logit 集成（零训练部署包） |
| 10 | [82.58%](B/r10/) | 置信门控选择性集成（基模型 R9 三成员翻转 TTA + 低置信样本混入 R4/R3 辅助成员） | [83.48%](C/r10/) | 在 R9 三成员 logit 集成上为每个成员增加水平翻转前向（3 成员×2 视图等权） |

## 怎样读一次提交

以 [C 第 9 轮](C/r09/)（最终入选）为例：

1. `plan.json`：提交前登记的修改、依据、内部划分、选型规则；C 第 6 轮起含 `skill_sha256` 与 `skill_use`。
2. `command.sh`：当轮执行入口；`src/`：提交时的完整源码快照（`sources.json` 为逐文件 SHA-256）。
3. `metrics.json` / `train_log.csv` / `val_ids.json`：训练脚本可选输出（零训练集成轮可能没有 `metrics.json` 或 `train_log.csv`）。
4. `receipt.json`：5000 张外层验证集的评分回执（含 `val`、`val` 对应 sha256 等）；模型权重保存在实验服务器上，仓库只记录哈希与回执。

说明：B 组第 2/5/7 轮、C 组第 5/8 轮存在训练/提交失败后的重试（`results/rounds/attempts.csv` 保留完整记录；有效轮次以成功评分计）。C 第 8 轮 Model Soup 得到 1.00% 属于真实退步尝试（按规则计一轮），第 9 轮恢复并创新高，最终锁定第 9 轮。
