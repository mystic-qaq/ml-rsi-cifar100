# 实验设计与异常处理（course07 · Qoder CN DeepSeek-Flash）

[批次首页](../README.md) · [20 次提交](../experiments/README.md) · [如何复核](reproduce.md) · [course06 方法（GPT-6.3-Astra）](../../docs/method.md)

## 1. 目的与对齐方式

本批是 course06 的**跨模型配对扩展**，用于回答：在同一任务、同一协议下，Qoder CN 的 **DeepSeek-Flash（Max）** 完成同样的 B/C 配对实验能取得什么结果、中途反思是否带来更大的后五轮提升。

严格对齐的要素：
- **同一服务端代码版本**：`rsi_v4` code hash `47cc740c61468dddc6f9b5d5ae51f40215a52058950a3b8d2c083ad150f6b667`（与 course06 相同，运行期间未改动）。
- **同一数据、A 基线、资材**：`arena_v4/assets` 同一份 45,000 训练池 / 5,000 外层验证 / 10,000 隐藏测试（a100）；SmallCNN 基线同一权重（SHA-256 `3860dae3…`）。
- **同一初始提示**：SHA-256 `94fa21bc8d7520900d91639ecbe4820d2353fd088254a0fb9a7c32195727496c`，与 course06 逐字节一致。
- **同一协议**：每组 10 次有效外层评分；提交前登记 `plan`（change/why/split/selection/epochs/seed）；每轮只评一个候选；失败重试只允许修复执行错误并保留原方案字段；C 组第 5 次成功评分后收到同一反思指令（SHA-256 `8f04c06a…` 的 `intervention.txt`），其 Skill 冻结并在第 6–10 轮注入且每轮填写 `skill_use`。
- **同一选型与最终测试**：第 10 轮后按 0–10 轮外层验证最高分锁定（同分取更早）；最终由同一台 a100 以同一 16 线程协议统一测试 A/B/C。

## 2. 模型与客户端入口（与 course06 的差异，必须一起比较）

| 项目 | GPT-6.3-Astra（course06） | Qoder CN DeepSeek-Flash（course07） |
|---|---|---|
| 模型 | `gpt-6.3-astra`（Codex Max，本机 Codex CLI） | `DeepSeek-Flash`（Qoder CN 模型列表显示名），经 **Qoder CN CLI 1.1.114（Linux）** 调用 |
| 适配器 | `codex-max`（`drivers.py` 的 `Native.codex`，`codex exec --json`） | `chat`（仓库 `client/local_agent.py` 原样，`client_sha256=8e622b361f161cd598362cf24817048959952856c02055bb00bafe4791b74080`）指向 server3090 本机 loopback shim |
| 推理强度 | `model_reasoning_effort="max"` | `--reasoning-effort max`（对齐 GPT 的 max） |
| 工具 | 禁用 shell/apps，只读 | `--tools ""` 禁用全部内置工具；Qoder CLI 仍暴露的内部 MCP 桥接工具 schema（`mcp_list/mcp_call`）均被 CLI 拒绝/返回空列表，不执行任何命令 |
| 系统提示 | Codex 默认（`--ignore-user-config --ephemeral`） | 用 `--system-prompt` 整体替换为极简“协议执行器 + 环境事实/工作方式”说明（见 §4） |
| 用量记录 | Codex 报告 token 数 | Qoder 返回的 usage token 为 0，不提供 token 计数；每次调用返回 `total_credits`（本批 667 次 shim 调用共 3,129.48 credits）；`runs.csv` 的 token 列为空，另有 `ai_s`（本机测得的每次调用延迟和） |

两者均为单次无状态调用（每次全新进程/会话），模型只看到 gate 渲染的 prompt（协议 + 全部 rounds 摘要 + 最近 4 条操作，最近一条输出最多 14,000 字符，更早的截为末尾 1,200 字符）。

## 3. 一轮如何计数、重试与退步

- 一次 `submit` 训练/导出 → 校验 TorchScript 并在 5,000 张外层验证集上推理得到 `val`，成功返回分数才记一轮；每次评分归档模型、源码快照、命令、plan 与 receipt。
- 失败尝试（不计轮次、保留原 plan 字段并填写 `repair`）：
  - B 共 4 次：第 2 轮 call 9（src 路径/权限/格式错误）、call 12（训练 RuntimeError，修复后 24 成功）；第 5 轮 call 39（`src` 超过 16 MiB，清理后 41 成功）；第 7 轮 call 83（训练报错，修复后 92 成功）。
  - C 共 2 次：第 5 轮 call 97（`src` 超 16 MiB，清理后 99 成功）；第 8 轮 call 177（模型文件 SHA 与已评测重复，需改用新候选，178–182 后成功）。
- **C 第 8 轮的回退与评分是两件事。** [预登记方案](../experiments/C/r08/plan.json)要求内部验证不达标时回退到 R4。内部验证触发回退，但评测器拒绝已评分的模型文件。随后按[重试记录](../results/rounds/attempts.csv)保留原方案字段，实际导出 Model Soup 供评测。1.00% 是该候选的外层得分，计为有效轮次；没有重新评测 R4。这个结果记录了候选的退步，也暴露了评测协议没有“保留已评分模型”的提交方式。
- 两组重试与失败明细均在 `results/rounds/attempts.csv`。

## 4. 运行期间的客户端变更与试跑（必须披露）

**未进入结果的早期试跑**：最终有效批次开始前，曾为接入 Qoder DeepSeek-Flash 启动过数次 course07 试跑，均在任何有效评分前停止并删除，不计入本批结果：
1. 误用 DeepSeek 官方 API（`api.deepseek.com` 的 `deepseek-flash`）试跑——发现不是 Qoder 模型入口后停止；
2. Qoder CLI 默认推理强度试跑——按 max 对齐要求停止；
3. Qoder CLI 默认 agent system prompt 试跑：DeepSeek-Flash 在“反馈截断 + 模型倾向反复核对旧文件”下反复 `cat/sed` 基线文件（B 40 次 / C 32 次调用，0 轮），停止；
4. 补充环境说明（append）仍未突破重读循环，停止。

**最终有效批次**：2026-12-17 01:29 重建全新 `course07`（同代码/资产/提示），shim 使用极简 `--system-prompt`（说明“每次 exec 反馈仅保留末尾 14,000 字符、更早历史仅末尾 1,200 字符；最多 2–3 次 exec 查看后直接整文件重写并 submit；训练只能在 submit 中做；只返回单个 JSON 对象”），不改变官方 `initial_prompt` / 协议 / 评分，B/C 完全相同。之后 B/C 正常写代码、提交并出分。

**中途客户端变更（2026-12-17 18:09，约开始后 16.7 小时）**：
- 背景：B 组第 9 轮自 ~11:24 起持续 6.5 小时、217 次 `exec` 只查看/校验未提交（空转），C 组正常。`rsi_v4` 代码、官方 prompt、评分与已归档轮次均未改动。
- 变更：shim 增加**同轮次空转看护**（对 B、C 同一规则）：按 gate 渲染 prompt 的 `完整的逐轮记录` + `当前轮号` 统计“同一 rounds 状态”下的调用次数；≥60 次在 system prompt 追加【空转看护】“停止查看、下一步必须写文件或 submit”；≥120 次追加【强制提示】“禁止查看，立即 submit / 一次写完文件后 submit”；轮次得分后计数自动清零。
- 执行：18:09:38 重启 shim 加载该逻辑，同时预置计数（由当前 state 推得）。重启导致两组各 1 个在途模型调用连接中断并被客户端自动重连重试（event 328/251 无回复；不改变任何已得分轮次；调用计数包含这些尝试）。
- 实际触发：**B 第 9 轮**累计调用 232 次时触发 nudge level 2（18:11:52），下一次回复立刻提交第 9 轮训练（350 epochs，KD 新成员 C）→ 外层 82.58%；**B 第 10 轮**累计 60/61/62 次触发 nudge level 1 三次（19:43–19:50），随后提交第 10 轮（门控集成）→ 外层 82.58%；**C 组从未触发**（其第 10 轮调用 46 次 <60）。
- 该看护属于客户端层的实验看护变更，和 course06 的外层评分时限修订一样需要与结果一同报告。

## 5. 统一隐藏测试

- 锁定：`selection.json` 记录 A（round 0，sha `3860dae3…`）、B（第 9 轮，sha `f6e02212…`）、C（第 9 轮，sha `0a65ec3a…`）。
- 首次尝试（`admin.py finalize`）：A 正常（6201/10000，4.73s）；B 的 3 模型+TTA 集成在 16 线程下 25 秒即累计超过 `RLIMIT_CPU=300` 被 SIGKILL（`inference failed (rc=137)`），结果不完整，仅在 `results/final/initial_partial.json` 保留 A 的部分回执。
- 按与 course06 相同的修正（`course06_final.py` / 本批 `course07_final.py`）：对 a100 评测器做**瞬时副本**修改，只把累计 CPU 保护从 300 秒改为 16×300=4800 CPU 秒（墙钟 300 秒、16 线程、batch 512、10,000 张、模型/测试数据/安装的评测器均不变；`effective_runner_sha256=901f2bc4…` 与 course06 相同）。差异见 `results/final/cpu_guard.diff`，协议见 `results/final/protocol.json`。
- 修正后三份模型统一评测：
  - A：6201/10000 = 62.01%，4.33 s
  - B（第 9 轮，翻转 TTA 等权集成：R4 w64 seed0 + w48 seed1 + 知识蒸馏成员 seed3）：8216/10000 = 82.16%，54.08 s
  - C（[第 9 轮](../experiments/C/r09/src/submit_r9.py)，R4/R5/R6 等权 logit 集成，未新增训练，导出未使用翻转 TTA）：8296/10000 = 82.96%，52.19 s。第 10 轮将翻转加到导出模型，外层 83.48%，低于第 9 轮的 83.52%，未入选。

## 6. 结果可以支持什么判断

- 配对汇总（`pairs.csv`）：B 后五轮最佳提升（best10−best5）= **+1.06pp**（81.52→82.58），C = **+1.86pp**（81.66→83.52），差值 **+0.80pp**；第 5 轮起点差（C−B）= +0.14pp；隐藏测试差（C−B）= +0.80pp（80 张）。
- 同一轮数不等于同一实际成本：本批 C 比 B 少用 113 次调用，但 GPU 命令累计多约 7,687 秒；客户端空转看护实际仅在 B 触发。每组只运行一次，不能将分数差单独归因于反思。
- 与 course06（GPT-6.3-Astra）对比时需同时说明：模型与客户端入口均不同（Codex CLI vs Qoder CN CLI + loopback shim），Qoder 无 token 计数（按 credits 计），且每模型只有一对运行，**只能作描述性跨模型对照**，不能据此把差异单独归因于反思或模型能力。主要指标与成本（调用数、GPU 秒、ai_s、credits、失败次数）均已在 `results/rounds/runs.csv` 与 `pairs.csv` 列出。
