# 离线复核与重跑条件（course07 · DeepSeek-Flash）

[批次首页](../README.md) · [实验设计](method.md) · [逐轮目录](../experiments/README.md)

## 在普通电脑上核对记录

使用 Python 3.10 或更新版本，在仓库根目录执行（只用标准库，无需网络、GPU、模型账号、权重或测试图片）：

```sh
python -I -B -X utf8 tools/verify_deepseek.py
```

脚本会逐项比对：初始提示哈希、数据清单、A 基线、20 轮 plan/receipt/sources/源码快照 SHA-256、C 的反思时点与内容、Skill 复用、模型锁定、最终回执、CSV 表与权重 SHA256SUMS。正常输出：

```text
B  10 rounds  64 source files  selected R9
C  10 rounds  46 source files  selected R9
A  6201/10000  62.01%  4.33s
B  8216/10000  82.16%  54.08s
C  8296/10000  82.96%  52.19s
OK  Published DeepSeek-Flash records agree. Model binaries and hidden examples are not used.
```

原有的 course06（GPT-6.3-Astra）核对不受影响：

```sh
python -I -B -X utf8 tools/verify.py
python -I -B -X utf8 -m unittest discover -s client -p "test*.py" -v
```

请保留 `.gitattributes` 的字节保护规则（编辑器自动转换换行符会改变源码/计划的哈希）。

## 有权重时核对最终模型

三份入选模型留在实验服务器（不随仓库分发）：

| 方案 | 服务器路径（相对 `/home/xy/ml_rsi/`） | 大小 | SHA-256 |
|:---|:---|---:|:---|
| A | `arena_v4/assets/baseline/model.ts` | 4.9 MB | `3860dae360cdd31502c3992d687d4f79afc9650f8c7c93e32ac8e874921d9df2` |
| B（第 9 轮） | `arena_v4/runs/1aba8bc6b42b593a/archives/329/model.ts` | 85.8 MB | `f6e0221218dfbdad4e57c6bef51a06c4ae4fc4e25f838617072da1a2657dfeba` |
| C（第 9 轮） | `arena_v4/runs/58bc1e86424aab00/archives/232/model.ts` | 137.3 MB | `0a65ec3aeceacaf87fcd6fe1056c1362c4b5a5dd1dd1b5e3a0d13f1ab556358b` |

与 `results/final/SHA256SUMS` 对照即可。每轮的全部归档（含中间轮次模型、EMA、训练日志）保存在 `arena_v4/runs/<run_id>/archives/` 与 `work/runs/` 下；run 编号：B=`1aba8bc6b42b593a`，C=`58bc1e86424aab00`。

## 理解各轮产物与依赖

- `experiments/B/rNN/`、`experiments/C/rNN/`：两位轮次编号（`r01..r10`）；`plan.json`、`receipt.json`、`sources.json`、`command.sh`、`src/` 与 `metrics.json` / `train_log.csv`（若当轮训练脚本输出）均按提交时字节保留。
- 多轮候选会复用之前轮次保存在工作区 `runs/` 下的 `ema.pt` / `model.ts` / checkpoint（例如 B 第 9 轮的成员与 C 第 9 轮对 R4/R5/R6 权重的 logit 集成）。重建这些候选需要对应 run 的中间权重（留在服务器），并按其 `command.sh` 在隔离的 Linux 工作区 `/workspace` 运行。
- 最终隐藏测试协议见 `results/final/protocol.json` 与 `cpu_guard.diff`：a100 上的安装评测器未修改，仅在瞬时副本中把累计 CPU 保护从 300 秒改为 16×300=4800 CPU 秒，墙钟 300 秒、16 线程、batch 512、10,000 张不变；`initial_partial.json` 保留首次（CPU 保护 300）只完成 A 的部分回执。

## 用 Qoder CN CLI 复跑 DeepSeek 客户端需要什么

- **Qoder CN CLI（Linux/Node ≥20）**：`@qodercn-ai/qoderclicn`（本批 1.1.114），通过设备码登录 Qoder CN 账号（`qoderclicn login`）。凭据不在仓库/沙盒内。
- **本机 loopback shim**：`client/qoder_chat_server.py`（127.0.0.1:18766）。每次请求以 `qoderclicn -p --model DeepSeek-Flash --reasoning-effort max --system-prompt <环境说明> --tools "" --no-session-persistence --output-format json` 调用一次（stdin 传 prompt），提取首个含 `action` 的 JSON 后按 OpenAI chat-completion 格式返回；逐次记录 credits 与耗时；含同轮次空转看护（≥60/≥120 次同状态调用时在 system prompt 追加停止查看/立即 submit 提示）。
- **驱动与守护**：`client/local_agent.py` 与仓库 `client/local_agent.py` 相同（SHA-256 `8e622b361f161cd598362cf24817048959952856c02055bb00bafe4791b74080`），以 `--adapter chat` 指向 shim；`client/supervise_run.py` 负责断线/出错自动重启。
- **服务端**：与 course06 部署相同（`sandbox/rsi_v4/` + `envs/mlrsi-py312` + `template`），批次创建：`admin.py create course07 --mode course --models DeepSeek-Flash`。完整命令与文件见 `client/README.md`。
- 注意：Qoder CN CLI 的登录、额度（credits）与模型路由属于外部服务，不随仓库分发；离线核对只需 `tools/verify_deepseek.py`。
