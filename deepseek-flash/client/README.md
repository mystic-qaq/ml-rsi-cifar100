# DeepSeek-Flash 客户端（course07）

本目录只包含让 **Qoder CN 的 `DeepSeek-Flash`** 接入 `rsi_v4` 协议所需的本地客户端组件（不含任何凭据）：

| 文件 | 说明 |
|---|---|
| `qoder_chat_server.py` | server3090 宿主侧 loopback（127.0.0.1:18766）OpenAI 兼容 shim。每次 `/chat/completions` 启动一次 `qoderclicn -p --model DeepSeek-Flash --reasoning-effort max --system-prompt <环境说明> --tools "" --no-session-persistence --output-format json`（prompt 走 stdin），只提取首个含 `"action"` 的合法 JSON 对象后返回；逐次把耗时/`total_credits`/nudge 状态追加到 `calls.jsonl`。含同轮次空转看护（见下）。 |
| `supervise_run.py` | 每组 run 的守护进程：循环拉起 `<batch> run --adapter chat --url http://127.0.0.1:18766/chat/completions`；异常退出按 5→60 秒退避重启（状态在服务端 `state.json`，可续跑）。 |
| `local_agent.py` | **未修改**的仓库 `../client/local_agent.py`（SHA-256 `8e622b361f161cd598362cf24817048959952856c02055bb00bafe4791b74080`），运行时放在 `qoder_chat_server.py` 同目录即可；本目录不重复存放。 |

## 调用链

```
gate.py（server3090，SSH 隔离通道） --offer(prompt)--> local_agent.py（--adapter chat）
      --> qoder_chat_server.py（127.0.0.1:18766）
            --> qoderclicn -p --model DeepSeek-Flash --reasoning-effort max --system-prompt <ENV_HINT> --tools "" --no-session-persistence --output-format json
      <-- choices[0].message.content（单个 JSON 动作）
```

- 模型：Qoder CN 模型列表显示名 `DeepSeek-Flash`（`--model DeepSeek-Flash`），推理强度与 GPT 批次对齐为 `max`。
- `--system-prompt` 整体替换 Qoder CLI 默认的 agent system prompt（默认提示 + 内部 MCP 工具脚手架会把 DeepSeek-Flash 带向反复重读文件的循环），只保留与协议一致的环境/操作说明：反馈截断规则（每次 exec 输出仅保留末尾 14,000 字符、更早历史仅末尾 1,200 字符）、最多 2–3 次 exec 查看后直接整文件重写并 `submit`、训练只能在 `submit` 中做、只返回单个 JSON 对象。官方 `initial_prompt`、`rsi_v4` 代码与评分均未修改，B/C 使用同一份 shim。
- Qoder CLI 仍会暴露其内部 MCP 桥接工具 schema（`mcp_list` / `mcp_call` 等）；在实验中 `mcp_list` 返回空、`mcp_call` 被 CLI 拒绝（deny），不执行任何宿主机/沙盒命令。

## 同轮次空转看护（B/C 同一规则）

shim 从 gate 渲染的 prompt 解析 `完整的逐轮记录\n<rounds JSON>` 与 `当前轮号 N`，以 rounds JSON 的 SHA-1 作为“本轮状态”key，在 `stuck_state.json` 累计该状态下的调用次数（新轮次得分后 key 变化自动清零）：

- 同一轮状态累计调用 **≥ 60**：在 system prompt 追加【空转看护】“停止任何查看/检查类命令，下一次回复必须写文件或 submit”；
- **≥ 120**：追加【强制提示】“禁止任何查看，若代码已写好立即 submit，否则一次写完整文件后 submit”。

实际触发：B 第 9 轮在 232 次调用时触发 level 2，下一次回复即提交第 9 轮 `submit`；B 第 10 轮在 60/61/62 次触发 level 1（随后提交）；C 组未触发。该机制在运行中途（2026-12-17 18:09）加入并重启 shim，详见 `../docs/method.md` §4。

## 复跑要点（需 Qoder CN 账号登录）

```bash
# 1) 安装 Qoder CN CLI（Node >= 20）
npm install @qodercn-ai/qoderclicn@1.1.114
node node_modules/@qodercn-ai/qoderclicn/bundle/qoderclicn.js login   # 设备码浏览器授权

# 2) 启动 shim（server3090 宿主侧，仅监听 127.0.0.1:18766）
python3 qoder_chat_server.py >> logs/shim.log 2>&1 &

# 3) 启动某组守护（与 ../local_agent.py 放同一目录）
RSI_SERVER_ROOT=<server_root> python3 supervise_run.py <run_id>
```

- Qoder 不返回 token 计数（其 usage 为 0），每次调用返回 `total_credits` 并记入 `calls.jsonl`；本批有效运行共 667 次 shim 调用、3,129.48 credits。
- 运行期间未修改 `rsi_v4/`（code hash `47cc740c…`）；实验记录与所有偏离说明见 `../docs/method.md`。
