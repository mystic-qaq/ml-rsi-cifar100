#!/usr/bin/env python3
"""Loopback OpenAI-compatible shim backed by Qoder CN CLI (model: DeepSeek-Flash).

Only listens on 127.0.0.1:18766 on server3090 (host side, outside sandboxes).
Each POST /chat/completions runs one headless `qoderclicn -p --tools ""` call
with --no-session-persistence, --reasoning-effort max and a minimal system
prompt (environment mechanics only), and returns the assistant text as an
OpenAI chat-completion response. Per-call credit usage is appended to calls.jsonl.

Stuck guardrail (same rule for B and C): counts calls spent on the same rounds
state (keyed by the rendered prompt's rounds block + 当前轮号). At >= 60 calls
without a new scored round it appends a "stop inspecting, write/submit" nudge
to the system prompt; at >= 120 calls it appends a forceful "submit now" one.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

RUNNER = Path("/home/xy/ml_rsi/qoder_runner")
NODE = "/home/xy/.local/bin/node"
BUNDLE = "/home/xy/ml_rsi/qoder_cli/node_modules/@qodercn-ai/qoderclicn/bundle/qoderclicn.js"
CALLS_FILE = RUNNER / "calls.jsonl"
CALL_TMP = RUNNER / "call_tmp"
STUCK_FILE = RUNNER / "stuck_state.json"
HOST, PORT = "127.0.0.1", 18766
MAX_BODY = 4 * 1024 * 1024
SEM = threading.Semaphore(2)
CALLS_LOCK = threading.Lock()
STUCK_LOCK = threading.Lock()
NUDGE1_CALLS = 60
NUDGE2_CALLS = 120

ENV_HINT = (
    "你是协议执行器，只通过单次 JSON 回复与远端沙盒交互：每个回复必须是单个 JSON 对象，不要输出解释。"
    "环境事实：每次 exec 的反馈只保留输出末尾 14000 字符；更早的历史反馈只保留末尾 1200 字符，"
    "所以你无法在上下文里长期保留旧文件全文。工作方式："
    "1) 最多用 2-3 次 exec 快速查看必要文件；一旦看到过某文件内容，禁止再次读取同一文件；"
    "2) 随后直接一次性写入完整的新文件（如 cat > src/model.py <<'PY' ... PY；无需保留旧文件全文，可直接写新实现或新训练脚本）；"
    "3) 写完必要文件后立即用 submit 动作提交训练；训练和性能基准只能在 submit 中执行，不要在 exec 里做；"
    "4) 每次回复前检查：若上一次 exec 输出已足够写代码，本轮必须输出写文件或 submit 动作。"
)


def log(msg):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def record(rec):
    with CALLS_LOCK:
        with open(CALLS_FILE, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()


def extract_action(raw):
    """Return (json_text, parsed_bool): first balanced JSON object containing "action"."""
    dec = json.JSONDecoder()
    for i, ch in enumerate(raw):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(raw, i)
        except Exception:
            continue
        if isinstance(obj, dict) and "action" in obj:
            return json.dumps(obj, ensure_ascii=False, separators=(",", ":")), True
    return raw.strip(), False


def stuck_key(prompt):
    """Identify current rounds state and round number from gate's rendered prompt."""
    marker = "完整的逐轮记录" + chr(10)
    i = prompt.find(marker)
    if i < 0:
        return None, None
    start = i + len(marker)
    end = prompt.find(chr(10), start)
    rounds_json = prompt[start:end] if end != -1 else prompt[start:]
    key = hashlib.sha1(rounds_json.encode("utf-8")).hexdigest()[:16]
    m = re.search(r"当前轮号 (\d+)", prompt)
    rnd = int(m.group(1)) if m else None
    return key, rnd


def stuck_update(prompt):
    """Count calls spent on the same rounds state; return (nudge_level, count, round)."""
    key, rnd = stuck_key(prompt)
    if key is None:
        return 0, 0, None
    with STUCK_LOCK:
        try:
            state = json.loads(STUCK_FILE.read_text())
        except Exception:
            state = {}
        ent = state.get(key) or {"count": 0, "round": rnd}
        ent["count"] = int(ent.get("count", 0)) + 1
        ent["round"] = rnd
        ent["last_ts"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        state[key] = ent
        if len(state) > 60:
            for k in sorted(state, key=lambda k: state[k].get("last_ts", ""))[:-40]:
                state.pop(k, None)
        tmp = str(STUCK_FILE) + ".tmp"
        Path(tmp).write_text(json.dumps(state, ensure_ascii=False))
        os.replace(tmp, STUCK_FILE)
    c = ent["count"]
    level = 2 if c >= NUDGE2_CALLS else (1 if c >= NUDGE1_CALLS else 0)
    return level, c, rnd


def nudge_text(level, count, rnd):
    if level <= 0:
        return ""
    r = f"第{rnd}轮" if rnd else "当前轮"
    if level == 1:
        return (
            "\n\n【空转看护】你已在" + r + f"同一状态连续调用 {count} 次仍未提交。"
            "请立即停止任何查看/检查类命令（cat/ls/sed/grep/find/python 检查等）；"
            "下一次回复必须直接输出写入文件或 submit 的 JSON 动作；若代码已写好，立即 submit。"
        )
    return (
        "\n\n【强制提示】你已在" + r + f"同一状态连续调用 {count} 次仍未提交，严重超时。"
        "本轮禁止任何查看/检查操作；若代码已写好，现在只输出 submit 动作；"
        "若还差文件，则用一次 exec 写完整文件，再下一次 submit。"
    )


def run_qoder_cli(prompt, model, system_prompt):
    CALL_TMP.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="qcall_", dir=str(CALL_TMP))
    try:
        cmd = [
            NODE, BUNDLE, "-p",
            "--model", model,
            "--reasoning-effort", "max",
            "--system-prompt", system_prompt,
            "--tools", "",
            "--no-session-persistence",
            "--output-format", "json",
        ]
        env = dict(os.environ)
        env["HOME"] = "/home/xy"
        p = subprocess.run(cmd, input=prompt.encode("utf-8"), stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, cwd=tmp, env=env, timeout=900)
        out = p.stdout.decode("utf-8", "replace")
        err = p.stderr.decode("utf-8", "replace")
        data = None
        for line in out.splitlines():
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if obj.get("type") == "result":
                    data = obj
        if (p.returncode != 0 or not data or data.get("is_error")
                or not isinstance(data.get("result"), str) or not data["result"].strip()):
            raise RuntimeError(
                f"qoder cli failure rc={p.returncode} stderr={err[-500:]!r} stdout={out[-500:]!r}")
        return data
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class Handler(BaseHTTPRequestHandler):
    server_version = "qoder-chat-shim/1.1"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # noqa: A003
        pass

    def _send_json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            self.wfile.write(body)
        except OSError:
            pass

    def do_GET(self):  # noqa: N802
        if self.path == "/health":
            self._send_json(200, {"ok": True, "service": "qoder-chat-shim", "time": time.time()})
            return
        self._send_json(404, {"error": "not_found"})

    def do_POST(self):  # noqa: N802
        if self.path != "/chat/completions":
            self._send_json(404, {"error": "not_found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if length <= 0 or length > MAX_BODY:
            self._send_json(400, {"error": "bad content length"})
            return
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            self._send_json(400, {"error": f"bad json: {exc}"})
            return
        model = str(body.get("model") or "DeepSeek-Flash")
        messages = body.get("messages") or []
        prompt = ""
        if isinstance(messages, list) and messages:
            last = messages[-1]
            if isinstance(last, dict):
                prompt = last.get("content") or ""
        if not isinstance(prompt, str) or not prompt.strip():
            self._send_json(400, {"error": "empty prompt"})
            return
        t0 = time.time()
        level, stuck_count, stuck_round = stuck_update(prompt)
        system_prompt = ENV_HINT + nudge_text(level, stuck_count, stuck_round)
        try:
            with SEM:
                data = run_qoder_cli(prompt, model, system_prompt)
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"[:1200]
            rec = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "ok": False, "model": model,
                   "prompt_chars": len(prompt), "error": err, "wall_s": round(time.time() - t0, 2),
                   "stuck_count": stuck_count, "nudge_level": level, "stuck_round": stuck_round}
            record(rec)
            log(f"FAIL model={model} prompt={len(prompt)} stuck={stuck_count} nudge={level} {err[:300]}")
            self._send_json(502, {"error": err})
            return
        raw_result = data["result"]
        result, parsed = extract_action(raw_result)
        rec = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "ok": True, "model": model,
            "prompt_chars": len(prompt), "raw_chars": len(raw_result), "result_chars": len(result),
            "parsed_action": parsed,
            "duration_ms": data.get("duration_ms"), "duration_api_ms": data.get("duration_api_ms"),
            "total_credits": data.get("total_credits"), "wall_s": round(time.time() - t0, 2),
            "session_id": data.get("session_id"),
            "stuck_count": stuck_count, "nudge_level": level, "stuck_round": stuck_round,
        }
        record(rec)
        log(f"OK model={model} prompt={len(prompt)} raw={len(raw_result)} result={len(result)} parsed={parsed} "
            f"api_ms={rec['duration_api_ms']} credits={rec['total_credits']} wall={rec['wall_s']}s "
            f"stuck={stuck_count} nudge={level}")
        self._send_json(200, {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": result},
                         "finish_reason": "stop"}],
        })


def main():
    CALL_TMP.mkdir(parents=True, exist_ok=True)
    os.chmod(CALL_TMP, 0o700)
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    server.daemon_threads = True
    log(f"qoder chat shim listening on {HOST}:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()
