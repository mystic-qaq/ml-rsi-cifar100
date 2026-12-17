#!/usr/bin/env python3
"""Keep one course07 participant client (unmodified local_agent.py, chat adapter) running.

Restarts the client on transient failures with exponential backoff; state lives
on the server (arena_v4/runs/<rid>/state.json), so restarts resume cleanly.
"""
import os
import re
import subprocess
import sys
import time
from pathlib import Path

RUNNER = Path(__file__).resolve().parent
LOGS = RUNNER / "logs"
BATCH = "course07"
URL = "http://127.0.0.1:18766/chat/completions"


def stamp():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def main():
    if len(sys.argv) < 2 or not re.fullmatch(r"[0-9a-f]{16}", sys.argv[1]):
        raise SystemExit("usage: supervise_run.py <run_id>")
    rid = sys.argv[1]
    LOGS.mkdir(exist_ok=True)
    os.chmod(LOGS, 0o700)
    log_path = LOGS / f"{rid}.log"
    pid_path = LOGS / f"{rid}.pid"
    if pid_path.exists():
        try:
            old = int(pid_path.read_text().strip())
            os.kill(old, 0)
            raise SystemExit(f"supervisor for {rid} already running (pid {old})")
        except (ProcessLookupError, ValueError):
            pass
    fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    log = os.fdopen(fd, "ab", buffering=0)
    pid_path.write_text(str(os.getpid()) + "\n")
    os.chmod(pid_path, 0o600)

    env = dict(os.environ)
    env["RSI_SERVER_ROOT"] = str(RUNNER.parent)
    cmd = [
        "/usr/bin/python3", "-B", "-I", "-u", str(RUNNER / "local_agent.py"),
        "run", "--batch", BATCH, "--run", rid, "--adapter", "chat", "--url", URL,
    ]
    delay = 5
    attempt = 0
    while True:
        attempt += 1
        log.write(f"\n[{stamp()}] supervisor: starting local_agent (attempt {attempt})\n".encode())
        rc = subprocess.call(cmd, cwd=str(RUNNER), env=env, stdin=subprocess.DEVNULL,
                             stdout=log, stderr=subprocess.STDOUT)
        log.write(f"[{stamp()}] supervisor: local_agent exited rc={rc}\n".encode())
        if rc == 0:
            break
        if attempt >= 100:
            log.write(b"supervisor: too many restarts, stop\n")
            break
        time.sleep(delay)
        delay = min(60, delay * 2)


if __name__ == "__main__":
    main()
