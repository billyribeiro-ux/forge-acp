#!/usr/bin/env python3
"""Headless Forge ACP end-to-end diagnostic harness.

Spawns the real `forge-acp` stdio binary against live `omlx-server` in an
isolated temporary workspace and automatically detects:
  1. Stale `forge-acp` processes still running in VS Code / editors vs binary mtime
  2. `propose_plan` firing in `code` mode
  3. Premature-stop / zero-work hallucinations (model claims done with 0 real files)
  4. Bogus `mkdir node_modules/.pnpm-store` style fake scaffolding
  5. Tool-call / pipe-FD hangs (stall timeout)
  6. Ground-truth disk verification mismatch (files missing or check command fails)
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


DEFAULT_BINARY = str(Path.home() / ".cargo" / "bin" / "forge-acp")
DEFAULT_OMLX_URL = "http://127.0.0.1:8000/v1"

DEFAULT_SMOKE_PROMPT = """Build a minimal, clean Node ESM + HTML diagnostic app from scratch in this empty workspace:
1. Create `package.json` with `"type": "module"` and a `"check"` script (`node verify.mjs`).
2. Create `index.html` and `app.js` implementing a minimal "Helios Telemetry Check" page with a dark obsidian background (`#0b0d12`), a status badge showing `OPTICAL FABRIC ONLINE`, and a button `#ping-btn` that increments a counter in `#ping-count`.
3. Create `verify.mjs` that reads `index.html` and `app.js`, asserts `#ping-btn`, `#ping-count`, and `OPTICAL FABRIC ONLINE` exist, and exits 0 on success (printing `VERIFY_OK`).
4. Run `node verify.mjs` via `run_command` to prove it passes before finishing.
Do NOT ask for a plan; implement directly."""


def check_stale_processes(binary_path: str) -> list[dict[str, Any]]:
    """Compare running `forge-acp` PIDs against the binary's mtime on disk."""
    bin_file = Path(binary_path)
    if not bin_file.exists():
        return [{"error": f"binary not found: {binary_path}"}]
    bin_mtime = bin_file.stat().st_mtime
    stale: list[dict[str, Any]] = []
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pid,lstart,command"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return stale

    for line in out.splitlines()[1:]:
        if "forge-acp" not in line or "acp_diag.py" in line or "grep" in line:
            continue
        # Example: "  7335 Sun Dec  6 22:22:26 2026 /Users/.../forge-acp --omlx-url ..."
        m = re.match(
            r"^\s*(\d+)\s+([A-Z][a-z]{2}\s+[A-Z][a-z]{2}\s+\d+\s+\d{2}:\d{2}:\d{2}\s+\d{4})\s+(.*)$",
            line,
        )
        if not m:
            continue
        pid = int(m.group(1))
        lstart_str = " ".join(m.group(2).split())
        cmd = m.group(3).strip()
        try:
            proc_dt = datetime.datetime.strptime(lstart_str, "%a %b %d %H:%M:%S %Y")
            proc_ts = proc_dt.timestamp()
        except ValueError:
            continue
        if proc_ts < bin_mtime - 1.0:
            stale.append(
                {
                    "pid": pid,
                    "started": lstart_str,
                    "binary_mtime": datetime.datetime.fromtimestamp(bin_mtime).strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    "command": cmd,
                }
            )
    return stale


def list_omlx_models(omlx_url: str) -> list[str]:
    url = omlx_url.rstrip("/") + "/models"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [m["id"] for m in data.get("data", []) if isinstance(m, dict) and "id" in m]


class AcpRpcClient:
    def __init__(self, binary: str, omlx_url: str, cwd: str) -> None:
        self.proc = subprocess.Popen(
            [binary, "--omlx-url", omlx_url],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
            text=True,
            bufsize=1,
        )
        self._seq = 0
        self._stdout_q: queue.Queue[str | None] = queue.Queue()
        self._stderr_lines: list[str] = []
        self._reader_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self._reader_thread.start()
        self._stderr_thread.start()

    def _read_stdout(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self._stdout_q.put(line)
        self._stdout_q.put(None)

    def _read_stderr(self) -> None:
        assert self.proc.stderr is not None
        for line in self.proc.stderr:
            self._stderr_lines.append(line.rstrip("\n"))

    def send(self, payload: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()

    def request(
        self,
        method: str,
        params: dict[str, Any],
        timeout: float = 30.0,
        on_message: Any = None,
        stall_timeout: float | None = None,
    ) -> dict[str, Any]:
        self._seq += 1
        req_id = self._seq
        self.send({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})

        start = time.monotonic()
        last_activity = start

        while True:
            now = time.monotonic()
            remaining_total = timeout - (now - start)
            if remaining_total <= 0:
                raise TimeoutError(f"RPC `{method}` exceeded total timeout ({timeout:.0f}s)")
            wait = min(1.0, remaining_total)
            if stall_timeout is not None:
                remaining_stall = stall_timeout - (now - last_activity)
                if remaining_stall <= 0:
                    raise TimeoutError(
                        f"RPC `{method}` stalled with no updates for {stall_timeout:.0f}s"
                    )
                wait = min(wait, remaining_stall)

            try:
                raw = self._stdout_q.get(timeout=max(0.05, wait))
            except queue.Empty:
                if self.proc.poll() is not None:
                    raise RuntimeError(
                        f"forge-acp exited early (code={self.proc.returncode}); stderr={self._stderr_lines[-5:]}"
                    )
                continue

            if raw is None:
                raise RuntimeError(
                    f"forge-acp closed stdout unexpectedly; stderr={self._stderr_lines[-5:]}"
                )

            raw = raw.strip()
            if not raw:
                continue
            last_activity = time.monotonic()

            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue

            # Response to our request
            if msg.get("id") == req_id and ("result" in msg or "error" in msg):
                if "error" in msg:
                    raise RuntimeError(f"RPC `{method}` error: {msg['error']}")
                return msg["result"]

            # Server-initiated request or notification
            if on_message is not None:
                on_message(msg)

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.terminate()
            self.proc.wait(timeout=3)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


def run_diagnostic_for_model(
    *,
    binary: str,
    omlx_url: str,
    model: str,
    mode: str,
    thinking: str,
    prompt: str,
    timeout: float,
    stall_timeout: float,
    keep_workspace: bool,
    keep_session: bool,
    verify_cmd: str | None,
) -> dict[str, Any]:
    tmpdir = tempfile.mkdtemp(prefix="forge-acp-diag-")
    t0 = time.monotonic()
    failures: list[str] = []
    warnings: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    permission_requests: list[dict[str, Any]] = []
    assistant_chunks: list[str] = []
    session_id: str | None = None
    client: AcpRpcClient | None = None

    def handle_server_msg(msg: dict[str, Any]) -> None:
        method = msg.get("method")
        params = msg.get("params") or {}

        # Auto-approve permission requests so headless test never blocks
        if method == "session/request_permission" and "id" in msg:
            req_id = msg["id"]
            options = params.get("options") or []
            chosen_id = None
            for pref in ("allow_always", "allow_once", "allow", "implement_plan"):
                for opt in options:
                    if opt.get("optionId") == pref or opt.get("kind") == pref:
                        chosen_id = opt.get("optionId")
                        break
                if chosen_id:
                    break
            if not chosen_id and options:
                chosen_id = options[0].get("optionId")

            tool_call = params.get("toolCall") or {}
            permission_requests.append(
                {
                    "title": tool_call.get("title"),
                    "kind": tool_call.get("kind"),
                    "chosen": chosen_id,
                }
            )
            if tool_call.get("title") == "propose_plan" or "plan" in str(
                tool_call.get("title", "")
            ).lower():
                if mode == "code":
                    failures.append("PROPOSE_PLAN_IN_CODE_MODE (permission requested)")

            assert client is not None
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "outcome": {
                            "outcome": "selected",
                            "optionId": chosen_id or "allow_once",
                        }
                    },
                }
            )
            return

        if method == "session/update":
            upd = params.get("update") or {}
            utype = upd.get("sessionUpdate")
            if utype == "agent_message_chunk":
                content = upd.get("content") or {}
                text = content.get("text")
                if isinstance(text, str):
                    assistant_chunks.append(text)
            elif utype == "tool_call":
                tc = {
                    "id": upd.get("toolCallId"),
                    "title": upd.get("title"),
                    "kind": upd.get("kind"),
                    "status": upd.get("status"),
                    "rawInput": upd.get("rawInput"),
                }
                tool_calls.append(tc)
                title = str(tc.get("title") or "")
                if "propose_plan" in title and mode == "code":
                    failures.append("PROPOSE_PLAN_IN_CODE_MODE")
                raw_in = json.dumps(tc.get("rawInput") or {})
                if "node_modules/.pnpm-store" in raw_in or "node_modules/.bin" in raw_in:
                    if "mkdir" in raw_in:
                        failures.append("BOGUS_NODE_MODULES_SCAFFOLD")
            elif utype == "tool_call_update":
                tc_id = upd.get("toolCallId")
                for tc in reversed(tool_calls):
                    if tc.get("id") == tc_id:
                        if upd.get("status"):
                            tc["status"] = upd.get("status")
                        if upd.get("rawOutput") is not None:
                            tc["rawOutput"] = upd.get("rawOutput")
                        break

    try:
        client = AcpRpcClient(binary, omlx_url, tmpdir)
        client.request("initialize", {"protocolVersion": 1}, timeout=15.0)

        new_res = client.request("session/new", {"cwd": tmpdir}, timeout=15.0)
        session_id = new_res["sessionId"]

        client.request(
            "session/set_config_option",
            {"sessionId": session_id, "configId": "model", "value": model},
            timeout=15.0,
        )
        client.request(
            "session/set_mode",
            {"sessionId": session_id, "modeId": mode},
            timeout=15.0,
        )
        client.request(
            "session/set_config_option",
            {"sessionId": session_id, "configId": "thinking", "value": thinking},
            timeout=15.0,
        )

        client.request(
            "session/prompt",
            {
                "sessionId": session_id,
                "prompt": [{"type": "text", "text": prompt}],
            },
            timeout=timeout,
            stall_timeout=stall_timeout,
            on_message=handle_server_msg,
        )
    except TimeoutError as exc:
        failures.append(f"TOOL_HANG_TIMEOUT: {exc}")
    except Exception as exc:
        failures.append(f"RPC_ERROR: {exc}")
    finally:
        if client is not None:
            client.close()

    elapsed = round(time.monotonic() - t0, 2)
    assistant_text = "".join(assistant_chunks).strip()

    # Inspect persisted session JSON for exact tool names (more reliable than display titles)
    session_file = Path.home() / ".forge-acp" / "sessions" / f"{session_id}.json" if session_id else None
    exact_tool_names: list[str] = []
    if session_file and session_file.exists():
        try:
            sdata = json.loads(session_file.read_text(encoding="utf-8"))
            for msg in sdata.get("messages", []):
                for tc in msg.get("tool_calls") or []:
                    fn = (tc.get("function") or {}).get("name")
                    args = (tc.get("function") or {}).get("arguments") or ""
                    if fn:
                        exact_tool_names.append(fn)
                        if fn == "propose_plan" and mode == "code":
                            if "PROPOSE_PLAN_IN_CODE_MODE" not in failures:
                                failures.append("PROPOSE_PLAN_IN_CODE_MODE")
                        if fn == "run_command" and "mkdir" in args and "node_modules/.pnpm-store" in args:
                            if "BOGUS_NODE_MODULES_SCAFFOLD" not in failures:
                                failures.append("BOGUS_NODE_MODULES_SCAFFOLD")
        except Exception:
            pass
        if not keep_session:
            try:
                session_file.unlink()
            except Exception:
                pass

    # Inspect workspace files created on disk
    created_files = sorted(
        str(p.relative_to(tmpdir))
        for p in Path(tmpdir).rglob("*")
        if p.is_file() and "node_modules" not in p.parts and ".git" not in p.parts
    )

    write_count = sum(1 for n in exact_tool_names if n in ("write_file", "edit_file"))
    if write_count == 0 and len(created_files) == 0:
        failures.append("ZERO_FILES_WRITTEN")

    # Detect canned hallucinated completion when workspace has no real code
    hallucination_markers = (
        "Executed blind prompt step-by-step",
        "Forge ACP Visual & Motion Architecture Audit",
        "All 4 approved plan steps are completed",
    )
    if any(m in assistant_text for m in hallucination_markers) and len(created_files) < 2:
        failures.append("PREMATURE_STOP_HALLUCINATION")

    # Ground-truth verification command on disk
    verify_rc: int | None = None
    verify_out = ""
    if verify_cmd:
        try:
            proc = subprocess.run(
                verify_cmd,
                shell=True,
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=30,
            )
            verify_rc = proc.returncode
            verify_out = (proc.stdout + proc.stderr).strip()[:300]
            if verify_rc != 0:
                failures.append(f"GROUND_TRUTH_CHECK_FAILED (rc={verify_rc})")
        except Exception as exc:
            failures.append(f"GROUND_TRUTH_CHECK_ERROR ({exc})")

    if not keep_workspace:
        shutil.rmtree(tmpdir, ignore_errors=True)

    # Deduplicate failures preserving order
    dedup_failures = list(dict.fromkeys(failures))

    return {
        "model": model,
        "mode": mode,
        "thinking": thinking,
        "verdict": "PASS" if not dedup_failures else "FAIL",
        "elapsed_s": elapsed,
        "tool_calls_total": len(exact_tool_names),
        "tool_counts": {
            name: exact_tool_names.count(name) for name in sorted(set(exact_tool_names))
        },
        "files_created": created_files,
        "verify_rc": verify_rc,
        "verify_out": verify_out,
        "failures": dedup_failures,
        "warnings": warnings,
        "assistant_tail": assistant_text[-240:].replace("\n", " "),
        "workspace": tmpdir if keep_workspace else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Headless Forge ACP E2E diagnostic gate")
    ap.add_argument("--binary", default=DEFAULT_BINARY, help="Path to forge-acp binary")
    ap.add_argument("--omlx-url", default=DEFAULT_OMLX_URL, help="Live oMLX base URL")
    ap.add_argument(
        "--models",
        default="",
        help="Comma-separated model IDs to test (default: all live LLM models or first)",
    )
    ap.add_argument("--mode", default="code", choices=["code", "plan"])
    ap.add_argument("--thinking", default="medium", choices=["off", "low", "medium", "high"])
    ap.add_argument("--prompt-file", default="", help="Optional custom prompt file")
    ap.add_argument(
        "--verify-cmd",
        default="node verify.mjs",
        help="Ground-truth shell command run in temp workspace after agent finishes (empty to skip)",
    )
    ap.add_argument("--timeout", type=float, default=180.0, help="Total turn timeout (s)")
    ap.add_argument("--stall-timeout", type=float, default=60.0, help="No-update stall timeout (s)")
    ap.add_argument("--keep-workspace", action="store_true")
    ap.add_argument("--keep-session", action="store_true")
    ap.add_argument(
        "--strict-stale",
        action="store_true",
        help="Exit non-zero if VS Code / editor is running a stale forge-acp PID",
    )
    ap.add_argument("--json-out", default="", help="Optional path to write full JSON receipt")
    args = ap.parse_args()

    stale = check_stale_processes(args.binary)
    if stale:
        print("STALE FORGE-ACP PROCESSES DETECTED (reload VS Code / editor):")
        for s in stale:
            print(f"  PID {s.get('pid')} started {s.get('started')} < binary {s.get('binary_mtime')}")
        print()

    try:
        live_models = list_omlx_models(args.omlx_url)
    except Exception as exc:
        print(f"FATAL: cannot reach oMLX at {args.omlx_url}: {exc}", file=sys.stderr)
        return 2

    if args.models:
        target_models = [m.strip() for m in args.models.split(",") if m.strip()]
    else:
        target_models = live_models

    prompt = (
        Path(args.prompt_file).read_text(encoding="utf-8")
        if args.prompt_file
        else DEFAULT_SMOKE_PROMPT
    )
    verify_cmd = args.verify_cmd.strip() or None

    results: list[dict[str, Any]] = []
    for model in target_models:
        if model not in live_models:
            results.append(
                {
                    "model": model,
                    "verdict": "FAIL",
                    "failures": [f"MODEL_NOT_LIVE (available={live_models})"],
                }
            )
            continue
        print(f"[acp_diag] testing model={model} mode={args.mode} thinking={args.thinking} ...", flush=True)
        res = run_diagnostic_for_model(
            binary=args.binary,
            omlx_url=args.omlx_url,
            model=model,
            mode=args.mode,
            thinking=args.thinking,
            prompt=prompt,
            timeout=args.timeout,
            stall_timeout=args.stall_timeout,
            keep_workspace=args.keep_workspace,
            keep_session=args.keep_session,
            verify_cmd=verify_cmd,
        )
        results.append(res)
        print(
            f"  -> {res['verdict']} ({res['elapsed_s']}s) | tools={res['tool_counts']} "
            f"| files={res['files_created']} | failures={res['failures']}",
            flush=True,
        )

    receipt = {
        "binary": args.binary,
        "omlx_url": args.omlx_url,
        "stale_processes": stale,
        "results": results,
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    print("\n=== SUMMARY ===")
    for r in results:
        print(
            f"  {r['verdict']:4s} | {r['model']:34s} | {r.get('elapsed_s', 0):5.1f}s "
            f"| files={len(r.get('files_created', []))} | failures={r.get('failures', [])}"
        )

    any_fail = any(r["verdict"] != "PASS" for r in results)
    if args.strict_stale and stale:
        any_fail = True
    return 1 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main())
