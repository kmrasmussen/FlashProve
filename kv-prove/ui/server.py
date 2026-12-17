#!/usr/bin/env python3
"""
Lightweight local web server for the kv-prove Milestone 3.3 live Succinct/ZK dashboard.
Zero external dependencies (Python 3 stdlib only).

Usage:
    python3 ui/server.py --host 127.0.0.1 --port 8766
"""

import argparse
import json
import os
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

UI_DIR = Path(__file__).resolve().parent
PKG_DIR = UI_DIR.parent
CLI_BIN = PKG_DIR / ".lake" / "build" / "bin" / "kv-prove-cli"
INDEX_HTML = UI_DIR / "index.html"


def run_kv_prove_cli(payload_bytes: bytes) -> tuple[int, dict]:
    """Invoke the Lean `kv-prove-cli` binary with JSON on stdin."""
    t0 = time.perf_counter()
    if CLI_BIN.is_file() and os.access(CLI_BIN, os.X_OK):
        cmd = [str(CLI_BIN)]
    else:
        cmd = ["lake", "exe", "kv-prove-cli"]

    try:
        proc = subprocess.run(
            cmd,
            input=payload_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(PKG_DIR),
            timeout=60,
        )
    except FileNotFoundError as exc:
        return 500, {"error": f"Failed to execute kv-prove-cli: {exc}"}
    except subprocess.TimeoutExpired:
        return 504, {"error": "kv-prove-cli timed out after 60s"}

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if proc.returncode != 0:
        err_text = proc.stderr.decode("utf-8", errors="replace").strip()
        return 400, {
            "error": err_text or f"kv-prove-cli exited with code {proc.returncode}",
            "elapsedMs": elapsed_ms,
        }

    try:
        data = json.loads(proc.stdout.decode("utf-8"))
    except json.JSONDecodeError as exc:
        return 500, {
            "error": f"Invalid JSON from kv-prove-cli: {exc}",
            "raw": proc.stdout.decode("utf-8", errors="replace")[:500],
        }

    data["elapsedMs"] = elapsed_ms
    data["binary"] = str(CLI_BIN.name if CLI_BIN.is_file() else "lake exe kv-prove-cli")
    return 200, data


class KVProveHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write(f"[kv-prove-ui] {self.address_string()} - {fmt % args}\n")

    def _send_json(self, status: int, obj: dict) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            if not INDEX_HTML.is_file():
                self.send_error(404, "index.html not found")
                return
            body = INDEX_HTML.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/health":
            self._send_json(
                200,
                {
                    "ok": True,
                    "milestone": "3.3",
                    "protocol": "M3.2b-Full-3-Pillar-ZK",
                    "binaryExists": CLI_BIN.is_file(),
                    "binaryPath": str(CLI_BIN),
                },
            )
        else:
            self.send_error(404, "Not found")

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path != "/api/run":
            self.send_error(404, "Not found")
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length header"})
            return

        if content_length <= 0 or content_length > 2 * 1024 * 1024:
            self._send_json(400, {"error": "Request body empty or too large"})
            return

        raw_body = self.rfile.read(content_length)
        status, result = run_kv_prove_cli(raw_body)
        self._send_json(status, result)


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Local Web UI for kv-prove (Incremental Multi-Turn Verifiable LLM Inference)"
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    args = parser.parse_args()

    if not CLI_BIN.is_file():
        sys.stderr.write(
            f"[kv-prove-ui] Warning: {CLI_BIN} not found; will fall back to `lake exe kv-prove-cli`.\n"
            f"[kv-prove-ui] Run `lake build` in {PKG_DIR} for <50ms latency.\n"
        )

    server = ReusableThreadingHTTPServer((args.host, args.port), KVProveHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"kv-prove Web UI running at {url}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down kv-prove Web UI.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
