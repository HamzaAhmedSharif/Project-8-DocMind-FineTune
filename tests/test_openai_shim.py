"""Tests for the Ollama shim (scripts/openai_shim.py): param stripping + /health."""

from __future__ import annotations

import json
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from openai_shim import STRIP_PARAMS, ShimHandler  # noqa: E402


class _Echo(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        payload = json.dumps({"echo": json.loads(body)}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def _serve(handler) -> tuple[ThreadingHTTPServer, int]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]


def test_shim_strips_reasoning_params_and_health_ok():
    echo, echo_port = _serve(_Echo)
    ShimHandler.ollama_base = f"http://127.0.0.1:{echo_port}"
    shim, shim_port = _serve(ShimHandler)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{shim_port}/health") as r:
            assert json.loads(r.read()) == {"status": "ok"}
        req = urllib.request.Request(
            f"http://127.0.0.1:{shim_port}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "docmind-ft",
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning_effort": "high",
                    "temperature": 0,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as r:
            echoed = json.loads(r.read())["echo"]
        assert "reasoning_effort" not in echoed
        assert echoed["temperature"] == 0
        assert echoed["model"] == "docmind-ft"
    finally:
        shim.shutdown()
        echo.shutdown()


def test_strip_params_cover_ollama_rejections():
    assert {"reasoning_effort", "reasoning", "thinking", "effort"} <= STRIP_PARAMS
