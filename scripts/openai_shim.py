"""openai_shim.py -- small local filter between the P7 service and Ollama.

The P7 HostedLLM adapter sends `reasoning_effort` (an OpenAI reasoning-model
parameter) on every chat completion. Ollama rejects it with HTTP 400
('"llama3.2:3b" does not support thinking'). This shim strips parameters
Ollama does not accept and forwards the rest unchanged to Ollama's
OpenAI-compatible endpoint, so the UNCHANGED P7 service can talk to Ollama.

Usage:
  python scripts/openai_shim.py [--port 11435] [--ollama http://127.0.0.1:11434]
Point the P7 service at the shim:
  DOCMIND_LLM_BASE_URL=http://127.0.0.1:11435/v1
  DOCMIND_LLM_MODEL=docmind-ft
  DOCMIND_LLM_API_KEY=ollama   (dummy placeholder, not a secret)

Stripped parameters (Ollama rejects or ignores them):
  reasoning_effort, reasoning, thinking, effort
Everything else (model, messages, max_completion_tokens, temperature, etc.)
is forwarded verbatim. Only /v1/chat/completions is proxied; GET /health
returns {"status": "ok"}. The shim binds 127.0.0.1 only and is
unauthenticated — do not expose it beyond localhost.
"""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STRIP_PARAMS = {"reasoning_effort", "reasoning", "thinking", "effort"}


class ShimHandler(BaseHTTPRequestHandler):
    ollama_base = "http://127.0.0.1:11434"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # keep stdout quiet
        pass

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") == "/health":
            self._send_json(200, {"status": "ok"})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        if self.path.rstrip("/") != "/v1/chat/completions":
            self._send_json(
                404,
                {
                    "error": {
                        "message": "shim only proxies /v1/chat/completions",
                        "type": "not_found",
                    }
                },
            )
            return
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            self._send_json(
                400, {"error": {"message": "invalid JSON", "type": "invalid_request_error"}}
            )
            return
        stripped = [k for k in STRIP_PARAMS if k in payload]
        for k in stripped:
            payload.pop(k, None)
        req = urllib.request.Request(
            self.ollama_base + "/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                body = resp.read()
                self.send_response(resp.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        except urllib.error.HTTPError as exc:
            body = exc.read()
            self.send_response(exc.code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except Exception as exc:
            self._send_json(
                502, {"error": {"message": f"shim upstream error: {exc}", "type": "upstream_error"}}
            )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Strip Ollama-unsupported params from OpenAI chat requests."
    )
    ap.add_argument("--port", type=int, default=11435)
    ap.add_argument("--ollama", default="http://127.0.0.1:11434")
    args = ap.parse_args()
    ShimHandler.ollama_base = args.ollama.rstrip("/")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), ShimHandler)
    print(
        f"openai_shim listening on http://127.0.0.1:{args.port}/v1 -> {args.ollama}/v1", flush=True
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
