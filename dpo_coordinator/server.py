"""HTTP front-end for the DPO coordination API.

Standard-library ``ThreadingHTTPServer`` is used on purpose: the only heavy
dependency is NumPy (math_core), and the service stays small enough for a
128 MiB container.  The coordinator owns all state and locking; this module
only does routing, (de)serialisation and HTTP status mapping.

Ports: ``DPO_PORTS`` (comma separated, default ``8080,8000``) are all served
by the same process/coordinator, which makes the service reachable on the
common 8080/8000 conventions as well as the single ``DPO_PORT`` override.
"""

from __future__ import annotations

import json
import logging
import os
import resource
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from .binary import BinaryError, BinaryReader
from .store import (
    ConflictError,
    Coordinator,
    DPOError,
    NotFoundError,
    ValidationError,
    StateError,
)

LOG = logging.getLogger("dpo")

# Grace period for flushing the declared-but-unused tail of a malformed
# request body before closing the connection (seconds).
_DRAIN_TIMEOUT_S = 5.0
# Hard cap on an unread body we are willing to drain for connection reuse.
_MAX_DRAIN_BYTES = 256 * 1024 * 1024

MANIFEST = {
    "service": "dpo-coordinator",
    "version": "1.0.0",
    "description": "Multi-machine micro-batch DPO coordination API (VxD bias-free current/reference weights)",
    "formula": {
        "reply_score": "sum over mask==1 positions of log_softmax(W @ h)[token_id]",
        "delta": "(S_chosen(W)-S_chosen(W_ref)) - (S_rejected(W)-S_rejected(W_ref))",
        "loss": "beta * softplus(-delta) = beta * (-log sigmoid(delta))",
        "update": "W <- W - lr * mean_over_declared_pairs(grad L)",
    },
    "endpoints": [
        {"method": "GET", "path": "/health"},
        {"method": "GET", "path": "/api/v1/state"},
        {"method": "POST", "path": "/api/v1/reset", "note": "clear steps/history; weights retained"},
        {"method": "PUT", "path": "/api/v1/weights", "body": {"weights": "VxD (sets current+reference)"}},
        {"method": "PUT", "path": "/api/v1/weights/current"},
        {"method": "PUT", "path": "/api/v1/weights/reference"},
        {"method": "GET", "path": "/api/v1/weights/current"},
        {"method": "GET", "path": "/api/v1/weights/reference"},
        {"method": "POST", "path": "/api/v1/weights/sync-reference", "note": "idle only"},
        {"method": "POST", "path": "/api/v1/steps", "body": {"pair_ids": "[...]", "beta": 1.0, "lr": 1.0}},
        {"method": "GET", "path": "/api/v1/steps"},
        {"method": "GET", "path": "/api/v1/steps/{step_id}"},
        {"method": "POST", "path": "/api/v1/steps/{step_id}/batches", "note": "JSON or DPC1 binary (application/octet-stream)"},
        {"method": "POST", "path": "/api/v1/steps/{step_id}/evaluate"},
        {"method": "POST", "path": "/api/v1/steps/{step_id}/commit"},
        {"method": "POST", "path": "/api/v1/steps/{step_id}/abort"},
        {"method": "POST", "path": "/api/v1/evaluate", "body": {"beta": 1.0, "pairs": "[...]"}},
        {"method": "GET", "path": "/debug/rss"},
    ],
    "pair_schema": {
        "pair_id": "int or str",
        "chosen": {
            "h": "[[D floats], ...] hidden vectors per position",
            "token_ids": "[int, ...] word ids per position",
            "mask": "[0|1, ...] validity per position (omit => all valid)",
        },
        "rejected": "same as chosen",
        "aliases": "h/hidden/hidden_states/vectors; token_ids/tokens/word_ids/input_ids; mask/masks/attention_mask",
    },
    "binary": "DPC1 v1 little-endian streaming codec; see dpo_coordinator/binary.py",
}

_INDEX_HTML = """<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>DPO Coordinator</title><style>body{font-family:system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#1a1a1a}
code,pre{background:#f4f4f5;border-radius:6px}pre{padding:.8rem;overflow:auto}h1{margin-bottom:.2rem}
table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:.4rem .6rem;text-align:left;font-size:.92rem}
.ok{color:#0a7d2c;font-weight:600}</style></head><body>
<h1>DPO 协调服务</h1><p class="ok" id="health">checking…</p>
<p>多机微批变长偏好对 DPO 协调 API。数学约定：回复分 = 有效位 <code>log_softmax(W·h)[token]</code> 之和；
损失 = <code>β · softplus(-Δ)</code>，Δ 为胜负相对参考分差；提交时按开步声明的全步对均摊梯度并以 lr 更新当前 V×D 权重。</p>
<h2>快速验证（锚点）</h2>
<pre>python tests/verify_anchor.py --base-url http://127.0.0.1:8080</pre>
<h2>主要端点</h2>
<table><tr><th>方法</th><th>路径</th><th>说明</th></tr>
<tr><td>GET</td><td>/health</td><td>健康检查</td></tr>
<tr><td>PUT</td><td>/api/v1/weights</td><td>设置 V×D 当前与参考权重 {"weights":[[...]]}</td></tr>
<tr><td>POST</td><td>/api/v1/weights/sync-reference</td><td>空闲时同步参考权重（开步中 409 拒收）</td></tr>
<tr><td>POST</td><td>/api/v1/steps</td><td>开步：{"pair_ids":[...],"beta":1,"lr":1}</td></tr>
<tr><td>POST</td><td>/api/v1/steps/&lt;id&gt;/batches</td><td>收微批（JSON 或 DPC1 二进制流式）</td></tr>
<tr><td>POST</td><td>/api/v1/steps/&lt;id&gt;/evaluate</td><td>评估已收偏好对</td></tr>
<tr><td>POST</td><td>/api/v1/steps/&lt;id&gt;/commit</td><td>缺对 409；全到齐则均摊梯度更新当前权重</td></tr>
<tr><td>POST</td><td>/api/v1/steps/&lt;id&gt;/abort</td><td>中止并丢弃本步</td></tr>
<tr><td>POST</td><td>/api/v1/evaluate</td><td>无状态评估任意偏好对</td></tr>
<tr><td>GET</td><td>/api/v1/state</td><td>全局状态</td></tr></table>
<p>完整契约见 <code>README.md</code> 与 <code>GET /</code>（JSON 清单）。</p>
<script>fetch('/health').then(r=>r.json()).then(j=>{document.getElementById('health').textContent='● '+j.status+' phase='+(j.phase||'?');}).catch(e=>{document.getElementById('health').textContent='● unreachable';});</script>
</body></html>"""


class DPOHandler(BaseHTTPRequestHandler):
    server_version = "DPOCoordinator/1.0"
    protocol_version = "HTTP/1.1"

    # -- helpers ------------------------------------------------------------

    @property
    def coord(self) -> Coordinator:
        return self.server.coord  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args) -> None:
        LOG.info("%s - %s", self.address_string(), fmt % args)

    def _content_length(self) -> int:
        raw = self.headers.get("Content-Length")
        if raw is None:
            return 0
        if self.headers.get("Transfer-Encoding"):
            # Chunked bodies are not supported; refuse rather than misframe.
            raise ValidationError("chunked request bodies are not supported; send Content-Length",
                                  code="length_required", status=411)
        try:
            length = int(raw)
        except (TypeError, ValueError):
            raise ValidationError("invalid Content-Length header") from None
        if length < 0:
            raise ValidationError("negative Content-Length")
        return length

    def _read_body(self, length: int) -> bytes:
        """Read exactly ``length`` bytes, never crossing the request boundary."""
        chunks: list[bytes] = []
        remaining = length
        while remaining > 0:
            chunk = self.rfile.read(remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        self._body_remaining = remaining
        return b"".join(chunks)
    def _read_json_body(self, *, allow_empty: bool = False) -> dict:
        length = self._content_length()
        if length == 0:
            if allow_empty:
                return {}
            raise ValidationError("request body must be a JSON object")
        if length > 512 * 1024 * 1024:
            raise ValidationError("JSON body too large; use DPC1 binary micro-batches",
                                  code="payload_too_large")
        raw = self._read_body(length)
        if len(raw) != length:
            raise ValidationError("truncated request body")
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise ValidationError(f"invalid JSON body: {e}")
        if not isinstance(data, dict):
            raise ValidationError("JSON body must be an object")
        return data

    def _discard_request_body(self) -> None:
        """Consume any unread bytes of the declared body.

        Called after every request (in ``finally``) so an early rejection --
        e.g. 409 before the body was parsed, or a 404 route -- cannot leave
        bytes that a later request on the same keep-alive connection would
        misread as a request line.  Incomplete drains close the connection.
        """
        remaining = getattr(self, "_body_remaining", 0)
        if remaining <= 0:
            return
        if remaining > _MAX_DRAIN_BYTES:
            # Refuse to swallow an enormous unread body; close instead.
            self.close_connection = True
            self._body_remaining = 0
            return
        try:
            self.connection.settimeout(_DRAIN_TIMEOUT_S)
        except OSError:
            self.close_connection = True
            self._body_remaining = 0
            return
        try:
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, 65536))
                if not chunk:
                    self.close_connection = True
                    break
                remaining -= len(chunk)
        except (OSError, TimeoutError):
            self.close_connection = True
        finally:
            try:
                self.connection.settimeout(None)
            except OSError:
                pass
            self._body_remaining = 0

    def _send_json(self, status: int, obj: dict | list) -> None:
        # Never fail while serialising an error response because of NaN/Inf.
        body = json.dumps(obj, allow_nan=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _send_bytes(self, status: int, body: bytes, content_type: str) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            # The client went away; close this connection rather than trying
            # to reuse it for a request whose response never arrived.
            self.close_connection = True

    def _send_html(self, status: int, html: str) -> None:
        self._send_bytes(status, html.encode("utf-8"), "text/html; charset=utf-8")

    def _error(self, exc: DPOError) -> None:
        LOG.warning("request failed: %s %s -> %s %s", self.command, self.path, exc.code, exc.detail)
        self._send_json(exc.status, {"ok": False, "error": exc.code, "detail": exc.detail})

    def _drain_after_binary_error(self, reader: BinaryReader) -> None:
        """Best-effort drain of the declared body after a parse error.

        If the declared length is larger than what was sent (and the peer
        stutters or dies), give up after a short grace period and close the
        connection instead of occupying a worker indefinitely.  The request
        has already failed with a 4xx either way; the coordinator state is
        untouched.
        """
        try:
            self.connection.settimeout(_DRAIN_TIMEOUT_S)
        except OSError:
            pass
        try:
            reader.drain()
        except (BinaryError, OSError, TimeoutError):
            self.close_connection = True
        finally:
            self._body_remaining = 0 if reader.remaining is None else max(reader.remaining, 0)
            if self.close_connection:
                self._body_remaining = 0
            try:
                self.connection.settimeout(None)
            except OSError:
                pass

    def _route(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        # Common alternative API prefixes are accepted as aliases.
        if path == "/v1":
            path = "/api/v1"
        elif path.startswith("/v1/"):
            path = "/api" + path
        method = self.command
        coord = self.coord

        if method == "GET" and path == "/health":
            st = coord.state()
            self._send_json(200, {"ok": True, "status": "ok", "service": "dpo-coordinator",
                                 "phase": st["phase"], "V": st["V"], "D": st["D"]})
            return
        if method == "GET" and path == "/":
            if (self.headers.get("Accept") or "").lower().startswith("text/html"):
                self._send_html(200, _INDEX_HTML)
            else:
                self._send_json(200, MANIFEST)
            return
        if method == "GET" and path == "/api/v1":
            self._send_json(200, MANIFEST)
            return
        if method == "GET" and path == "/debug/rss":
            ru = resource.getrusage(resource.RUSAGE_SELF)
            self._send_json(200, {"ok": True, "rss_kb": _rss_kb(), "maxrss_kb": int(ru.ru_maxrss)})
            return
        if method == "GET" and path == "/api/v1/state":
            self._send_json(200, coord.state())
            return

        if method == "POST" and path == "/api/v1/reset":
            self._send_json(200, coord.reset())
            return

        # weights -------------------------------------------------------------
        if method == "PUT" and path == "/api/v1/weights":
            body = self._read_json_body()
            info = coord.set_weights_payload(body)
            self._send_json(200, {"ok": True, **info})
            return
        if method == "PUT" and path == "/api/v1/weights/current":
            body = self._read_json_body()
            w = body.get("weights", body.get("current", body))
            info = coord.set_weights_payload({"current": w})
            self._send_json(200, {"ok": True, **info})
            return
        if method == "PUT" and path == "/api/v1/weights/reference":
            body = self._read_json_body()
            w = body.get("weights", body.get("reference", body))
            info = coord.set_weights_payload({"reference": w})
            self._send_json(200, {"ok": True, **info})
            return
        if method == "GET" and path == "/api/v1/weights/current":
            self._send_json(200, coord.get_weights("current"))
            return
        if method == "GET" and path == "/api/v1/weights/reference":
            self._send_json(200, coord.get_weights("reference"))
            return
        if method == "POST" and path == "/api/v1/weights/sync-reference":
            self._send_json(200, coord.sync_reference())
            return

        # steps ---------------------------------------------------------------
        if method == "POST" and path == "/api/v1/steps":
            body = self._read_json_body()
            self._send_json(201, {"ok": True, **coord.open_step(body)})
            return
        if method == "GET" and path == "/api/v1/steps":
            self._send_json(200, coord.list_steps())
            return

        # /api/v1/steps/<sid>/<action>
        parts = path.split("/")
        # ['', 'api', 'v1', 'steps', '<sid>', 'action']
        if len(parts) == 6 and parts[1] == "api" and parts[2] == "v1" and parts[3] == "steps":
            sid = parts[4]
            action = parts[5]
            if method == "GET" and action == "":
                self._send_json(200, coord.get_step(sid))
                return
            if method == "POST" and action in ("batches", "microbatches", "microbatch", "batch"):
                ctype = (self.headers.get("Content-Type") or "").lower()
                if "application/octet-stream" in ctype or ctype.startswith("application/dpo"):
                    length = self._content_length()
                    if length <= 0:
                        raise ValidationError("binary batch requires Content-Length > 0")
                    reader = BinaryReader(self.rfile, max_bytes=length)
                    self._body_remaining = length
                    try:
                        info = coord.ingest_binary_pipeline(
                            sid, reader, allow_trailing=True
                        )
                    except BinaryError as e:
                        # Drain whatever is left of the declared body so the
                        # next request on this keep-alive connection starts
                        # cleanly, then report 400; state is untouched.
                        self._drain_after_binary_error(reader)
                        raise ValidationError(str(e))
                    except DPOError:
                        self._drain_after_binary_error(reader)
                        raise
                    self._body_remaining = reader.remaining or 0
                    self._send_json(200, {"ok": True, **info})
                    return
                body = self._read_json_body()
                info = coord.ingest_json_batch(sid, body)
                self._send_json(200, {"ok": True, **info})
                return
            if method == "POST" and action == "evaluate":
                body = self._read_json_body(allow_empty=True)
                self._send_json(200, coord.evaluate_step(sid, body))
                return
            if method == "POST" and action == "commit":
                self._send_json(200, coord.commit_step(sid))
                return
            if method == "POST" and action == "abort":
                self._send_json(200, coord.abort_step(sid))
                return
            if method == "GET" and action == "":
                self._send_json(200, coord.get_step(sid))
                return

        if method == "GET" and len(parts) == 5 and parts[1] == "api" and parts[2] == "v1" and parts[3] == "steps":
            self._send_json(200, coord.get_step(parts[4]))
            return

        # standalone evaluation ---------------------------------------------
        if method == "POST" and path == "/api/v1/evaluate":
            body = self._read_json_body()
            self._send_json(200, coord.evaluate_pairs(body))
            return

        self._send_json(404, {"ok": False, "error": "not_found", "detail": f"no route for {method} {path}"})

    def do_GET(self) -> None:
        self._dispatch()

    def do_POST(self) -> None:
        self._dispatch()

    def do_PUT(self) -> None:
        self._dispatch()

    def do_HEAD(self) -> None:
        self._dispatch()

    def _dispatch(self) -> None:
        # Track the declared body up front so a route that rejects before (or
        # without) reading it still leaves the connection framed correctly.
        try:
            self._body_remaining = max(self._content_length(), 0)
        except DPOError:
            self._body_remaining = 0
            self.close_connection = True
        try:
            self._route()
        except DPOError as e:
            try:
                self._error(e)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
        except Exception as e:  # never crash the server on a bad request
            LOG.exception("unhandled error")
            try:
                self._send_json(500, {"ok": False, "error": "internal_error", "detail": str(e)})
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
        finally:
            self._discard_request_body()


def _rss_kb() -> int:
    try:
        with open(f"/proc/{os.getpid()}/status", "r", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except OSError:
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return 0


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def serve(host: str, ports: list[int], coord: Coordinator | None = None) -> None:
    logging.basicConfig(
        level=os.environ.get("DPO_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s dpo %(message)s",
    )
    coord = coord or Coordinator()
    servers: list[_Server] = []
    threads: list[threading.Thread] = []
    for port in ports:
        try:
            httpd = _Server((host, port), DPOHandler)
        except OSError as e:
            LOG.error("failed to bind %s:%s: %s", host, port, e)
            continue
        httpd.coord = coord  # type: ignore[attr-defined]
        t = threading.Thread(target=httpd.serve_forever, name=f"dpo-http-{port}", daemon=True)
        t.start()
        servers.append(httpd)
        threads.append(t)
        LOG.info("DPO coordinator listening on http://%s:%s", host, port)
    if not servers:
        raise RuntimeError(f"could not bind any port from {ports}")
    LOG.info("DPO coordinator ready (ports=%s)", [s.server_address[1] for s in servers])
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        LOG.info("shutting down")
        for s in servers:
            s.shutdown()


def main() -> None:
    host = os.environ.get("DPO_HOST", "0.0.0.0")
    port_env = (
        os.environ.get("DPO_PORTS")
        or os.environ.get("DPO_PORT")
        or os.environ.get("PORT")
        or "8080,8000"
    )
    ports = [int(p.strip()) for p in port_env.split(",") if p.strip()]
    serve(host, ports)


if __name__ == "__main__":
    main()
