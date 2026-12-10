"""Minimal stdlib-only HTTP client + server launcher for the DPO API tests.

No third-party dependencies are required by the anchor/lifecycle tests so they
can run against a Docker Compose service or a locally spawned process with any
Python 3.11 interpreter.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


class DPOHTTPError(RuntimeError):
    def __init__(self, status: int, payload: Any):
        self.status = status
        self.payload = payload
        code = payload.get("error") if isinstance(payload, dict) else None
        detail = payload.get("detail") if isinstance(payload, dict) else str(payload)
        super().__init__(f"HTTP {status} {code}: {detail}")


def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def wait_health(base_url: str, timeout: float = 60.0, proc: subprocess.Popen | None = None) -> dict:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"server process exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(base_url + "/health", timeout=2) as r:
                return json.loads(r.read().decode())
        except Exception as e:  # noqa: BLE001 - retry until ready
            last = e
            time.sleep(0.25)
    raise TimeoutError(f"server did not become healthy: {last}")


class DPOClient:
    def __init__(self, base_url: str, timeout: float = 600.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def request(
        self,
        method: str,
        path: str,
        body: Any = None,
        *,
        raw: bytes | None = None,
        content_type: str | None = None,
        expected: int | tuple[int, ...] | None = None,
    ) -> Any:
        data = None
        headers = {"Accept": "application/json"}
        if raw is not None:
            data = raw
            headers["Content-Type"] = content_type or "application/octet-stream"
        elif body is not None:
            data = json.dumps(body, allow_nan=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.base_url + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                status = r.status
                payload = r.read()
        except urllib.error.HTTPError as e:
            status = e.code
            payload = e.read()
        try:
            parsed = json.loads(payload.decode("utf-8")) if payload else None
        except (UnicodeDecodeError, json.JSONDecodeError):
            parsed = payload
        if expected is not None:
            wanted = expected if isinstance(expected, tuple) else (expected,)
            if status not in wanted:
                raise DPOHTTPError(status, parsed)
        elif status >= 400:
            raise DPOHTTPError(status, parsed)
        return parsed

    # -- convenience wrappers ------------------------------------------------

    def health(self) -> dict:
        return self.request("GET", "/health")

    def state(self) -> dict:
        return self.request("GET", "/api/v1/state")

    def put_weights(self, weights: list, *, reference: list | None = None) -> dict:
        body = {"weights": weights} if reference is None else {"current": weights, "reference": reference}
        return self.request("PUT", "/api/v1/weights", body)

    def get_current_weights(self) -> list:
        return self.request("GET", "/api/v1/weights/current")["weights"]

    def sync_reference(self, expected: int | tuple[int, ...] | None = 200) -> dict:
        return self.request("POST", "/api/v1/weights/sync-reference", expected=expected)

    def open_step(self, pair_ids: list, beta: float, lr: float, step_id: str | None = None) -> dict:
        body: dict[str, Any] = {"pair_ids": pair_ids, "beta": beta, "lr": lr}
        if step_id is not None:
            body["step_id"] = step_id
        return self.request("POST", "/api/v1/steps", body, expected=201)

    def send_pairs(self, sid: str, pairs: list, *, batch_id: str | None = None) -> dict:
        body: dict[str, Any] = {"pairs": pairs}
        if batch_id:
            body["batch_id"] = batch_id
        return self.request("POST", f"/api/v1/steps/{sid}/batches", body)

    def send_binary(self, sid: str, raw: bytes) -> dict:
        return self.request(
            "POST", f"/api/v1/steps/{sid}/batches", raw=raw,
            content_type="application/octet-stream",
        )

    def evaluate(self, sid: str, pair_ids: list | None = None) -> dict:
        return self.request("POST", f"/api/v1/steps/{sid}/evaluate",
                            {} if pair_ids is None else {"pair_ids": pair_ids})

    def commit(self, sid: str) -> dict:
        return self.request("POST", f"/api/v1/steps/{sid}/commit")

    def abort(self, sid: str) -> dict:
        return self.request("POST", f"/api/v1/steps/{sid}/abort")

    def get_step(self, sid: str) -> dict:
        return self.request("GET", f"/api/v1/steps/{sid}")

    def evaluate_pairs(self, pairs: list, beta: float = 1.0) -> dict:
        return self.request("POST", "/api/v1/evaluate", {"beta": beta, "pairs": pairs})

    def reset(self) -> dict:
        return self.request("POST", "/api/v1/reset")

    def rss(self) -> dict:
        return self.request("GET", "/debug/rss")


def spawn_server(port: int | None = None, *, extra_env: dict | None = None,
                 log_path: Path | None = None) -> tuple[subprocess.Popen, DPOClient, Path]:
    """Spawn ``python -m dpo_coordinator`` from the repo root."""
    port = port or free_port()
    log_path = log_path or (ROOT / "tests" / f".server-{port}.log")
    log_f = open(log_path, "wb")  # noqa: SIM115 - kept for process lifetime
    env = os.environ.copy()
    env["DPO_HOST"] = "127.0.0.1"
    env["DPO_PORTS"] = str(port)
    env["PYTHONUNBUFFERED"] = "1"
    if extra_env:
        env.update(extra_env)
    proc = subprocess.Popen(
        [sys.executable, "-m", "dpo_coordinator"],
        cwd=str(ROOT), env=env, stdout=log_f, stderr=subprocess.STDOUT,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        wait_health(base, timeout=90, proc=proc)
    except Exception:
        proc.kill()
        print(log_path.read_text(errors="replace")[-4000:], file=sys.stderr)
        raise
    return proc, DPOClient(base, timeout=900), log_path


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
