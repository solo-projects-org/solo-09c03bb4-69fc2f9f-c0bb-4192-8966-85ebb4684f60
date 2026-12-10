#!/usr/bin/env python3
"""Raw-socket probes for the failure modes listed in the task.

Covers:
  * DPC1 truncation / bad magic / zero-pair / trailing bytes -> 4xx, state kept,
    and the same keep-alive connection remains usable afterwards;
  * a stalled DPC1 upload must not block /health, /api/v1/state or standalone
    evaluation;
  * same-pair retransmission with zero-mask padding differences and empty
    replies across JSON / DPC1 f32 / DPC1 f64 -> duplicates, not 409;
  * empty-reply JSON / binary cross-format equality;
  * non-finite pair results / weights -> 4xx, step and weights preserved;
  * large common weight offset + tiny lr -> delta 4e-7.

Usage: python3 tests/verify_robustness.py [--base-url URL]
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dpo_client import DPOClient, DPOHTTPError, spawn_server, stop_server  # noqa: E402

from dpo_coordinator.binary import encode_batch  # noqa: E402
from dpo_coordinator.math_core import Reply  # noqa: E402

FAILURES: list[str] = []
CHECKS = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


class RawConn:
    """Minimal keep-alive HTTP/1.1 client on a raw socket."""

    def __init__(self, host: str, port: int):
        self.sock = socket.create_connection((host, port), timeout=10)
        self.buf = b""

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass

    def send_raw(self, data: bytes) -> None:
        self.sock.sendall(data)

    def request_bytes(self, method: str, path: str, body: bytes, ctype: str,
                      extra_headers: str = "") -> bytes:
        head = (f"{method} {path} HTTP/1.1\r\nHost: x\r\nConnection: keep-alive\r\n"
                f"Content-Type: {ctype}\r\nContent-Length: {len(body)}\r\n{extra_headers}\r\n")
        return head.encode() + body

    def read_response(self) -> tuple[int, dict]:
        while b"\r\n\r\n" not in self.buf:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise RuntimeError("connection closed while reading headers")
            self.buf += chunk
        head, self.buf = self.buf.split(b"\r\n\r\n", 1)
        lines = head.decode("latin-1").split("\r\n")
        status = int(lines[0].split()[1])
        headers = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        length = int(headers.get("content-length", "0"))
        while len(self.buf) < length:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise RuntimeError("connection closed while reading body")
            self.buf += chunk
        body, self.buf = self.buf[:length], self.buf[length:]
        try:
            payload = json.loads(body.decode())
        except Exception:
            payload = {"_raw": body[:200]}
        return status, payload

    def call(self, method: str, path: str, body: bytes = b"", ctype: str = "application/json"):
        self.send_raw(self.request_bytes(method, path, body, ctype))
        return self.read_response()


def reply_obj(h, tokens, mask=None):
    d = {"h": h, "token_ids": tokens}
    if mask is not None:
        d["mask"] = mask
    return d


def enc(pairs, dtype="<f4"):
    out = []
    for p in pairs:
        def r(x):
            return Reply(h=np.asarray(x["h"], dtype=np.float64),
                         tokens=np.asarray(x["token_ids"], dtype=np.int64),
                         mask=np.asarray(x["mask"], dtype=np.uint8))
        out.append({"pair_id": p["pair_id"], "chosen": r(p["chosen"]), "rejected": r(p["rejected"])})
    return encode_batch(out, dtype=dtype)


BASE_PAIR = {
    "pair_id": 0,
    "chosen": {"h": [[0.5, 1.0], [9.0, 9.0]], "token_ids": [0, 1], "mask": [1, 0]},
    "rejected": {"h": [[-0.5, 0.2]], "token_ids": [1], "mask": [1]},
}


def setup_step(client: DPOClient, pair_ids=(0, 1), lr=0.01, beta=0.5, w=None) -> str:
    w = w or [[1.0, 0.2], [0.3, 0.9], [0.1, -0.4]]
    client.put_weights(w)
    return client.open_step(list(pair_ids), beta=beta, lr=lr)["step_id"]


def probe_binary_framing(client: DPOClient, host: str, port: int) -> None:
    print("\n-- DPC1 framing / rejection / connection reuse --")
    sid = setup_step(client, pair_ids=(0, 1))
    good = enc([BASE_PAIR], "<f8")
    conn = RawConn(host, port)

    # 1) truncation: declared length covers full body, only 20 bytes sent
    trunc = good[:20]
    conn.send_raw(conn.request_bytes(
        "POST", f"/api/v1/steps/{sid}/batches", good, "application/octet-stream")[:0])
    # Send the real header with full length but cut the body short, then half-close.
    head = (f"POST /api/v1/steps/{sid}/batches HTTP/1.1\r\nHost: x\r\nConnection: keep-alive\r\n"
            f"Content-Type: application/octet-stream\r\nContent-Length: {len(good)}\r\n\r\n").encode()
    conn.send_raw(head + trunc)
    conn.sock.shutdown(socket.SHUT_WR)
    st, body = conn.read_response()
    check("truncated DPC1 -> 400 invalid_input", st == 400 and body.get("error") == "invalid_input",
          f"{st} {body}")
    conn.close()

    # A fresh connection is used for the rest of the framing probes.
    conn = RawConn(host, port)
    st2, _ = conn.call("GET", "/health")
    check("server still healthy after truncated upload", st2 == 200, f"{st2}")
    conn.close()

    # fresh connection for each remaining framing probe, then reuse within it
    conn = RawConn(host, port)
    # 2) bad magic
    bad = b"XXXX" + good[4:]
    st, body = conn.call("POST", f"/api/v1/steps/{sid}/batches", bad, "application/octet-stream")
    check("bad magic -> 400", st == 400 and body.get("error") == "invalid_input", f"{st} {body}")
    st, _ = conn.call("GET", "/api/v1/step" + "s/" + sid)
    check("same connection reused after bad magic", st == 200, f"{st}")

    # 3) zero pairs -> 400
    zero = good[:8] + (0).to_bytes(4, "little")
    st, body = conn.call("POST", f"/api/v1/steps/{sid}/batches", zero, "application/octet-stream")
    check("zero-pair DPC1 -> 400", st == 400, f"{st} {body}")
    st, _ = conn.call("GET", "/health")
    check("same connection reused after zero-pair body", st == 200, f"{st}")

    # 4) trailing bytes inside declared length -> 400, connection reusable
    st, body = conn.call("POST", f"/api/v1/steps/{sid}/batches", good + b"JUNK",
                         "application/octet-stream")
    check("trailing bytes -> 400", st == 400 and body.get("error") == "invalid_input", f"{st} {body}")
    st, st_body = conn.call("GET", "/api/v1/state")
    check("state intact after trailing-bytes reject",
          st == 200 and st_body.get("current_step", {}).get("received_count") == 0, str(st_body))
    # and the very next DPC1 request on the same connection must succeed
    st, body = conn.call("POST", f"/api/v1/steps/{sid}/batches", good, "application/octet-stream")
    check("valid DPC1 accepted on same connection after rejects",
          st == 200 and body.get("accepted") == 1, f"{st} {body}")
    conn.close()

    # 5) early rejection before body parsing (409 step_already_open) must not
    #    leave bytes that poison the next request on the same connection.
    conn = RawConn(host, port)
    body = b'{"pair_ids":[1],"beta":1,"lr":1}'
    st, resp = conn.call("POST", "/api/v1/steps", body)
    check("second open -> 409", st == 409 and resp.get("error") == "step_already_open",
          f"{st} {resp}")
    st, resp = conn.call("GET", "/health")
    check("keep-alive connection clean after 409 with unread body", st == 200, f"{st} {resp}")
    # A route that never reads its body (404) must also not poison the stream.
    st, _ = conn.call("POST", "/nope", b'{"x": 1}')
    check("unknown route -> 404", st == 404, f"{st}")
    st, resp = conn.call("GET", "/api/v1/state")
    check("connection clean after 404 with body", st == 200, f"{st} {resp}")
    conn.close()

    # 6) non-finite hidden in binary -> 400 and nothing merged
    nan_pair = json.loads(json.dumps(BASE_PAIR))
    nan_pair["pair_id"] = 1
    raw = bytearray(enc([nan_pair], "<f8"))
    # chosen h[0,0] is the first float after header+pid+T+D
    off = 4 + 4 + 4 + 8 + 8
    raw[off:off + 8] = np.asarray([np.nan], dtype="<f8").tobytes()
    try:
        client.request("POST", f"/api/v1/steps/{sid}/batches", raw=bytes(raw),
                       content_type="application/octet-stream")
        check("NaN hidden in DPC1 -> 4xx", False)
    except DPOHTTPError as e:
        check("NaN hidden in DPC1 -> 4xx", 400 <= e.status < 500, str(e))
    stp = client.get_step(sid)
    check("state untouched after NaN binary", stp["received_pair_ids"] == [0], str(stp))
    client.abort(sid)


def probe_stall(client: DPOClient, host: str, port: int) -> None:
    print("\n-- stalled DPC1 stream must not block status/eval --")
    sid = setup_step(client, pair_ids=(0, 1))
    good = enc([BASE_PAIR], "<f8")
    stalled = RawConn(host, port)
    # Declare the full length but send only the first bytes, then hang.
    stalled.send_raw(stalled.request_bytes(
        "POST", f"/api/v1/steps/{sid}/batches", good, "application/octet-stream"))
    stalled.sock.sendall(good[:16])
    time.sleep(0.2)
    t0 = time.time()
    ok = True
    try:
        client.health()
        client.state()
        ev = client.evaluate_pairs([BASE_PAIR], beta=0.5)
        ok = ev.get("ok") is True
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"  stall probe exception: {e}")
    dt = time.time() - t0
    check("health/state/standalone-eval responsive during stalled upload",
          ok and dt < 3.0, f"dt={dt:.2f}s")
    stalled.close()
    try:
        client.abort(sid)
    except DPOHTTPError:
        pass


def probe_dedup_cross_format(client: DPOClient) -> None:
    print("\n-- retransmission identity: valid bits, padding, empty replies --")
    sid = setup_step(client, pair_ids=(0, 1, 2, 3))

    # same pair, extra zero-mask padding appended via JSON
    info = client.send_pairs(sid, [BASE_PAIR])
    check("pair0 accepted", info["accepted"] == 1, str(info))
    padded = json.loads(json.dumps(BASE_PAIR))
    padded["chosen"]["h"] += [[7.0, -7.0]]
    padded["chosen"]["token_ids"] += [2]
    padded["chosen"]["mask"] += [0]
    padded["rejected"]["h"] += [[5.0, 5.0], [1.0, 1.0]]
    padded["rejected"]["token_ids"] += [0, 2]
    padded["rejected"]["mask"] += [0, 0]
    info = client.send_pairs(sid, [padded])
    check("padding-only retransmit -> duplicates (no 409)",
          info["accepted"] == 0 and info["duplicates"] == 1, str(info))

    # f64 and f32 retransmits of bit-identical content are duplicates.
    # 0.5 / 1.0 / -0.5 / 0.25 are exact in both precisions.
    exact = json.loads(json.dumps(BASE_PAIR))
    exact["pair_id"] = 1
    exact["rejected"]["h"] = [[-0.5, 0.25]]
    info = client.send_pairs(sid, [exact])
    check("pair1 (exact binary values) accepted", info["accepted"] == 1, str(info))
    for dt in ("<f8", "<f4"):
        info = client.send_binary(sid, enc([exact], dt))
        check(f"DPC1 {dt} retransmit of bit-identical content -> duplicate",
              info["accepted"] == 0 and info["duplicates"] == 1, str(info))

    # f32 quantisation of a non-representable float64 value is a real content
    # change and must conflict rather than silently dedup.
    nonrepr = json.loads(json.dumps(BASE_PAIR))
    nonrepr["pair_id"] = 2
    nonrepr["chosen"]["h"] = [[0.1, 1.0], [9.0, 9.0]]
    nonrepr["chosen"]["token_ids"] = [0, 1]
    nonrepr["chosen"]["mask"] = [1, 0]
    info = client.send_pairs(sid, [nonrepr])
    check("pair2 (0.1 value) accepted", info["accepted"] == 1, str(info))
    try:
        client.send_binary(sid, enc([nonrepr], "<f4"))
        check("float32-quantised retransmit -> 409", False)
    except DPOHTTPError as e:
        check("float32-quantised retransmit -> 409 conflict",
              e.status == 409 and e.payload["error"] == "conflict", str(e))

    # a changed valid token is a conflict
    conflict = json.loads(json.dumps(BASE_PAIR))
    conflict["chosen"]["token_ids"][0] = 2
    try:
        client.send_pairs(sid, [conflict])
        check("valid-bit change -> 409", False)
    except DPOHTTPError as e:
        check("valid-bit change -> 409 conflict", e.status == 409 and e.payload["error"] == "conflict",
              str(e))

    # empty replies: JSON object, JSON positions, f32, f64 are one identity
    empty_json = {"pair_id": 3, "chosen": {"h": [], "token_ids": [], "mask": []},
                  "rejected": {"h": [], "token_ids": [], "mask": []}}
    info = client.send_pairs(sid, [empty_json])
    check("empty JSON reply accepted once", info["accepted"] == 1, str(info))
    info = client.send_pairs(sid, [{"pair_id": 3, "chosen": {"positions": []},
                                    "rejected": []}])
    check("empty positions / bare-list reply -> duplicate",
          info["accepted"] == 0 and info["duplicates"] == 1, str(info))
    for dt in ("<f4", "<f8"):
        info = client.send_binary(sid, enc([empty_json], dt))
        check(f"empty DPC1 {dt} -> duplicate", info["accepted"] == 0 and info["duplicates"] == 1,
              str(info))
    # scoring the empty pair still works and leaves the other pair's gradient alone
    ev = client.evaluate(sid, pair_ids=[3])
    check("empty pair evaluates to beta*ln2",
          abs(ev["loss"] - 0.5 * float(np.log(2))) < 1e-12, str(ev))
    client.abort(sid)


def probe_numeric_guards(client: DPOClient) -> None:
    print("\n-- non-finite results and weights are 4xx, state preserved --")
    # Pair whose math is finite but whose DPO loss overflows: delta = -1e308
    # with beta = 1e308 gives softplus(-delta) = 1e308 -> finite; use beta=inf
    # via weights instead: huge hidden values can overflow the model output.
    # Logits overflow to +inf: after centring rows are [2,0] and [0,0],
    # so 2 * 1e308 overflows.
    w = [[1.0, 0.0], [-1.0, 0.0]]
    client.put_weights(w)
    sid = client.open_step([0], beta=1.0, lr=1.0)["step_id"]
    huge = {"pair_id": 0,
            "chosen": {"h": [[1e308, 0.0]], "token_ids": [0], "mask": [1]},
            "rejected": {"h": [[0.0, 0.0]], "token_ids": [1], "mask": [1]}}
    try:
        info = client.send_pairs(sid, [huge])
        check("overflowing pair rejected with 4xx", False, str(info))
    except DPOHTTPError as e:
        check("overflowing pair -> 4xx and step untouched",
              400 <= e.status < 500 and client.get_step(sid)["received_count"] == 0, str(e))

    # commit-time guard: hand the coordinator a non-finite gradient directly
    from dpo_coordinator.store import Coordinator

    co = Coordinator()
    co.set_weights_payload({"weights": [[1.0, 0.0], [0.0, 1.0]]})
    sid2 = co.open_step({"pair_ids": [0], "beta": 1.0, "lr": 1.0})["step_id"]
    co.ingest_json_batch(sid2, {"pairs": [
        {"pair_id": 0,
         "chosen": {"h": [[0.1, 0.2]], "token_ids": [0], "mask": [1]},
         "rejected": {"h": [[0.3, 0.1]], "token_ids": [1], "mask": [1]}}]})
    co.step["grad_sum"][:] = np.inf
    try:
        co.commit_step(sid2)
        check("non-finite commit rejected", False)
    except Exception as e:  # noqa: BLE001
        check("non-finite commit -> 4xx, step open, weights preserved",
              getattr(e, "status", 500) == 400 and co.phase == "open"
              and np.array_equal(co.w_cur, np.array([[1.0, 0.0], [0.0, 1.0]])), str(e))
    co.abort_step(sid2)

    # invalid weights are rejected while idle (400), not merely 409 step_open
    client.abort(sid)
    try:
        client.request("PUT", "/api/v1/weights",
                       raw=b'{"weights": [[NaN, 0.0], [0.0, 1.0]]}',
                       content_type="application/json")
        check("NaN weights -> 4xx", False)
    except DPOHTTPError as e:
        check("NaN weights -> 400", e.status == 400, str(e))
    try:
        client.request("PUT", "/api/v1/weights", raw=b"{}", content_type="application/json")
        check("empty weight body -> 400", False)
    except DPOHTTPError as e:
        check("empty weight body -> 400", e.status == 400, str(e))


def probe_large_offset(client: DPOClient) -> None:
    print("\n-- large common weight offset, tiny lr --")
    client.put_weights([[1e18, 10.0], [1e18, 0.0]])
    # Exact task anchor: chosen has an attached zero-mask padding position.
    pair = {"pair_id": 0,
            "chosen": {"h": [[1.0, 2.0], [9.0, 9.0]], "token_ids": [0, 1], "mask": [1, 0]},
            "rejected": {"h": [[0.0, 2.0]], "token_ids": [1], "mask": [1]}}
    sid = client.open_step([0], beta=1.0, lr=1e-7)["step_id"]
    info = client.send_pairs(sid, [pair])
    check("large-offset pair accepted", info["accepted"] == 1, str(info))
    ev_in = client.evaluate(sid)
    check("pre-commit delta is 0 at large offset", abs(ev_in["pairs"][0]["delta"]) <= 1e-12,
          str(ev_in["pairs"][0]))
    comm = client.commit(sid)
    check("commit at large offset ok", comm["status"] == "committed", str(comm))
    ev = client.evaluate_pairs([pair], beta=1.0)
    delta = ev["pairs"][0]["delta"]
    check("post-commit delta == 4e-7 (|err| <= 1e-12)", abs(delta - 4e-7) <= 1e-12, f"delta={delta!r}")
    check("loss finite after large-offset step", np.isfinite(ev["loss"]), str(ev))
    # A micro-step must remain visible in the stored weights themselves.
    w = np.asarray(client.get_current_weights(), dtype=np.float64)
    check("W[0,1] moved by ~1e-7 (not swallowed by the 1e18 offset)",
          abs(w[0, 1] - 10.0000001) <= 1e-12, repr(w[0, 1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=None)
    args = ap.parse_args()

    proc = None
    if args.base_url:
        from urllib.parse import urlparse
        u = urlparse(args.base_url)
        host, port = u.hostname, u.port or 80
        client = DPOClient(args.base_url)
        client.health()
    else:
        proc, client, log_path = spawn_server()
        from urllib.parse import urlparse
        u = urlparse(client.base_url)
        host, port = u.hostname, u.port
        print(f"[info] spawned server log {log_path}")

    try:
        probe_binary_framing(client, host, port)
        probe_stall(client, host, port)
        probe_dedup_cross_format(client)
        probe_numeric_guards(client)
        probe_large_offset(client)
    except Exception:
        import traceback
        traceback.print_exc()
        FAILURES.append("exception in probe run")
    finally:
        if proc is not None:
            stop_server(proc)

    print(f"\n{CHECKS} checks, {len(FAILURES)} failures")
    if FAILURES:
        print("FAILED:", FAILURES)
        return 1
    print("ROBUSTNESS PROBES PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
