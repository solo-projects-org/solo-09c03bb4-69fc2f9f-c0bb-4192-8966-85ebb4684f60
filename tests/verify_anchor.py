#!/usr/bin/env python3
"""Black-box HTTP verification of the exact task anchor.

Usage:
    python3 tests/verify_anchor.py                      # spawn local server
    python3 tests/verify_anchor.py --base-url http://127.0.0.1:8080   # compose

The anchor (from the task statement):
    W0 = [[1000, 0], [0, 0]]  for both current and reference
    chosen   = position (h=[1,2], token=0) + zero-mask padding (h=[9,9], token=1)
    rejected = position (h=[0,2], token=1)
    beta = lr = 1, two consecutive steps
    Expect after step 2: loss = 0.213825, W[0,1] = 0.839125  (tol 1e-5)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dpo_client import DPOClient, DPOHTTPError, spawn_server, stop_server  # noqa: E402

ANCHOR_W = [[1000.0, 0.0], [0.0, 0.0]]

CHOSEN = {
    "h": [[1.0, 2.0], [9.0, 9.0]],
    "token_ids": [0, 1],
    "mask": [1, 0],  # second position is the attached zero-mask padding
}
REJECTED = {"h": [[0.0, 2.0]], "token_ids": [1], "mask": [1]}
PAIR = {"pair_id": 0, "chosen": CHOSEN, "rejected": REJECTED}

TARGET_LOSS = 0.213825
TARGET_W01 = 0.839125
TOL = 1e-5


def run(base_url: str | None) -> int:
    proc = None
    log_path = None
    if base_url:
        client = DPOClient(base_url)
        client.health()
        print(f"[info] using external server {base_url}")
    else:
        proc, client, log_path = spawn_server()
        print(f"[info] spawned local server, log: {log_path}")

    failures: list[str] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
        if not cond:
            failures.append(name)

    try:
        # 1) initialize V=2, D=2 bias-free current + reference weights
        r = client.put_weights(ANCHOR_W)
        check("PUT /weights sets V=2 D=2", r.get("V") == 2 and r.get("D") == 2, str(r))
        w = client.get_current_weights()
        check("initial W matches [[1000,0],[0,0]]", w == ANCHOR_W, str(w))

        for step_no in (1, 2):
            opened = client.open_step([0], beta=1.0, lr=1.0)
            sid = opened["step_id"]
            check(f"step{step_no}: open returns declared set",
                  opened["pair_ids"] == [0] and opened["missing_pair_ids"] == [0], str(opened))

            ing = client.send_pairs(sid, [PAIR])
            check(f"step{step_no}: micro-batch accepted (accepted=1)",
                  ing.get("accepted") == 1 and ing.get("merged_pairs") == 1, str(ing))

            ev = client.evaluate(sid)
            loss = ev["loss"]
            print(f"  step{step_no} evaluate loss = {loss:.10f}")

            comm = client.commit(sid)
            print(f"  step{step_no} commit   loss = {comm['loss']:.10f} "
                  f"grad_norm={comm['grad_norm']:.6f}")

            w = client.get_current_weights()
            w01 = w[0][1]
            print(f"  step{step_no} W = {w}")

            if step_no == 1:
                check("step1 loss ~ ln2 = 0.693147", abs(loss - 0.6931471805599453) < 1e-9,
                      f"loss={loss}")
                check("step1 W[0,1] = 0.5", abs(w01 - 0.5) < 1e-12, f"W[0,1]={w01}")
            else:
                check(f"step2 loss {loss:.6f} ~ {TARGET_LOSS} (tol {TOL})",
                      abs(loss - TARGET_LOSS) <= TOL, f"loss={loss}")
                check(f"step2 W[0,1] {w01:.6f} ~ {TARGET_W01} (tol {TOL})",
                      abs(w01 - TARGET_W01) <= TOL, f"W[0,1]={w01}")
                check("step2 loss matches precise 0.2138249429", abs(loss - 0.2138249429) < 1e-6)
                check("step2 W[0,1] matches precise 0.8391249675", abs(w01 - 0.8391249675) < 1e-6)

        # reference must still be the original matrix (no in-between sync)
        ref = client.request("GET", "/api/v1/weights/reference")["weights"]
        check("reference frozen at initial [[1000,0],[0,0]] across two steps",
              ref == ANCHOR_W, str(ref))

        # idle sync now works
        sync = client.sync_reference()
        check("idle reference sync ok", sync.get("synced") is True, str(sync))

    except DPOHTTPError as e:
        check("no HTTP error during anchor flow", False, str(e))
        if log_path and log_path.exists():
            print(log_path.read_text(errors="replace")[-4000:], file=sys.stderr)
    finally:
        if proc is not None:
            stop_server(proc)

    print("\n" + ("ANCHOR HTTP VERIFICATION PASSED" if not failures else
                  f"ANCHOR VERIFICATION FAILED: {failures}"))
    return 0 if not failures else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=None, help="external server base URL (default: spawn local)")
    args = ap.parse_args()
    return run(args.base_url)


if __name__ == "__main__":
    sys.exit(main())
