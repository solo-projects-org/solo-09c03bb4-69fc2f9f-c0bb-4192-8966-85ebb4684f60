#!/usr/bin/env python3
"""HTTP-level contract, state-machine and invariance verification.

Covers:
  * in-step reference sync / weight mutation rejected and state preserved;
  * commit with missing pairs rejected; conflict vs identical retransmission;
  * malformed / undeclared input rejected;
  * split / reorder / retransmit / zero-mask add-or-remove invariance over HTTP;
  * DPC1 binary micro-batches (float64 and float32);
  * concurrent multi-machine style ingestion with duplicate delivery;
  * standalone /api/v1/evaluate agrees with step evaluation.

Usage:
    python3 tests/verify_lifecycle.py                 # spawn local server
    python3 tests/verify_lifecycle.py --base-url URL
"""

from __future__ import annotations

import argparse
import copy
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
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


def make_dataset(v: int, d: int, n: int, rng: np.random.Generator,
                 len_range=(4, 12)) -> list[dict]:
    pairs = []
    for pid in range(n):
        tc_len = int(rng.integers(*len_range))
        rr_len = int(rng.integers(*len_range))

        def reply(t: int) -> dict:
            return {
                "h": rng.normal(0, 1, size=(t, d)).tolist(),
                "token_ids": rng.integers(0, v, size=t).tolist(),
                "mask": [1] * t,
            }

        pairs.append({"pair_id": pid, "chosen": reply(tc_len), "rejected": reply(rr_len)})
    return pairs


def add_padding(pairs: list[dict], d: int, v: int) -> list[dict]:
    out = copy.deepcopy(pairs)
    for p in out:
        p["chosen"]["h"] += [[9.0] * d, [-9.0] * d]
        p["chosen"]["token_ids"] += [1, 0]
        p["chosen"]["mask"] += [0, 0]
        p["rejected"]["h"] += [[4.0] * d]
        p["rejected"]["token_ids"] += [v - 1]
        p["rejected"]["mask"] += [0]
    return out


def binary_for(pairs: list[dict], dtype: str = "<f8") -> bytes:
    enc_pairs = []
    for p in pairs:
        def to_reply(r: dict) -> Reply:
            return Reply(h=np.asarray(r["h"], dtype=np.float64),
                         tokens=np.asarray(r["token_ids"], dtype=np.int64),
                         mask=np.asarray(r["mask"], dtype=np.uint8))
        enc_pairs.append({"pair_id": p["pair_id"], "chosen": to_reply(p["chosen"]),
                          "rejected": to_reply(p["rejected"])})
    return encode_batch(enc_pairs, dtype=dtype)


def run_step(client: DPOClient, w0: np.ndarray, pairs: list[dict], *,
             beta: float = 0.7, lr: float = 0.02, plan: str = "all",
             dtype: str = "<f8", concurrency: int = 0) -> tuple[np.ndarray, float]:
    """Reset weights to w0 (current+ref), run one step per plan, return W and loss."""
    client.put_weights(w0.tolist())
    ids = [p["pair_id"] for p in pairs]
    sid = client.open_step(ids, beta=beta, lr=lr)["step_id"]

    if concurrency:
        # Send each pair (possibly with duplicates) from a thread pool.
        jobs: list[dict] = []
        for p in pairs:
            jobs.append(p)
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [ex.submit(client.send_pairs, sid, [p]) for p in jobs]
            for f in futs:
                f.result()
    elif plan == "all":
        client.send_pairs(sid, pairs)
    elif plan == "split":
        for i in range(0, len(pairs), 4):
            client.send_pairs(sid, pairs[i:i + 4])
    elif plan == "shuffle_split":
        seq = list(pairs)
        np.random.default_rng(123).shuffle(seq)
        for i in range(0, len(seq), 4):
            client.send_pairs(sid, seq[i:i + 4])
    elif plan == "retrans":
        for i in range(0, len(pairs), 4):
            batch = list(pairs[i:i + 4])
            client.send_pairs(sid, batch + [batch[0]])  # identical retransmit
    elif plan in ("binary_split", "binary_all_f32", "binary_all_f64"):
        dt = "<f4" if plan == "binary_all_f32" else "<f8"
        if plan == "binary_split":
            for i in range(0, len(pairs), 4):
                client.send_binary(sid, binary_for(pairs[i:i + 4], dt))
        else:
            client.send_binary(sid, binary_for(pairs, dt))
    elif plan == "masked":
        client.send_pairs(sid, add_padding(pairs, w0.shape[1], w0.shape[0]))
    else:
        raise ValueError(plan)

    ev = client.evaluate(sid)
    comm = client.commit(sid)
    w = np.asarray(client.get_current_weights(), dtype=np.float64)
    assert comm["status"] == "committed"
    return w, float(ev["loss"])


def lifecycle_negatives(client: DPOClient) -> None:
    print("\n-- state-machine negatives --")
    w = np.array([[1.0, 0.2], [0.3, 0.9], [0.1, -0.4]])  # V=3,D=2
    client.put_weights(w.tolist())
    p0 = {"pair_id": 0,
          "chosen": {"h": [[0.5, 1.0]], "token_ids": [0], "mask": [1]},
          "rejected": {"h": [[-0.5, 0.2]], "token_ids": [1], "mask": [1]}}
    p1 = {"pair_id": 1,
          "chosen": {"h": [[0.1, -0.7], [0.2, 0.3]], "token_ids": [2, 0], "mask": [1, 1]},
          "rejected": {"h": [[0.9, 0.1]], "token_ids": [2], "mask": [1]}}

    sid = client.open_step([0, 1], beta=0.5, lr=0.01)["step_id"]

    try:
        client.sync_reference()
        check("sync during open -> 409", False)
    except DPOHTTPError as e:
        check("sync during open -> 409 step_open", e.status == 409 and e.payload["error"] == "step_open",
              str(e))
    ref = np.asarray(client.request("GET", "/api/v1/weights/reference")["weights"])
    check("reference unchanged after rejected sync", np.array_equal(ref, w))

    try:
        client.put_weights([[9.0, 9.0], [9.0, 9.0], [9.0, 9.0]])
        check("weight PUT during open -> 409", False)
    except DPOHTTPError as e:
        check("weight PUT during open -> 409 step_open",
              e.status == 409 and e.payload["error"] == "step_open", str(e))

    client.send_pairs(sid, [p0])
    try:
        client.commit(sid)
        check("commit missing pair -> 409", False)
    except DPOHTTPError as e:
        check("commit missing pair -> 409 missing_pairs",
              e.status == 409 and e.payload["error"] == "missing_pairs", str(e))
    st = client.get_step(sid)
    check("step remains open with missing [1]", st["status"] == "open" and st["missing_pair_ids"] == [1],
          str(st["missing_pair_ids"]))

    # identical retransmit inside one batch: 0 accepted, 2 duplicates
    info = client.send_pairs(sid, [p0, p0])
    check("identical retransmit dedup (accepted=0 dup=2)",
          info["accepted"] == 0 and info["duplicates"] == 2 and info["merged_pairs"] == 1, str(info))

    # conflicting content for pair 0 together with pair 1 -> whole batch rejected
    p0_conflict = copy.deepcopy(p0)
    p0_conflict["chosen"]["h"][0][1] = 1.1
    try:
        client.send_pairs(sid, [p0_conflict, p1])
        check("conflicting retransmit -> 409", False)
    except DPOHTTPError as e:
        check("conflicting retransmit -> 409 conflict",
              e.status == 409 and e.payload["error"] == "conflict", str(e))
    st = client.get_step(sid)
    check("pair1 still absent after conflict batch", st["received_pair_ids"] == [0],
          str(st["received_pair_ids"]))

    # malformed: hidden dim mismatch
    try:
        client.send_pairs(sid, [{"pair_id": 1,
                                 "chosen": {"h": [[0.1]], "token_ids": [0], "mask": [1]},
                                 "rejected": p1["rejected"]}])
        check("dim mismatch -> 400", False)
    except DPOHTTPError as e:
        check("dim mismatch -> 400 invalid_input", e.status == 400, str(e))

    # OOV token
    try:
        bad = copy.deepcopy(p1)
        bad["rejected"]["token_ids"] = [9]
        client.send_pairs(sid, [bad])
        check("OOV token -> 400", False)
    except DPOHTTPError as e:
        check("OOV token -> 400", e.status == 400, str(e))

    # undeclared pair
    try:
        client.send_pairs(sid, [{"pair_id": 99, "chosen": p1["chosen"], "rejected": p1["rejected"]}])
        check("undeclared pair -> 400", False)
    except DPOHTTPError as e:
        check("undeclared pair -> 400", e.status == 400, str(e))

    # complete and commit
    info = client.send_pairs(sid, [p1])
    check("pair1 accepted after rejections", info["accepted"] == 1, str(info))
    comm = client.commit(sid)
    check("commit completes n=2", comm["n"] == 2 and comm["status"] == "committed", str(comm))

    # sync allowed when idle
    check("sync when idle 200", client.sync_reference()["synced"] is True)

    # abort flow
    sid2 = client.open_step([0], beta=1, lr=1)["step_id"]
    ab = client.abort(sid2)
    check("abort -> aborted", ab["status"] == "aborted", str(ab))
    try:
        client.request("POST", f"/api/v1/steps/{sid2}/commit")
        check("commit aborted step -> 404", False)
    except DPOHTTPError as e:
        check("commit aborted step -> 404", e.status == 404, str(e))

    # parameter validation now runs while idle (no open step to short-circuit)
    try:
        client.request("POST", "/api/v1/steps", {"pair_ids": [], "beta": 1, "lr": 1})
        check("empty pair set open -> 400", False)
    except DPOHTTPError as e:
        check("empty pair set open -> 400", e.status == 400 and e.payload["error"] == "invalid_input", str(e))
    try:
        client.request("POST", "/api/v1/steps", {"pair_ids": [0], "beta": -1, "lr": 1})
        check("negative beta -> 400", False)
    except DPOHTTPError as e:
        check("negative beta -> 400", e.status == 400 and e.payload["error"] == "invalid_input", str(e))
    try:
        client.request("POST", "/api/v1/steps", {"pair_ids": [0], "beta": 1})
        check("missing lr -> 400", False)
    except DPOHTTPError as e:
        check("missing lr -> 400", e.status == 400, str(e))
    try:
        client.request("POST", "/api/v1/steps", {"pair_ids": [0, 0], "beta": 1, "lr": 1})
        check("duplicate pair ids -> 400", False)
    except DPOHTTPError as e:
        check("duplicate pair ids -> 400", e.status == 400, str(e))


def invariance_and_binary(client: DPOClient) -> None:
    print("\n-- invariance / binary / evaluate --")
    rng = np.random.default_rng(2024)
    v, d, n = 32, 8, 24
    w0 = rng.normal(0, 0.3, size=(v, d))
    pairs = make_dataset(v, d, n, rng)

    w_all, loss_all = run_step(client, w0, pairs, plan="all")
    w_split, loss_split = run_step(client, w0, pairs, plan="split")
    w_shuf, loss_shuf = run_step(client, w0, pairs, plan="shuffle_split")
    w_mask, loss_mask = run_step(client, w0, pairs, plan="masked")
    w_retr, loss_retr = run_step(client, w0, pairs, plan="retrans")
    w_bin64, loss_bin64 = run_step(client, w0, pairs, plan="binary_all_f64")
    w_binsplit, loss_binsplit = run_step(client, w0, pairs, plan="binary_split")
    w_bin32, loss_bin32 = run_step(client, w0, pairs, plan="binary_all_f32")

    check("split == all (W, tol 1e-12)", np.allclose(w_all, w_split, atol=1e-12, rtol=1e-12),
          f"maxdiff={np.max(np.abs(w_all - w_split)):.2e}")
    check("shuffle == all (W, tol 1e-10)", np.allclose(w_all, w_shuf, atol=1e-10, rtol=1e-10),
          f"maxdiff={np.max(np.abs(w_all - w_shuf)):.2e}")
    check("zero-mask add/remove == all (W, exact-ish 1e-12)",
          np.allclose(w_all, w_mask, atol=1e-12, rtol=1e-12),
          f"maxdiff={np.max(np.abs(w_all - w_mask)):.2e}")
    check("retransmit single-count == split (W, 1e-12)",
          np.allclose(w_split, w_retr, atol=1e-12, rtol=1e-12),
          f"maxdiff={np.max(np.abs(w_split - w_retr)):.2e}")
    check("binary float64 == JSON all (W, 1e-12)",
          np.allclose(w_all, w_bin64, atol=1e-12, rtol=1e-12),
          f"maxdiff={np.max(np.abs(w_all - w_bin64)):.2e}")
    check("binary split == binary all (W, 1e-12)",
          np.allclose(w_bin64, w_binsplit, atol=1e-12, rtol=1e-12),
          f"maxdiff={np.max(np.abs(w_bin64 - w_binsplit)):.2e}")
    check("binary float32 close to float64 (W, 1e-5)",
          np.allclose(w_all, w_bin32, atol=1e-5, rtol=1e-5),
          f"maxdiff={np.max(np.abs(w_all - w_bin32)):.2e}")
    check("losses consistent across plans (1e-10)",
          max(abs(loss_all - x) for x in (loss_split, loss_shuf, loss_mask, loss_retr,
                                          loss_bin64, loss_binsplit)) < 1e-10,
          f"losses={loss_all:.10f} {loss_split:.10f} {loss_mask:.10f} {loss_bin64:.10f}")

    # standalone evaluate vs step evaluate on the same data/weights
    client.put_weights(w0.tolist())
    ev_standalone = client.evaluate_pairs(pairs[:4], beta=0.7)
    sid = client.open_step([p["pair_id"] for p in pairs[:4]], beta=0.7, lr=0.02)["step_id"]
    client.send_pairs(sid, pairs[:4])
    ev_step = client.evaluate(sid)
    check("standalone evaluate loss == step evaluate loss",
          abs(ev_standalone["loss"] - ev_step["loss"]) < 1e-12,
          f"{ev_standalone['loss']} vs {ev_step['loss']}")
    client.abort(sid)

    # binary anchor reproduces the numeric oracle
    anchor_w = np.array([[1000.0, 0.0], [0.0, 0.0]])
    anchor_pair = [{
        "pair_id": 0,
        "chosen": {"h": [[1.0, 2.0], [9.0, 9.0]], "token_ids": [0, 1], "mask": [1, 0]},
        "rejected": {"h": [[0.0, 2.0]], "token_ids": [1], "mask": [1]},
    }]
    client.put_weights(anchor_w.tolist())
    sid = client.open_step([0], beta=1.0, lr=1.0)["step_id"]
    client.send_binary(sid, binary_for(anchor_pair, "<f8"))
    ev = client.evaluate(sid)
    client.commit(sid)
    w1 = np.asarray(client.get_current_weights())
    sid = client.open_step([0], beta=1.0, lr=1.0)["step_id"]
    client.send_binary(sid, binary_for(anchor_pair, "<f8"))
    ev2 = client.evaluate(sid)
    client.commit(sid)
    w2 = np.asarray(client.get_current_weights())
    check("binary anchor step2 loss 0.213825", abs(ev2["loss"] - 0.213825) <= 1e-5, str(ev2["loss"]))
    check("binary anchor W[0,1] 0.839125", abs(w2[0, 1] - 0.839125) <= 1e-5, str(w2[0, 1]))
    check("binary anchor step1 W[0,1] 0.5", abs(w1[0, 1] - 0.5) < 1e-12, str(w1[0, 1]))


def concurrency_test(client: DPOClient) -> None:
    print("\n-- concurrent multi-machine ingestion --")
    rng = np.random.default_rng(99)
    v, d, n = 16, 8, 64
    w0 = rng.normal(0, 0.3, size=(v, d))
    pairs = make_dataset(v, d, n, rng, len_range=(4, 10))

    client.put_weights(w0.tolist())
    sid = client.open_step(list(range(n)), beta=0.6, lr=0.02)["step_id"]

    # 16 chunk workers + 2 duplicate sends = 18 parties, all in one pool.
    barrier = threading.Barrier(18)

    def worker(chunk: list[dict]) -> dict:
        barrier.wait()
        return client.send_pairs(sid, chunk)

    chunks = [pairs[i:i + 4] for i in range(0, n, 4)]
    with ThreadPoolExecutor(max_workers=18) as ex:
        futs = [ex.submit(worker, c) for c in chunks]
        # two concurrent identical sends of pair 0 (in addition to chunk 0)
        f_dup1 = ex.submit(lambda: (barrier.wait(), client.send_pairs(sid, [pairs[0]]))[1])
        f_dup2 = ex.submit(lambda: (barrier.wait(), client.send_pairs(sid, [pairs[0]]))[1])
        responses = [f.result() for f in futs] + [f_dup1.result(), f_dup2.result()]

    st = client.get_step(sid)
    check("all 64 pairs received despite concurrency+duplicate",
          st["received_count"] == 64 and st["missing_pair_ids"] == [], str(st.get("received_count")))
    dup_total = sum(r.get("duplicates", 0) for r in responses)
    check("duplicate delivery counted as duplicates (>=1)", dup_total >= 1, f"dup_total={dup_total}")
    comm = client.commit(sid)
    check("concurrent commit n=64", comm["n"] == 64, str(comm))
    w_conc = np.asarray(client.get_current_weights())

    # sequential reference run from the same initial weights/data
    w_seq, _ = run_step(client, w0, pairs, beta=0.6, lr=0.02, plan="all")
    check("concurrent W matches sequential (fp order tol 1e-9)",
          np.allclose(w_seq, w_conc, atol=1e-9, rtol=1e-9),
          f"maxdiff={np.max(np.abs(w_seq - w_conc)):.2e}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=None)
    args = ap.parse_args()

    proc = None
    if args.base_url:
        client = DPOClient(args.base_url)
        client.health()
        print(f"[info] external server {args.base_url}")
    else:
        proc, client, log_path = spawn_server()
        print(f"[info] spawned server log {log_path}")

    try:
        lifecycle_negatives(client)
        invariance_and_binary(client)
        concurrency_test(client)
    except Exception:
        import traceback
        traceback.print_exc()
        FAILURES.append("exception in test run")
    finally:
        if proc is not None:
            stop_server(proc)

    print(f"\n{CHECKS} checks, {len(FAILURES)} failures")
    if FAILURES:
        print("FAILED:", FAILURES)
        return 1
    print("LIFECYCLE / INVARIANCE HTTP VERIFICATION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
