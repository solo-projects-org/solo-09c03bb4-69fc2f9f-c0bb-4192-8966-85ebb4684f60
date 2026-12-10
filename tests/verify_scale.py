#!/usr/bin/env python3
"""Scale / memory / numerical cross-check for the DPO coordinator.

Scenario from the task: V x D = 4096 x 64 weights; 512 preference pairs,
each reply length 512; the service must absorb this under a 128 MiB memory
limit.  Hidden vectors for the whole pass are exactly 512*2*512*64*4 bytes =
128 MiB in float32, so the server MUST stream micro-batches and accumulate
gradients instead of retaining payloads.

The script:
  * streams DPC1 float32 micro-batches (default 8 pairs/request);
  * samples the server's VmRSS / ru_maxrss via GET /debug/rss;
  * commits and asserts the peak stays under the 128 MiB budget;
  * independently accumulates the expected float64/float32-canonical gradient
    in the client and compares the committed W (end-to-end numerical check).

Usage:
    python3 tests/verify_scale.py                 # spawn local server, full
    python3 tests/verify_scale.py --quick         # small smoke (32 pairs)
    python3 tests/verify_scale.py --base-url http://127.0.0.1:8080
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dpo_client import DPOClient, spawn_server, stop_server  # noqa: E402
from dpo_coordinator.binary import encode_batch  # noqa: E402
from dpo_coordinator.math_core import PairData, Reply, pair_loss_and_grad  # noqa: E402

LIMIT_MIB = 128
MIB = 1024 * 1024


def build_chunk(rng: np.random.Generator, ids: list[int], v: int, d: int, length: int):
    """Build one micro-batch of pairs as Reply objects (float32 on the wire)."""
    enc = []
    pairs_for_ref = []
    for pid in ids:
        def make_reply(t: int) -> Reply:
            h64 = rng.normal(0.0, 1.0, size=(t, d))
            h32 = h64.astype(np.float32)          # exactly what the wire carries
            tokens = rng.integers(0, v, size=t).astype(np.int64)
            mask = np.ones(t, dtype=np.uint8)
            return Reply(h=h32, tokens=tokens, mask=mask)

        chosen = make_reply(length)
        rejected = make_reply(length)
        enc.append({"pair_id": pid, "chosen": chosen, "rejected": rejected})
        pairs_for_ref.append(
            PairData(pair_id=pid, key=pid, chosen=chosen, rejected=rejected, fingerprint=b"")
        )
    return enc, pairs_for_ref


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--pairs", type=int, default=512)
    ap.add_argument("--length", type=int, default=512)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-check-gradient", action="store_true")
    args = ap.parse_args()

    if args.quick:
        args.pairs, args.length, args.dim, args.vocab, args.batch = 32, 64, 32, 256, 4

    v, d, n, tlen, bsz = args.vocab, args.dim, args.pairs, args.length, args.batch
    print(f"[scale] V={v} D={d} pairs={n} length={tlen} batch={bsz} "
          f"beta={args.beta} lr={args.lr}")
    hidden_bytes = n * 2 * tlen * d * 4
    print(f"[scale] raw float32 hidden payload total = {hidden_bytes / MIB:.1f} MiB "
          f"(memory limit {LIMIT_MIB} MiB)")

    proc = None
    if args.base_url:
        client = DPOClient(args.base_url, timeout=3600)
        client.health()
        print(f"[info] external server {args.base_url}")
    else:
        proc, client, log_path = spawn_server()
        print(f"[info] spawned server log {log_path}")

    failures: list[str] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
        if not cond:
            failures.append(name)

    try:
        # Deterministic initial weights: small random, same for current + ref.
        rng_w = np.random.default_rng(12345)
        w0 = rng_w.normal(0.0, 0.02, size=(v, d)).astype(np.float64)
        client.put_weights(w0.tolist())
        st = client.state()
        check("weights installed at scale shape", st["V"] == v and st["D"] == d, str(st))

        pair_ids = list(range(n))
        sid = client.open_step(pair_ids, beta=args.beta, lr=args.lr)["step_id"]

        rng = np.random.default_rng(20261210)
        grad_expected = np.zeros((v, d), dtype=np.float64)
        loss_expected_sum = 0.0
        peak_maxrss_kb = 0
        peak_rss_kb = 0
        t0 = time.time()
        for start in range(0, n, bsz):
            ids = pair_ids[start:start + bsz]
            enc, ref_pairs = build_chunk(rng, ids, v, d, tlen)
            wire = encode_batch(enc, dtype="<f4")
            t_send = time.time()
            info = client.send_binary(sid, wire)
            dt_send = time.time() - t_send
            if info.get("accepted") != len(ids):
                raise RuntimeError(f"batch {start}: accepted={info.get('accepted')} ids={len(ids)}")

            # Independent reference accumulation using the exact wire values.
            if not args.no_check_gradient:
                for pd_pair in ref_pairs:
                    res = pair_loss_and_grad(w0, w0, pd_pair, args.beta)
                    grad_expected += res.gradient
                    loss_expected_sum += res.loss

            rss = client.rss()
            peak_maxrss_kb = max(peak_maxrss_kb, int(rss["maxrss_kb"]))
            peak_rss_kb = max(peak_rss_kb, int(rss["rss_kb"]))
            done = min(start + bsz, n)
            if (start // bsz) % 8 == 0 or done == n:
                print(f"  batch {done:4d}/{n}  wire={len(wire) / MIB:6.2f}MiB "
                      f"req={dt_send:6.2f}s  server_rss={rss['rss_kb'] / 1024:6.1f}MiB "
                      f"peak_maxrss={peak_maxrss_kb / 1024:6.1f}MiB  elapsed={time.time() - t0:7.1f}s")

        elapsed = time.time() - t0
        print(f"[scale] ingestion+compute done in {elapsed:.1f}s; "
              f"server peak VmRSS={peak_rss_kb / 1024:.1f} MiB, ru_maxrss={peak_maxrss_kb / 1024:.1f} MiB")

        ev = client.evaluate(sid)
        comm = client.commit(sid)
        check("commit at scale ok", comm["status"] == "committed" and comm["n"] == n, str(comm))
        check("server peak RSS under 128 MiB (ru_maxrss)",
              peak_maxrss_kb <= LIMIT_MIB * 1024,
              f"peak_maxrss={peak_maxrss_kb / 1024:.2f} MiB")
        check("server current RSS sampled under 128 MiB",
              peak_rss_kb <= LIMIT_MIB * 1024,
              f"peak_rss={peak_rss_kb / 1024:.2f} MiB")
        print(f"[scale] commit loss={comm['loss']:.8f} grad_norm(mean)={comm['grad_norm']:.6e} "
              f"eval_loss={ev['loss']:.8f}")

        w_server = np.asarray(client.get_current_weights(), dtype=np.float64)
        w_expected = w0 - args.lr * (grad_expected / n)
        max_diff = float(np.max(np.abs(w_server - w_expected))) if not args.no_check_gradient else 0.0
        print(f"[scale] W comparison max abs diff = {max_diff:.3e}")
        if not args.no_check_gradient:
            tol = 1e-6 if args.lr <= 1e-3 else 1e-5
            check("server W matches independent streamed gradient accumulation",
                  np.allclose(w_server, w_expected, atol=tol, rtol=1e-9),
                  f"max_diff={max_diff:.3e} tol={tol}")
            check("commit loss matches independent mean loss",
                  abs(comm["loss"] - loss_expected_sum / n) < 1e-9,
                  f"{comm['loss']} vs {loss_expected_sum / n}")

        # State endpoint still coherent.
        st = client.state()
        check("state idle after commit", st["phase"] == "idle" and st["current_step"] is None)

    except Exception:
        import traceback
        traceback.print_exc()
        failures.append("exception")
    finally:
        if proc is not None:
            stop_server(proc)

    print("\n" + ("SCALE VERIFICATION PASSED" if not failures else f"SCALE FAILED: {failures}"))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
