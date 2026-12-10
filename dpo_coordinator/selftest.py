"""In-process self-test for the DPO coordinator.

Run:  python -m dpo_coordinator.selftest

Covers:
  * the exact task anchor (two steps, loss 0.213825 / W[0,1] 0.839125);
  * finite-difference verification of the chunked analytic gradient;
  * state-machine rejection rules and preservation of state;
  * split / reorder / retransmit / zero-mask invariance.
"""

from __future__ import annotations

import sys

import numpy as np

from . import math_core as mc
from .math_core import PairData, Reply, pair_loss_and_grad
from .store import ConflictError, Coordinator, StateError, ValidationError

ANCHOR_W = [[1000.0, 0.0], [0.0, 0.0]]

ANCHOR_PAIR = {
    "pair_id": 0,
    # chosen: valid position h=[1,2], token 0 ; plus a zero-mask padding
    # position h=[9,9], token 1 that must be ignored.
    "chosen": {"h": [[1.0, 2.0], [9.0, 9.0]], "token_ids": [0, 1], "mask": [1, 0]},
    # rejected: h=[0,2], token 1.
    "rejected": {"h": [[0.0, 2.0]], "token_ids": [1], "mask": [1]},
}


def _check(name: str, cond: bool, detail: str = "") -> bool:
    mark = "PASS" if cond else "FAIL"
    print(f"[{mark}] {name}" + (f" -- {detail}" if detail and not cond else ""))
    return cond


def large_offset_test() -> bool:
    """Large common weight offset + tiny lr must not lose the DPO delta.

    W0 = W_ref = [[1e18,10],[1e18,0]]; chosen [[1,2],0] plus zero-mask
    padding ([9,9],1); rejected ([0,2],1); beta=1, lr=1e-7.  One committed
    step must leave a post-step delta of exactly 4e-7.
    """
    print("\n== large common offset / tiny step ==")
    coord = Coordinator()
    coord.set_weights_payload({"weights": [[1e18, 10.0], [1e18, 0.0]]})
    pair = {"pair_id": 0,
            "chosen": {"h": [[1.0, 2.0], [9.0, 9.0]], "token_ids": [0, 1], "mask": [1, 0]},
            "rejected": {"h": [[0.0, 2.0]], "token_ids": [1], "mask": [1]}}
    sid = coord.open_step({"pair_ids": [0], "beta": 1.0, "lr": 1e-7})["step_id"]
    coord.ingest_json_batch(sid, {"pairs": [pair]})
    before = coord.evaluate_step(sid)["pairs"][0]["delta"]
    coord.commit_step(sid)
    after = coord.evaluate_pairs({"beta": 1.0, "pairs": [pair]})["pairs"][0]["delta"]
    ok = True
    ok &= _check("pre-step delta == 0 at 1e18 offset", abs(before) <= 1e-12, f"delta={before!r}")
    ok &= _check("post-step delta == 4e-7 (tol 1e-12)", abs(after - 4e-7) <= 1e-12, f"delta={after!r}")
    ok &= _check("W[0,1] micro-step visible", abs(coord.w_cur[0, 1] - 10.0000001) <= 1e-12,
                 repr(coord.w_cur[0, 1]))
    return ok


def dedup_padding_empty_test() -> bool:
    """Retransmit identity is over valid bits only; empty replies are one form."""
    print("\n== retransmission identity (padding / empty replies) ==")
    coord = Coordinator()
    coord.set_weights_payload({"weights": [[1.0, 0.2], [0.3, 0.9], [0.1, -0.4]]})
    p0 = {"pair_id": 0,
          "chosen": {"h": [[0.5, 1.0], [9.0, 9.0]], "token_ids": [0, 1], "mask": [1, 0]},
          "rejected": {"h": [[-0.5, 0.2]], "token_ids": [1], "mask": [1]}}
    empty = {"pair_id": 1,
             "chosen": {"h": [], "token_ids": [], "mask": []},
             "rejected": {"positions": []}}
    sid = coord.open_step({"pair_ids": [0, 1], "beta": 1.0, "lr": 0.01})["step_id"]
    ok = _check("initial batch accepted=2",
                coord.ingest_json_batch(sid, {"pairs": [p0, empty]})["accepted"] == 2)

    padded = {"pair_id": 0,
              "chosen": {"h": [[0.5, 1.0], [9.0, 9.0], [4.0, 4.0]],
                         "token_ids": [0, 1, 2], "mask": [1, 0, 0]},
              "rejected": {"h": [[-0.5, 0.2], [2.0, 2.0]], "token_ids": [1, 0],
                           "mask": [1, 0]}}
    info = coord.ingest_json_batch(sid, {"pairs": [padded]})
    ok &= _check("padding-only retransmit is a duplicate",
                 info["accepted"] == 0 and info["duplicates"] == 1, str(info))

    # The same pair with a changed *valid* token is a conflict.
    changed = {"pair_id": 0,
               "chosen": {"h": [[0.5, 1.0]], "token_ids": [2], "mask": [1]},
               "rejected": p0["rejected"]}
    try:
        coord.ingest_json_batch(sid, {"pairs": [changed]})
        ok &= _check("valid-bit change rejected as conflict", False)
    except ConflictError as e:
        ok &= _check("valid-bit change rejected as conflict", e.code == "conflict", e.code)

    # Empty reply in its various framings is a duplicate of the first one.
    for variant in ({"h": [], "token_ids": []},
                    {"h": [], "token_ids": [], "mask": []},
                    []):
        info = coord.ingest_json_batch(sid, {"pairs": [{"pair_id": 1,
                                                        "chosen": variant,
                                                        "rejected": variant}]})
        ok &= _check("empty reply cross-framing duplicate",
                     info["accepted"] == 0 and info["duplicates"] == 1, str(info))
    ev = coord.evaluate_step(sid, {"pair_ids": [1]})
    ok &= _check("empty pair evaluates to beta*ln2",
                 abs(ev["loss"] - 1.0 * float(np.log(2))) < 1e-12, str(ev["loss"]))
    coord.abort_step(sid)
    return ok


def numeric_guard_test() -> bool:
    """Non-finite weights / pair results / commits are rejected, state intact."""
    print("\n== non-finite guards ==")
    from .store import ValidationError

    ok = True
    coord = Coordinator()
    try:
        coord.set_weights_payload({"weights": [[float("nan"), 0.0], [0.0, 1.0]]})
        ok &= _check("NaN weights rejected", False)
    except ValidationError:
        ok &= _check("NaN weights rejected", True)

    coord.set_weights_payload({"weights": [[1.0, 0.0], [-1.0, 0.0]]})
    sid = coord.open_step({"pair_ids": [0], "beta": 1.0, "lr": 1.0})["step_id"]
    huge = {"pair_id": 0,
            "chosen": {"h": [[1e308, 0.0]], "token_ids": [0], "mask": [1]},
            "rejected": {"h": [[0.0, 0.0]], "token_ids": [1], "mask": [1]}}
    try:
        coord.ingest_json_batch(sid, {"pairs": [huge]})
        ok &= _check("overflowing logits rejected", False)
    except ValidationError:
        ok &= _check("overflowing logits rejected", True)
    ok &= _check("step untouched after overflow reject",
                 coord.step is not None and len(coord.step["received"]) == 0)

    good = {"pair_id": 0,
            "chosen": {"h": [[0.1, 0.2]], "token_ids": [0], "mask": [1]},
            "rejected": {"h": [[0.3, 0.1]], "token_ids": [1], "mask": [1]}}
    coord.ingest_json_batch(sid, {"pairs": [good]})
    before = coord.w_cur.copy()
    coord.step["grad_sum"][:] = np.inf
    try:
        coord.commit_step(sid)
        ok &= _check("non-finite commit rejected", False)
    except ValidationError as e:
        ok &= _check("non-finite commit rejected 4xx", e.status == 400, str(e))
    ok &= _check("weights untouched after rejected commit", np.array_equal(coord.w_cur, before))
    ok &= _check("step still open after rejected commit", coord.phase == "open")
    coord.abort_step(sid)
    return ok


def anchor_test() -> bool:
    print("\n== anchor numeric case ==")
    coord = Coordinator()
    coord.set_weights_payload({"weights": ANCHOR_W})
    ok = True
    expected_loss_step2 = 0.213825
    expected_w01 = 0.839125
    for step_no in (1, 2):
        opened = coord.open_step({"pair_ids": [0], "beta": 1.0, "lr": 1.0})
        sid = opened["step_id"]
        ing = coord.ingest_json_batch(sid, {"pairs": [ANCHOR_PAIR]})
        ok &= _check(f"step{step_no} ingest accepted=1", ing["accepted"] == 1, str(ing))
        ev = coord.evaluate_step(sid, {})
        loss = ev["loss"]
        comm = coord.commit_step(sid)
        w01 = coord.w_cur[0, 1]
        print(f"  step{step_no}: eval_loss={loss:.10f} commit_loss={comm['loss']:.10f} W[0,1]={w01:.10f}")
        if step_no == 2:
            ok &= _check("step2 loss ~ 0.213825 (tol 1e-5)",
                         abs(loss - expected_loss_step2) <= 1e-5, f"loss={loss}")
            ok &= _check("step2 W[0,1] ~ 0.839125 (tol 1e-5)",
                         abs(w01 - expected_w01) <= 1e-5, f"W[0,1]={w01}")
            ok &= _check("step2 loss high-precision ~0.213824943 (f32 compute, 5e-7)",
                         abs(loss - 0.2138249429) < 5e-7, f"loss={loss}")
            ok &= _check("step2 W[0,1] high-precision ~0.839124968 (f32 compute, 5e-7)",
                         abs(w01 - 0.8391249675) < 5e-7, f"W[0,1]={w01}")
        else:
            ok &= _check("step1 loss == log2 ~0.693147", abs(loss - np.log(2)) < 1e-12, f"loss={loss}")
            ok &= _check("step1 W[0,1] == 0.5", abs(w01 - 0.5) < 1e-12, f"W[0,1]={w01}")
    return ok


def gradient_check_test() -> bool:
    print("\n== finite-difference gradient check (float64 path) ==")
    rng = np.random.default_rng(42)
    v, d = 4, 3
    w = rng.normal(0, 0.4, size=(v, d))
    wref = rng.normal(0, 0.4, size=(v, d))
    ch = Reply(h=rng.normal(0, 1, size=(3, d)), tokens=np.array([0, 2, 1]),
               mask=np.array([1, 1, 0], dtype=np.uint8))
    rj = Reply(h=rng.normal(0, 1, size=(2, d)), tokens=np.array([3, 1]),
               mask=np.array([1, 1], dtype=np.uint8))
    pair = PairData(pair_id=0, key=0, chosen=ch, rejected=rj,
                    fingerprint=b"x")
    beta = 0.7
    old_dtype = mc.COMPUTE_DTYPE
    mc.COMPUTE_DTYPE = np.dtype(np.float64)
    try:
        res = pair_loss_and_grad(w, wref, pair, beta)

        eps = 1e-6
        max_err = 0.0
        for vv in range(v):
            for dd in range(d):
                wp = w.copy(); wp[vv, dd] += eps
                wm = w.copy(); wm[vv, dd] -= eps
                lp = pair_loss_and_grad(wp, wref, pair, beta).loss
                lm = pair_loss_and_grad(wm, wref, pair, beta).loss
                fd = (lp - lm) / (2 * eps)
                an = res.gradient[vv, dd]
                max_err = max(max_err, abs(fd - an))
    finally:
        mc.COMPUTE_DTYPE = old_dtype
    return _check("analytic gradient matches central finite differences", max_err < 2e-5,
                  f"max_abs_err={max_err:.3e}")


def lifecycle_test() -> bool:
    print("\n== state machine rejection / preservation ==")
    ok = True
    coord = Coordinator()
    coord.set_weights_payload({"weights": [[1.0, 0.2], [0.3, 0.9], [0.1, -0.4]]})  # V=3,D=2
    p0 = {"pair_id": 0,
          "chosen": {"h": [[0.5, 1.0]], "token_ids": [0], "mask": [1]},
          "rejected": {"h": [[-0.5, 0.2]], "token_ids": [1], "mask": [1]}}
    p1 = {"pair_id": 1,
          "chosen": {"h": [[0.1, -0.7], [0.2, 0.3]], "token_ids": [2, 0], "mask": [1, 1]},
          "rejected": {"h": [[0.9, 0.1]], "token_ids": [2], "mask": [1]}}

    opened = coord.open_step({"pair_ids": [0, 1], "beta": 0.5, "lr": 0.01})
    sid = opened["step_id"]

    # sync inside open step must be rejected and ref untouched
    ref_before = coord.w_ref.copy()
    try:
        coord.sync_reference()
        ok &= _check("sync during open rejected", False)
    except StateError as e:
        ok &= _check("sync during open rejected", e.code == "step_open", e.code)
    ok &= _check("reference unchanged after rejected sync", np.array_equal(coord.w_ref, ref_before))

    # weight mutation during open rejected
    try:
        coord.set_weights_payload({"weights": [[9, 9], [9, 9], [9, 9]]})
        ok &= _check("weight PUT during open rejected", False)
    except StateError as e:
        ok &= _check("weight PUT during open rejected", e.code == "step_open", e.code)

    # commit with missing pair 1 rejected, state preserved
    coord.ingest_json_batch(sid, {"pairs": [p0]})
    try:
        coord.commit_step(sid)
        ok &= _check("commit with missing pair rejected", False)
    except StateError as e:
        ok &= _check("commit with missing pair rejected", e.code == "missing_pairs", str(e.detail))
    ok &= _check("step still open after failed commit", coord.phase == "open" and coord.step is not None)
    missing_now = Coordinator._missing_originals(coord.step)
    ok &= _check("pair1 still missing", missing_now == [1], str(missing_now))
    w_before = coord.w_cur.copy()

    # identical retransmit of p0 -> duplicate, counted once
    info = coord.ingest_json_batch(sid, {"pairs": [p0, p0]})
    ok &= _check("identical retransmit: accepted 0 duplicates 2",
                 info["accepted"] == 0 and info["duplicates"] == 2, str(info))
    grad_after_dup = coord.step["grad_sum"].copy()

    # conflicting retransmit of p0 -> whole batch rejected, state preserved
    p0_conflict = dict(p0, chosen={"h": [[0.5, 1.1]], "token_ids": [0], "mask": [1]})
    try:
        coord.ingest_json_batch(sid, {"pairs": [p0_conflict, p1]})
        ok &= _check("conflicting retransmit rejected", False)
    except ConflictError as e:
        ok &= _check("conflicting retransmit rejected", e.code == "conflict", e.code)
    ok &= _check("grad sum unchanged after conflict", np.array_equal(coord.step["grad_sum"], grad_after_dup))
    ok &= _check("pair1 not merged after rejected batch", 1 not in coord.step["received"])

    # malformed input rejected
    bad = {"pair_id": 1, "chosen": {"h": [[0.1]], "token_ids": [0], "mask": [1]},
           "rejected": {"h": [[0.1, 0.2]], "token_ids": [5], "mask": [1]}}
    try:
        coord.ingest_json_batch(sid, {"pairs": [bad]})
        ok &= _check("malformed/OOV pair rejected", False)
    except ValidationError:
        ok &= _check("malformed/OOV pair rejected", True)
    ok &= _check("pair1 still absent after bad input", 1 not in coord.step["received"])

    # unknown pair id rejected
    try:
        coord.ingest_json_batch(sid, {"pairs": [{"pair_id": 99, **{k: v for k, v in p1.items() if k != "pair_id"}}]})
        ok &= _check("undeclared pair rejected", False)
    except ValidationError:
        ok &= _check("undeclared pair rejected", True)

    # now send p1 and commit successfully
    info = coord.ingest_json_batch(sid, {"pairs": [p1]})
    ok &= _check("p1 accepted", info["accepted"] == 1, str(info))
    comm = coord.commit_step(sid)
    ok &= _check("commit ok with n=2", comm["n"] == 2 and comm["status"] == "committed")
    ok &= _check("phase idle after commit", coord.phase == "idle" and coord.step is None)
    ok &= _check("weights actually updated", not np.array_equal(coord.w_cur, w_before))

    # sync now allowed and copies current
    coord.sync_reference()
    ok &= _check("sync when idle updates reference", np.array_equal(coord.w_ref, coord.w_cur))

    # abort path
    o2 = coord.open_step({"pair_ids": [0], "beta": 1.0, "lr": 1.0})
    a = coord.abort_step(o2["step_id"])
    ok &= _check("abort returns aborted", a["status"] == "aborted" and coord.phase == "idle")

    # double open rejected
    coord.open_step({"pair_ids": [0], "beta": 1.0, "lr": 1.0})
    try:
        coord.open_step({"pair_ids": [1], "beta": 1.0, "lr": 1.0})
        ok &= _check("double open rejected", False)
    except StateError as e:
        ok &= _check("double open rejected", e.code == "step_already_open", e.code)
    coord.abort_step(coord.step["id"])
    return ok


def invariance_test() -> bool:
    print("\n== split / reorder / retransmit / mask invariance ==")
    rng = np.random.default_rng(7)
    v, d, n_pairs, t_len = 6, 4, 5, 6
    w0 = rng.normal(0, 0.3, size=(v, d))
    wref = w0.copy()

    def make_pairs(with_padding: bool):
        pairs = []
        for pid in range(n_pairs):
            def reply(npos):
                h = rng.normal(0, 1, size=(npos, d)).tolist()
                tok = rng.integers(0, v, size=npos).tolist()
                mask = [1] * npos
                return {"h": h, "token_ids": tok, "mask": mask}
            ch = reply(t_len)
            rj = reply(t_len - 1)
            pairs.append({"pair_id": pid, "chosen": ch, "rejected": rj})
        return pairs

    def add_zero_mask_padding(pairs):
        """Return a copy of pairs with extra mask=0 positions appended."""
        import copy

        out = copy.deepcopy(pairs)
        for p in out:
            p["chosen"]["h"] += [[9.0] * d, [-7.0] * d]
            p["chosen"]["token_ids"] += [1, 0]
            p["chosen"]["mask"] += [0, 0]
            p["rejected"]["h"] += [[3.0] * d]
            p["rejected"]["token_ids"] += [v - 1]
            p["rejected"]["mask"] += [0]
        return out

    def run(pairs, batches, shuffle=False, retransmit=False):
        coord = Coordinator()
        coord.set_weights_payload({"current": w0.tolist(), "reference": wref.tolist()})
        coord.open_step({"pair_ids": list(range(n_pairs)), "beta": 0.8, "lr": 0.05})
        sid = coord.step["id"]
        seq = list(pairs)
        if shuffle:
            rng.shuffle(seq)
        for b in batches(seq):
            batch = list(b)
            if retransmit and batch:
                batch = batch + [batch[0]]  # identical re-send inside batch
            coord.ingest_json_batch(sid, {"pairs": batch})
        coord.commit_step(sid)
        return coord.w_cur.copy()

    pairs_clean = make_pairs(False)
    pairs_pad = add_zero_mask_padding(pairs_clean)

    w_one = run(pairs_clean, lambda seq: [seq])
    w_split = run(pairs_clean, lambda seq: [seq[i:i + 2] for i in range(0, n_pairs, 2)])
    w_shuf = run(pairs_clean, lambda seq: [seq[i:i + 2] for i in range(0, n_pairs, 2)], shuffle=True)
    w_pad = run(pairs_pad, lambda seq: [seq])
    w_retr = run(pairs_clean, lambda seq: [seq[i:i + 2] for i in range(0, n_pairs, 2)], retransmit=True)

    ok = True
    # Partition/order changes only perturb float64 summation at ~1e-19.
    ok &= _check("split batches invariant (tol 1e-12)",
                 np.allclose(w_one, w_split, atol=1e-12, rtol=1e-12),
                 f"max diff {np.max(np.abs(w_one - w_split)):.3e}")
    ok &= _check("reorder within fp tolerance 1e-12", np.allclose(w_one, w_shuf, atol=1e-12, rtol=1e-12),
                 f"max diff {np.max(np.abs(w_one - w_shuf)):.3e}")
    ok &= _check("zero-mask add/remove identical", np.array_equal(w_one, w_pad),
                 f"max diff {np.max(np.abs(w_one - w_pad)):.3e}")
    ok &= _check("retransmit counted once and identical", np.array_equal(w_split, w_retr),
                 f"max diff {np.max(np.abs(w_split - w_retr)):.3e}")
    return ok


def main() -> int:
    results = [
        anchor_test(),
        gradient_check_test(),
        lifecycle_test(),
        invariance_test(),
        large_offset_test(),
        dedup_padding_empty_test(),
        numeric_guard_test(),
    ]
    print("\n" + ("ALL SELF-TESTS PASSED" if all(results) else "SOME SELF-TESTS FAILED"))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
