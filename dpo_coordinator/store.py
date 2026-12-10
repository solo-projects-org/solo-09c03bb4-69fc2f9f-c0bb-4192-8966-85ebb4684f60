"""Thread-safe DPO coordination state machine.

Lifecycle
---------
::

    IDLE --POST /steps--> OPEN --commit--> IDLE   (current weights updated)
                              |--abort---> IDLE   (step data discarded)
    IDLE --POST /weights/sync-reference--> reference <- current

Hard rules enforced here:

* Reference sync (and any weight mutation) is rejected while a step is OPEN;
  the step's reference snapshot is therefore frozen for the whole step.
* Commit is rejected unless every pair id declared at open has been received;
  nothing is mutated on rejection.
* A retransmitted pair with identical content is accepted once (counted once);
  the same pair id with different content is a conflict and the whole batch is
  rejected without touching existing state.
* Malformed/illegal input raises before any state merge; a micro-batch is
  transactional (all pairs validated and computed, then merged).
* Gradient contributions are accumulated per unique pair in arrival order;
  splitting, reordering and retransmitting only change floating-point
  summation order, never the mathematical result.
"""

from __future__ import annotations

import math
import threading
import time
import uuid
from dataclasses import asdict
from typing import Any

import numpy as np

from .math_core import PairData, PairResult, pair_fingerprint, pair_loss_and_grad


class DPOError(Exception):
    status = 500
    code = "internal_error"

    def __init__(self, detail: str = "", *, code: str | None = None, status: int | None = None):
        super().__init__(detail or self.code)
        self.detail = detail or self.code
        if code is not None:
            self.code = code
        if status is not None:
            self.status = status


class ValidationError(DPOError):
    status = 400
    code = "invalid_input"


class ConflictError(DPOError):
    status = 409
    code = "conflict"


class StateError(DPOError):
    status = 409
    code = "invalid_state"


class NotFoundError(DPOError):
    status = 404
    code = "not_found"


# ---------------------------------------------------------------------------
# Input normalization
# ---------------------------------------------------------------------------

_H_KEYS = ("h", "hidden", "hidden_states", "vectors", "embeddings", "embedding", "x")
_T_KEYS = ("token_ids", "tokens", "word_ids", "input_ids", "token_id", "word_id", "ids", "t")
_M_KEYS = ("mask", "masks", "attention_mask", "padding_mask", "valid_mask", "valid", "keep")
_POS_KEYS = ("positions", "pos", "sequence")
_PID_KEYS = ("pair_id", "id", "pid", "pair")
_CHOSEN_KEYS = ("chosen", "winner", "win", "positive", "chosen_reply", "selected", "y_w")
_REJECTED_KEYS = ("rejected", "loser", "lose", "negative", "rejected_reply", "unselected", "y_l")


def _first(obj: dict, keys: tuple[str, ...]) -> Any:
    for k in keys:
        if k in obj and obj[k] is not None:
            return obj[k]
    return None


def _finite_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def normalize_pair_id(pid: Any) -> Any:
    if isinstance(pid, bool):
        raise ValidationError("pair_id must not be a boolean")
    if isinstance(pid, int):
        return pid
    if isinstance(pid, str):
        if not pid:
            raise ValidationError("pair_id must not be empty")
        return pid
    if isinstance(pid, float) and math.isfinite(pid) and pid.is_integer():
        return int(pid)
    raise ValidationError(f"unsupported pair_id type: {type(pid).__name__}")


def parse_weights(obj: Any) -> np.ndarray:
    if not isinstance(obj, list) or len(obj) == 0:
        raise ValidationError("weights must be a non-empty V x D list of rows")
    rows: list[list[float]] = []
    d_size: int | None = None
    for i, row in enumerate(obj):
        if not isinstance(row, list) or len(row) == 0:
            raise ValidationError(f"weights row {i} must be a non-empty list")
        if d_size is None:
            d_size = len(row)
        if len(row) != d_size:
            raise ValidationError(f"weights rows have inconsistent width at row {i}")
        vals: list[float] = []
        for j, x in enumerate(row):
            if not _finite_number(x):
                raise ValidationError(f"weights[{i},{j}] must be a finite number")
            vals.append(float(x))
        rows.append(vals)
    w = np.asarray(rows, dtype=np.float64)
    if w.ndim != 2 or w.shape[0] == 0 or w.shape[1] == 0:
        raise ValidationError("weights must be 2D V x D with V,D >= 1")
    return w


def _build_reply(h_raw: Any, t_raw: Any, m_raw: Any, v_size: int, d_size: int, where: str):
    from .math_core import Reply

    if not isinstance(h_raw, list) or len(h_raw) == 0:
        raise ValidationError(f"{where}: hidden vectors must be a non-empty list of D-vectors")
    t_len = len(h_raw)
    h_rows: list[list[float]] = []
    for j, row in enumerate(h_raw):
        if not isinstance(row, list) or len(row) != d_size:
            raise ValidationError(
                f"{where}: position {j} hidden vector must have length D={d_size} (got "
                f"{len(row) if isinstance(row, list) else type(row).__name__})"
            )
        vals = []
        for d, x in enumerate(row):
            if not _finite_number(x):
                raise ValidationError(f"{where}: hidden[{j},{d}] must be finite")
            vals.append(float(x))
        h_rows.append(vals)
    h = np.asarray(h_rows, dtype=np.float64)

    if not isinstance(t_raw, list) or len(t_raw) != t_len:
        raise ValidationError(f"{where}: token_ids length ({None if t_raw is None else len(t_raw)}) "
                              f"must match sequence length {t_len}")
    tokens = np.empty(t_len, dtype=np.int64)
    for j, t in enumerate(t_raw):
        if isinstance(t, bool) or not isinstance(t, int):
            if isinstance(t, float) and t.is_integer():
                t = int(t)
            else:
                raise ValidationError(f"{where}: token id at position {j} must be an integer")
        if t < 0 or t >= v_size:
            raise ValidationError(f"{where}: word id {t} at position {j} out of vocabulary V={v_size}")
        tokens[j] = t

    if m_raw is None:
        mask = np.ones(t_len, dtype=np.uint8)
    else:
        if not isinstance(m_raw, list) or len(m_raw) != t_len:
            raise ValidationError(f"{where}: mask length must match sequence length {t_len}")
        mask = np.empty(t_len, dtype=np.uint8)
        for j, m in enumerate(m_raw):
            if isinstance(m, bool):
                mask[j] = 1 if m else 0
            elif isinstance(m, int) and m in (0, 1):
                mask[j] = m
            elif isinstance(m, float) and m in (0.0, 1.0):
                mask[j] = int(m)
            else:
                raise ValidationError(f"{where}: mask[{j}] must be 0 or 1")

    if not np.all(np.isfinite(h)):
        raise ValidationError(f"{where}: hidden vectors contain NaN/Inf")
    return Reply(h=h, tokens=tokens, mask=mask)


def _parse_positions(positions: Any, mask_raw: Any, v_size: int, d_size: int, where: str):
    """Accept the prose-style encoding ``[[h_vector, token_id], ...]``."""
    if not isinstance(positions, list) or len(positions) == 0:
        raise ValidationError(f"{where}: positions must be a non-empty list of [hidden, token]")
    h_rows: list[list[float]] = []
    tokens: list[int] = []
    for j, item in enumerate(positions):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValidationError(f"{where}: position {j} must be [hidden_vector, token_id]")
        h_vec, tok = item
        if not isinstance(h_vec, list) or len(h_vec) != d_size:
            raise ValidationError(f"{where}: position {j} hidden vector must have length D={d_size}")
        row: list[float] = []
        for d, x in enumerate(h_vec):
            if not _finite_number(x):
                raise ValidationError(f"{where}: position {j} hidden[{d}] must be finite")
            row.append(float(x))
        h_rows.append(row)
        if isinstance(tok, bool) or not isinstance(tok, int):
            if isinstance(tok, float) and tok.is_integer():
                tok = int(tok)
            else:
                raise ValidationError(f"{where}: position {j} token must be integer")
        if tok < 0 or tok >= v_size:
            raise ValidationError(f"{where}: position {j} word id {tok} out of vocabulary V={v_size}")
        tokens.append(tok)
    return _build_reply(h_rows, tokens, mask_raw, v_size, d_size, where)


def parse_reply(obj: Any, v_size: int, d_size: int, where: str):
    if isinstance(obj, list):
        # Bare prose-style list of [h, token] pairs.
        if obj and all(isinstance(p, (list, tuple)) and len(p) == 2 and isinstance(p[0], list)
                       for p in obj):
            return _parse_positions(obj, None, v_size, d_size, where)
        raise ValidationError(f"{where}: reply list must be positions [hidden, token]")
    if not isinstance(obj, dict):
        raise ValidationError(f"{where}: reply must be an object")

    positions = _first(obj, _POS_KEYS)
    h_raw = _first(obj, _H_KEYS)
    if h_raw is None and positions is not None:
        return _parse_positions(positions, _first(obj, _M_KEYS), v_size, d_size, where)
    if h_raw is None:
        raise ValidationError(f"{where}: missing hidden vectors (accepted keys: {', '.join(_H_KEYS)})")
    t_raw = _first(obj, _T_KEYS)
    if t_raw is None:
        raise ValidationError(f"{where}: missing token ids (accepted keys: {', '.join(_T_KEYS)})")
    m_raw = _first(obj, _M_KEYS)
    return _build_reply(h_raw, t_raw, m_raw, v_size, d_size, where)


def parse_pair(raw: Any, v_size: int, d_size: int) -> PairData:
    if not isinstance(raw, dict):
        raise ValidationError("each pair must be a JSON object")
    pid_raw = _first(raw, _PID_KEYS)
    if pid_raw is None:
        raise ValidationError("pair missing pair_id")
    key = normalize_pair_id(pid_raw)
    ch_raw = _first(raw, _CHOSEN_KEYS)
    rj_raw = _first(raw, _REJECTED_KEYS)
    if ch_raw is None:
        raise ValidationError(f"pair {pid_raw}: missing chosen reply")
    if rj_raw is None:
        raise ValidationError(f"pair {pid_raw}: missing rejected reply")
    chosen = parse_reply(ch_raw, v_size, d_size, f"pair {pid_raw} chosen")
    rejected = parse_reply(rj_raw, v_size, d_size, f"pair {pid_raw} rejected")
    fp = pair_fingerprint(chosen, rejected)
    return PairData(pair_id=pid_raw, key=key, chosen=chosen, rejected=rejected, fingerprint=fp)


def parse_beta_lr(body: dict, *, require: bool = True) -> tuple[float, float]:
    beta = body.get("beta", body.get("beta_scale"))
    lr = body.get("lr", body.get("learning_rate", body.get("learningRate")))
    if require:
        if beta is None:
            raise ValidationError("open step requires beta")
        if lr is None:
            raise ValidationError("open step requires lr (learning rate)")
    beta = 1.0 if beta is None else float(beta)
    lr = 1.0 if lr is None else float(lr)
    if not _finite_number(beta) or beta < 0:
        raise ValidationError("beta must be a finite number >= 0")
    if not _finite_number(lr) or lr < 0:
        raise ValidationError("lr must be a finite number >= 0")
    return beta, lr


# ---------------------------------------------------------------------------
# Batch transaction
# ---------------------------------------------------------------------------

class BatchTx:
    """Accumulates one micro-batch; merges into the step only on success."""

    def __init__(self, coord: "Coordinator", step: dict):
        self.coord = coord
        self.step = step
        v_size, d_size = step["V"], step["D"]
        self.grad_sum = np.zeros((v_size, d_size), dtype=np.float64)
        self.loss_sum = 0.0
        self.new_count = 0
        self.dup_count = 0
        self.added: list[tuple[Any, Any, bytes, dict]] = []
        self._local_fp: dict[Any, bytes] = {}

    def add(self, pair: PairData) -> None:
        step = self.step
        if pair.key not in step["id_map"]:
            raise ValidationError(
                f"pair_id {pair.pair_id!r} is not in the declared pair-id set "
                f"{step['pair_ids']!r}"
            )
        existing = step["received"].get(pair.key)
        if existing is not None:
            if existing["fp"] == pair.fingerprint:
                self.dup_count += 1
                return
            raise ConflictError(
                f"pair_id {pair.pair_id!r} was already received with different content; "
                "retransmission must be identical (state preserved)"
            )
        local_fp = self._local_fp.get(pair.key)
        if local_fp is not None:
            if local_fp == pair.fingerprint:
                self.dup_count += 1
                return
            raise ConflictError(f"duplicate pair_id {pair.pair_id!r} with conflicting content in batch")

        result: PairResult = pair_loss_and_grad(
            self.coord.w_cur, self.coord.w_ref, pair, step["beta"]
        )
        self.grad_sum += result.gradient
        self.loss_sum += result.loss
        self.new_count += 1
        self._local_fp[pair.key] = pair.fingerprint
        stats = {
            "pair_id": pair.pair_id,
            "loss": result.loss,
            "delta": result.delta,
            "chosen_score": result.chosen_score,
            "rejected_score": result.rejected_score,
            "chosen_ref": result.chosen_ref,
            "rejected_ref": result.rejected_ref,
        }
        self.added.append((pair.key, pair.pair_id, pair.fingerprint, stats))

    def commit(self) -> dict:
        step = self.step
        for key, pid, fp, stats in self.added:
            step["received"][key] = {"pair_id": pid, "fp": fp, "stats": stats}
        step["grad_sum"] += self.grad_sum
        step["loss_sum"] += self.loss_sum
        step["batch_count"] += 1
        return {
            "accepted": self.new_count,
            "duplicates": self.dup_count,
            "merged_pairs": len(step["received"]),
        }


# ---------------------------------------------------------------------------
# Coordinator
# ---------------------------------------------------------------------------

class Coordinator:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.w_cur: np.ndarray | None = None
        self.w_ref: np.ndarray | None = None
        self.phase: str = "idle"  # "idle" | "open"
        self.step: dict | None = None
        self.history: list[dict] = []
        self.total_batches = 0
        self.total_pairs_committed = 0

    # -- weights ------------------------------------------------------------

    def _require_idle(self, what: str) -> None:
        if self.phase == "open" and self.step is not None:
            raise StateError(
                f"{what} rejected while step {self.step['id']} is open; "
                "reference/current weights are frozen for the step",
                code="step_open",
            )

    def set_weights_payload(self, body: dict) -> dict:
        with self.lock:
            self._require_idle("weight update")
            has_both = "weights" in body and body["weights"] is not None
            has_cur = "current" in body and body["current"] is not None
            has_ref = "reference" in body and body["reference"] is not None
            if not (has_both or has_cur or has_ref):
                raise ValidationError(
                    "provide 'weights' (sets both current and reference), or 'current'/'reference'"
                )
            new_cur = self.w_cur
            new_ref = self.w_ref
            if has_both:
                w = parse_weights(body["weights"])
                new_cur = w.copy()
                new_ref = w.copy()
            else:
                if has_cur:
                    new_cur = parse_weights(body["current"])
                if has_ref:
                    new_ref = parse_weights(body["reference"])
                if new_cur is not None and new_ref is not None and new_cur.shape != new_ref.shape:
                    raise ValidationError(
                        f"current/reference shape mismatch {new_cur.shape} vs {new_ref.shape}"
                    )
                if new_cur is not None and new_ref is None and self.w_ref is None:
                    new_ref = new_cur.copy()
                if new_ref is not None and new_cur is None and self.w_cur is None:
                    new_cur = new_ref.copy()
            if new_cur is None or new_ref is None:
                raise ValidationError("could not establish both current and reference weights")
            self.w_cur = new_cur
            self.w_ref = new_ref
            return {"V": int(new_cur.shape[0]), "D": int(new_cur.shape[1])}

    def sync_reference(self) -> dict:
        with self.lock:
            self._require_idle("reference sync")
            if self.w_cur is None:
                raise StateError("weights are not initialized", code="weights_not_initialized")
            self.w_ref = self.w_cur.copy()
            return {"V": int(self.w_cur.shape[0]), "D": int(self.w_cur.shape[1]), "synced": True}

    def get_weights(self, which: str) -> dict:
        with self.lock:
            w = self.w_cur if which == "current" else self.w_ref
            if w is None:
                raise StateError("weights are not initialized", code="weights_not_initialized")
            return {"V": int(w.shape[0]), "D": int(w.shape[1]), "weights": w.tolist()}

    # -- steps --------------------------------------------------------------

    def open_step(self, body: dict) -> dict:
        with self.lock:
            if self.phase == "open" and self.step is not None:
                raise StateError(
                    f"a step is already open: {self.step['id']}", code="step_already_open"
                )
            if self.w_cur is None or self.w_ref is None:
                raise StateError("initialize V x D weights before opening a step",
                                code="weights_not_initialized")
            raw_ids = body.get("pair_ids", body.get("pair_ids_set", body.get("ids")))
            if not isinstance(raw_ids, list) or len(raw_ids) == 0:
                raise ValidationError("open step requires a non-empty 'pair_ids' list")
            id_keys: list[Any] = []
            id_map: dict[Any, Any] = {}
            for pid in raw_ids:
                key = normalize_pair_id(pid)
                if key in id_map:
                    raise ValidationError(f"duplicate pair_id in declared set: {pid!r}")
                id_keys.append(key)
                id_map[key] = pid
            beta, lr = parse_beta_lr(body, require=True)
            sid = body.get("step_id", body.get("id"))
            if sid is not None:
                if not isinstance(sid, str) or not sid.strip():
                    raise ValidationError("step_id must be a non-empty string")
                sid = sid.strip()
            else:
                sid = "st_" + uuid.uuid4().hex[:16]
            step = {
                "id": sid,
                "pair_ids": list(raw_ids),
                "id_keys": id_keys,
                "id_map": id_map,
                "beta": beta,
                "lr": lr,
                "V": int(self.w_cur.shape[0]),
                "D": int(self.w_cur.shape[1]),
                "received": {},
                "grad_sum": np.zeros((self.w_cur.shape[0], self.w_cur.shape[1]), dtype=np.float64),
                "loss_sum": 0.0,
                "batch_count": 0,
                "created_at": time.time(),
            }
            self.step = step
            self.phase = "open"
            return self.step_public(step)

    def _require_open(self, sid: str) -> dict:
        if self.step is None or self.step["id"] != sid:
            raise NotFoundError(f"no open step with id {sid!r}")
        return self.step

    def new_batch_tx(self, sid: str) -> BatchTx:
        with self.lock:
            step = self._require_open(sid)
            return BatchTx(self, step)

    def ingest_json_batch(self, sid: str, body: dict) -> dict:
        if not isinstance(body, dict):
            raise ValidationError("request body must be a JSON object")
        raw_pairs = body.get("pairs", body.get("items", body.get("data", body.get("batch"))))
        if raw_pairs is None and isinstance(body.get("pair"), dict):
            raw_pairs = [body["pair"]]
        if not isinstance(raw_pairs, list) or len(raw_pairs) == 0:
            raise ValidationError("micro-batch requires a non-empty 'pairs' list")
        with self.lock:
            step = self._require_open(sid)
            tx = BatchTx(self, step)
            try:
                for i, raw in enumerate(raw_pairs):
                    pair = parse_pair(raw, step["V"], step["D"])
                    tx.add(pair)
                info = tx.commit()
            except Exception:
                # Transaction is discarded; nothing was merged into step.
                raise
            self.total_batches += 1
            info["step_id"] = sid
            info["received_pair_ids"] = self._received_originals(step)
            info["missing_pair_ids"] = self._missing_originals(step)
            return info

    def ingest_binary_stream(self, sid: str, reader) -> dict:
        """Read a DPC1 stream from ``reader`` (BinaryReader) and merge atomically."""
        from .binary import read_header, read_pair

        with self.lock:
            step = self._require_open(sid)
            dtype, num_pairs = read_header(reader)
            if num_pairs == 0:
                raise ValidationError("binary micro-batch contains zero pairs")
            tx = BatchTx(self, step)
            try:
                for _ in range(num_pairs):
                    pair = read_pair(reader, dtype, step["V"], step["D"])
                    tx.add(pair)
                info = tx.commit()
            except Exception:
                raise
            self.total_batches += 1
            info["step_id"] = sid
            info["received_pair_ids"] = self._received_originals(step)
            info["missing_pair_ids"] = self._missing_originals(step)
            return info

    # -- evaluation ---------------------------------------------------------

    def _stats_for(self, step: dict, requested: list | None) -> list[dict]:
        if requested is None:
            keys = [k for k in step["id_keys"] if k in step["received"]]
        else:
            keys = []
            for pid in requested:
                key = normalize_pair_id(pid)
                if key not in step["id_map"]:
                    raise ValidationError(f"pair_id {pid!r} not in declared step set")
                if key not in step["received"]:
                    raise StateError(
                        f"pair_id {pid!r} has no received data yet", code="pair_not_received"
                    )
                keys.append(key)
        pairs = [dict(step["received"][k]["stats"]) for k in keys]
        return pairs

    def evaluate_step(self, sid: str, body: dict | None = None) -> dict:
        with self.lock:
            step = self._require_open(sid)
            requested = None
            if isinstance(body, dict):
                requested = body.get("pair_ids", body.get("ids"))
            pairs = self._stats_for(step, requested)
            return self._eval_payload(step["beta"], pairs, sid=sid, status="open")

    def evaluate_pairs(self, body: dict) -> dict:
        with self.lock:
            if self.w_cur is None or self.w_ref is None:
                raise StateError("initialize weights before evaluation",
                                  code="weights_not_initialized")
            beta = body.get("beta", body.get("beta_scale"))
            if beta is None:
                beta = 1.0
            if not _finite_number(beta) or beta < 0:
                raise ValidationError("beta must be a finite number >= 0")
            raw_pairs = body.get("pairs", body.get("items", body.get("data")))
            if not isinstance(raw_pairs, list) or len(raw_pairs) == 0:
                raise ValidationError("evaluate requires a non-empty 'pairs' list")
            v_size, d_size = self.w_cur.shape
            results: list[dict] = []
            for raw in raw_pairs:
                pair = parse_pair(raw, v_size, d_size)
                res = pair_loss_and_grad(self.w_cur, self.w_ref, pair, float(beta))
                results.append(self._result_stats(res))
            return self._eval_payload(float(beta), results, sid=None, status="standalone")

    @staticmethod
    def _result_stats(res: PairResult) -> dict:
        return {
            "pair_id": res.pair_id,
            "loss": res.loss,
            "delta": res.delta,
            "chosen_score": res.chosen_score,
            "rejected_score": res.rejected_score,
            "chosen_ref": res.chosen_ref,
            "rejected_ref": res.rejected_ref,
        }

    def _eval_payload(self, beta: float, pairs: list[dict], *, sid: str | None, status: str) -> dict:
        n = len(pairs)
        loss = sum(p["loss"] for p in pairs) / n if n else None
        delta_mean = sum(p["delta"] for p in pairs) / n if n else None
        return {
            "ok": True,
            "status": status,
            "step_id": sid,
            "beta": beta,
            "n": n,
            "loss": loss,
            "mean_delta": delta_mean,
            "pairs": pairs,
        }

    # -- commit / abort / query --------------------------------------------

    def commit_step(self, sid: str) -> dict:
        with self.lock:
            step = self._require_open(sid)
            missing = self._missing_originals(step)
            if missing:
                raise StateError(
                    f"cannot commit: {len(missing)} declared pair(s) missing: {missing!r}",
                    code="missing_pairs",
                )
            n = len(step["pair_ids"])
            grad_mean = step["grad_sum"] / n
            lr = step["lr"]
            # Fresh array assignment: in-flight readers holding the old
            # weight reference keep using the step's frozen weights.
            w_new = self.w_cur - lr * grad_mean
            self.w_cur = w_new
            loss_mean = step["loss_sum"] / n
            grad_norm = float(np.linalg.norm(grad_mean))
            result = {
                "ok": True,
                "status": "committed",
                "step_id": sid,
                "n": n,
                "beta": step["beta"],
                "lr": lr,
                "loss": loss_mean,
                "mean_delta": float(
                    sum(step["received"][k]["stats"]["delta"] for k in step["id_keys"]) / n
                ),
                "grad_norm": grad_norm,
                "weights_updated": True,
                "V": step["V"],
                "D": step["D"],
            }
            self.history.append({k: v for k, v in result.items()})
            if len(self.history) > 100:
                self.history = self.history[-100:]
            self.total_pairs_committed += n
            self.step = None
            self.phase = "idle"
            return result

    def abort_step(self, sid: str) -> dict:
        with self.lock:
            step = self._require_open(sid)
            discarded = len(step["received"])
            result = {
                "ok": True,
                "status": "aborted",
                "step_id": sid,
                "discarded_pairs": discarded,
            }
            self.history.append(dict(result))
            if len(self.history) > 100:
                self.history = self.history[-100:]
            self.step = None
            self.phase = "idle"
            return result

    def get_step(self, sid: str) -> dict:
        with self.lock:
            if self.step is not None and self.step["id"] == sid:
                return self.step_public(self.step)
            for h in reversed(self.history):
                if h.get("step_id") == sid:
                    return {"ok": True, **h}
            raise NotFoundError(f"unknown step id {sid!r}")

    def list_steps(self) -> dict:
        with self.lock:
            current = self.step_public(self.step) if self.step is not None else None
            return {"ok": True, "current": current, "history": list(reversed(self.history[-20:]))}

    def state(self) -> dict:
        with self.lock:
            return {
                "ok": True,
                "service": "dpo-coordinator",
                "phase": self.phase,
                "weights_initialized": self.w_cur is not None,
                "V": None if self.w_cur is None else int(self.w_cur.shape[0]),
                "D": None if self.w_cur is None else int(self.w_cur.shape[1]),
                "current_step": self.step_public(self.step) if self.step is not None else None,
                "last_activity": self.history[-1] if self.history else None,
                "total_batches": self.total_batches,
                "total_pairs_committed": self.total_pairs_committed,
            }

    def reset(self) -> dict:
        with self.lock:
            self.step = None
            self.phase = "idle"
            self.history = []
            self.total_batches = 0
            self.total_pairs_committed = 0
            # Weights are intentionally retained; clients re-PUT them if needed.
            return self.state()

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def _received_originals(step: dict) -> list:
        return [step["received"][k]["pair_id"] for k in step["id_keys"] if k in step["received"]]

    @staticmethod
    def _missing_originals(step: dict) -> list:
        return [step["id_map"][k] for k in step["id_keys"] if k not in step["received"]]

    @staticmethod
    def step_public(step: dict) -> dict:
        if step is None:
            return None
        return {
            "step_id": step["id"],
            "status": "open",
            "pair_ids": list(step["pair_ids"]),
            "beta": step["beta"],
            "lr": step["lr"],
            "V": step["V"],
            "D": step["D"],
            "received_pair_ids": Coordinator._received_originals(step),
            "missing_pair_ids": Coordinator._missing_originals(step),
            "received_count": len(step["received"]),
            "declared_count": len(step["pair_ids"]),
            "batch_count": step["batch_count"],
            "created_at": step["created_at"],
        }
