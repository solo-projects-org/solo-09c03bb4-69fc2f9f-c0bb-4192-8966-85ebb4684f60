"""DPO coordination core math.

Conventions (fixed by the task contract and verified against the anchor):

* Weights are bias-free matrices ``W`` of shape ``(V, D)`` (vocab x hidden).
  Logits for a position with hidden vector ``h`` (shape ``(D,)``) are
  ``z = W @ h`` (shape ``(V,)``) -- the inner product of ``h`` with every
  weight row.
* A reply score is the sum, over valid positions (mask == 1), of the
  log-softmax of the logits gathered at the position's word id::

      S = sum_{j: m_j=1} log_softmax(W @ h_j)[t_j]

  Zero-mask positions never participate in either the score or the gradient,
  so adding/removing them cannot change the result (no padding leakage).
  An empty reply (no valid positions) has score ``0`` and zero gradient.
* For one preference pair with chosen ``c`` and rejected ``r`` and a frozen
  reference weight ``W_ref``::

      Delta = (S_c(W) - S_c(W_ref)) - (S_r(W) - S_r(W_ref))
      L     = beta * softplus(-Delta) = beta * (-log sigmoid(Delta))

  i.e. beta is an outer multiplier on the negative-log-sigmoid of the
  relative-reference margin, exactly as specified.
* A step commit averages the per-pair gradients over the *declared* pair set
  and applies plain gradient descent with the step learning rate::

      W_new = W - lr * (1/N) * sum_p grad L_p

Numerical robustness
--------------------
Log-softmax is invariant to adding the same constant vector to every weight
row (it shifts every vocab logit by the same ``offset . h``).  Weight rows may
carry a large common offset (e.g. ``1e18``) while the DPO-relevant part lives
in the low-order bits; computing ``W @ h`` directly would round that part
away.  Every forward pass therefore shifts the weights by their component-wise
minimum row (``W - W.min(axis=0)``) before the matmul: log-softmax is
unchanged, every shifted entry is non-negative, and no cancellation occurs.
Computation runs in float64 by default (the canonical weights/gradients always
do), which keeps a micro-step of ``lr = 1e-7`` visible in ``delta``.
``COMPUTE_DTYPE`` may be overridden by tests; the finite-difference check
explicitly uses float64.

All heavy linear algebra is chunked over positions so that the
``(chunk, V)`` logits/softmax buffers stay small even for V=4096 and long
sequences; gradients are accumulated in float64.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

# Positions processed per matmul/softmax chunk.  Smaller chunks bound the
# transient ``(chunk, V)`` buffers tightly (V=4096, float64 => 8 MiB for a
# 256-row chunk) which matters under the 128 MiB container limit.
_CHUNK = 256

# Precision used for the chunked logits/softmax/GEMM work.  The canonical
# weights and the accumulated score/gradient stay float64.  float64 compute
# is required to keep DPO deltas accurate when weight rows carry a large
# common offset or when a step applies a tiny learning rate; tests may still
# override this module global.
COMPUTE_DTYPE: np.dtype = np.dtype(np.float64)


class NumericError(ValueError):
    """Raised when a pair's score/loss/gradient is non-finite."""


@dataclass(frozen=True)
class Reply:
    """One tokenized reply.

    ``h``     : (T, D) hidden vectors (float32 or float64)
    ``tokens``: (T,) int word ids in ``[0, V)``
    ``mask``  : (T,) 0/1 validity flags
    """

    h: np.ndarray
    tokens: np.ndarray
    mask: np.ndarray


@dataclass(frozen=True)
class PairData:
    pair_id: Any
    key: Any
    chosen: Reply
    rejected: Reply
    fingerprint: bytes


@dataclass
class PairResult:
    pair_id: Any
    loss: float
    delta: float
    chosen_score: float
    rejected_score: float
    chosen_ref: float
    rejected_ref: float
    gradient: np.ndarray  # (V, D)


def _valid_index(mask: np.ndarray) -> np.ndarray:
    return np.nonzero(np.asarray(mask) > 0)[0]


@dataclass(frozen=True)
class ComputeWeights:
    """Weights prepared once per evaluation round.

    ``centred``/``transposed`` keep log-softmax stable when vocabulary rows
    share a large common offset; the contiguous ``(D, V)`` copy lets the
    chunked GEMMs skip a transpose per chunk.  ``V``/``D`` avoid retaining a
    second copy of the canonical weights.
    """

    centred: np.ndarray
    transposed: np.ndarray
    V: int
    D: int


def prepare_weights(w: np.ndarray) -> ComputeWeights:
    w64 = np.asarray(w, dtype=np.float64)
    if w64.ndim != 2 or w64.shape[0] == 0:
        raise NumericError("weights must be a non-empty V x D matrix")
    if not np.all(np.isfinite(w64)):
        raise NumericError("weights contain non-finite values")
    # Shifting every vocabulary row by the same D-vector leaves log_softmax
    # unchanged (the shift contributes the same scalar to every logit).  The
    # offset is chosen as the component-wise minimum: it is <= every row, so
    # ``w - offset`` is non-negative and the subtraction introduces no
    # catastrophic cancellation.  (For rows sharing a huge common component
    # ``w - row0`` would also be exact, but a per-component minimum keeps the
    # *smallest* value at exactly 0, preserving the low-order differences of
    # rows that sit many orders of magnitude below the common part.)
    offset = w64.min(axis=0)
    wc = w64 - offset
    compute_dtype = np.dtype(COMPUTE_DTYPE)
    wc = np.ascontiguousarray(wc, dtype=compute_dtype)
    v_size, d_size = w64.shape
    return ComputeWeights(centred=wc, transposed=np.ascontiguousarray(wc.T),
                          V=int(v_size), D=int(d_size))


def score_and_grad(
    w: np.ndarray | None,
    reply: Reply,
    prepared: ComputeWeights | None = None,
) -> tuple[float, np.ndarray]:
    """Return ``(S, dS/dW)`` for one reply.

    ``dS/dW`` has shape ``(V, D)`` and is accumulated chunk by chunk::

        dS/dW[v, d] = sum_j (1[t_j = v] - softmax(z_j)[v]) * h_j[d]

    Empty replies (no valid position) yield ``(0.0, zeros)``.
    """
    if prepared is None:
        prepared = prepare_weights(w)
    v_size, d_size = prepared.V, prepared.D
    compute_dtype = np.dtype(COMPUTE_DTYPE)
    wt = prepared.transposed
    tokens = np.asarray(reply.tokens, dtype=np.int64)
    h_all = np.asarray(reply.h)
    if h_all.ndim != 2 or h_all.shape[0] != tokens.shape[0]:
        raise NumericError("hidden vectors do not match token count")
    if not np.all(np.isfinite(np.asarray(h_all, dtype=np.float64))):
        raise NumericError("hidden vectors contain NaN/Inf")

    valid = _valid_index(np.asarray(reply.mask))
    grad = np.zeros((v_size, d_size), dtype=np.float64)
    score = 0.0
    if valid.size == 0:
        return 0.0, grad

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for start in range(0, valid.size, _CHUNK):
            idx = valid[start : start + _CHUNK]
            hc = np.asarray(h_all[idx], dtype=compute_dtype)      # (n, D)
            tc = tokens[idx]
            z = hc @ wt                                          # (n, V)

            # Stable log-softmax computed in place to bound memory.
            zmax = z.max(axis=1, keepdims=True)
            if not np.all(np.isfinite(zmax)):
                raise NumericError("logits overflowed; weights/hidden vectors too large")
            z -= zmax
            rows = np.arange(z.shape[0])
            logp_t = z[rows, tc].copy()
            np.exp(z, out=z)
            sum_exp = z.sum(axis=1, keepdims=True)
            if not np.all(np.isfinite(sum_exp)) or np.any(sum_exp <= 0):
                raise NumericError("softmax normaliser is non-finite")
            logp_t -= np.log(sum_exp[:, 0])
            score += float(logp_t.sum(dtype=np.float64))
            if not math.isfinite(score):
                raise NumericError("reply score is non-finite")

            # softmax(z), then (softmax - onehot(t)); dS/dW = -sum ... @ H.
            z /= sum_exp
            z[rows, tc] -= 1.0
            grad -= z.T @ hc
    return score, grad


def response_score(
    w: np.ndarray | None,
    reply: Reply,
    prepared: ComputeWeights | None = None,
) -> float:
    """Forward-only reply score against ``w`` (used for reference weights)."""
    if prepared is None:
        prepared = prepare_weights(w)
    compute_dtype = np.dtype(COMPUTE_DTYPE)
    wt = prepared.transposed
    tokens = np.asarray(reply.tokens, dtype=np.int64)
    mask = np.asarray(reply.mask)
    h_all = np.asarray(reply.h)

    valid = _valid_index(mask)
    total = 0.0
    if valid.size == 0:
        return 0.0

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for start in range(0, valid.size, _CHUNK):
            idx = valid[start : start + _CHUNK]
            hc = np.asarray(h_all[idx], dtype=compute_dtype)
            tc = tokens[idx]
            z = hc @ wt
            zmax = z.max(axis=1, keepdims=True)
            if not np.all(np.isfinite(zmax)):
                raise NumericError("logits overflowed; weights/hidden vectors too large")
            z -= zmax
            rows = np.arange(z.shape[0])
            logp_t = z[rows, tc].copy()
            np.exp(z, out=z)
            sum_exp = z.sum(axis=1, keepdims=True)
            if not np.all(np.isfinite(sum_exp)) or np.any(sum_exp <= 0):
                raise NumericError("softmax normaliser is non-finite")
            logp_t -= np.log(sum_exp[:, 0])
            total += float(logp_t.sum(dtype=np.float64))
            if not math.isfinite(total):
                raise NumericError("reply score is non-finite")
    return total


def _finite_stats(*values: float) -> bool:
    return all(math.isfinite(v) for v in values)


def pair_loss_and_grad(
    w_cur: np.ndarray | None,
    w_ref: np.ndarray | None,
    pair: PairData,
    beta: float,
    *,
    prepared_cur: ComputeWeights | None = None,
    prepared_ref: ComputeWeights | None = None,
) -> PairResult:
    """Compute the DPO pair loss and its gradient w.r.t. ``w_cur``.

    Raises :class:`NumericError` if any score/loss/delta/gradient entry is
    non-finite, so callers can reject the micro-batch before merging it.
    """
    if prepared_cur is None:
        prepared_cur = prepare_weights(np.asarray(w_cur, dtype=np.float64))
    if prepared_ref is None:
        prepared_ref = prepare_weights(np.asarray(w_ref, dtype=np.float64))
    s_c, g_c = score_and_grad(w_cur, pair.chosen, prepared_cur)
    s_r, g_r = score_and_grad(w_cur, pair.rejected, prepared_cur)
    r_c = response_score(w_ref, pair.chosen, prepared_ref)
    r_r = response_score(w_ref, pair.rejected, prepared_ref)

    delta = float((s_c - r_c) - (s_r - r_r))
    if not _finite_stats(s_c, s_r, r_c, r_r, delta):
        raise NumericError("reply scores/delta are non-finite")

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        # L = beta * softplus(-delta);  softplus(x) = log(1 + exp(x)).
        loss = float(beta * np.logaddexp(0.0, -delta))
        # dL/dDelta = -beta * sigmoid(-delta) = -beta * exp(-softplus(delta)).
        d_loss_d_delta = float(-beta * np.exp(-np.logaddexp(0.0, delta)))
        grad = d_loss_d_delta * (g_c - g_r)
    if not math.isfinite(loss) or not math.isfinite(d_loss_d_delta):
        raise NumericError("pair loss is non-finite")
    if not np.all(np.isfinite(grad)):
        raise NumericError("pair gradient is non-finite")

    return PairResult(
        pair_id=pair.pair_id,
        loss=loss,
        delta=delta,
        chosen_score=s_c,
        rejected_score=s_r,
        chosen_ref=r_c,
        rejected_ref=r_r,
        gradient=grad,
    )


def fingerprint_parts(reply: Reply) -> list[bytes]:
    """Canonical byte chunks for one reply's *valid* content."""
    h_arr = np.asarray(reply.h)
    d_size = int(h_arr.shape[1]) if h_arr.ndim == 2 else 0
    valid = _valid_index(np.asarray(reply.mask))
    if valid.size:
        # Exact float64 bytes: any real numeric change (however small) is a
        # content change and must conflict, not dedup silently.
        hv = np.ascontiguousarray(np.asarray(h_arr, dtype=np.float64)[valid])
        tv = np.ascontiguousarray(np.asarray(reply.tokens, dtype=np.int64)[valid])
    else:
        hv = np.zeros((0, d_size), dtype=np.float64)
        tv = np.zeros((0,), dtype=np.int64)
    tokens_head = tv.size.to_bytes(8, "little")
    shape_head = (hv.shape[0].to_bytes(8, "little")
                  + hv.shape[1].to_bytes(8, "little"))
    return [b"reply", shape_head, hv.tobytes(), tokens_head, tv.tobytes()]


def pair_fingerprint(chosen: Reply, rejected: Reply) -> bytes:
    """Deterministic content fingerprint used for retransmission dedup.

    Only *valid* positions (mask == 1) participate: adding, removing or
    changing zero-mask padding is not a content change.  Hidden vectors are
    hashed as exact float64 and token ids as int64, so any genuine numeric
    difference conflicts.  An empty reply has the same canonical encoding
    regardless of input format (JSON, DPC1 float32, DPC1 float64), which is
    what makes cross-format empty-reply retransmission count once.
    """
    h = hashlib.blake2b(digest_size=16)
    for part in fingerprint_parts(chosen):
        h.update(part)
    for part in fingerprint_parts(rejected):
        h.update(part)
    return h.digest()


def gradients_close(a: np.ndarray, b: np.ndarray, rtol: float = 1e-9, atol: float = 1e-12) -> bool:
    return bool(np.allclose(a, b, rtol=rtol, atol=atol))
