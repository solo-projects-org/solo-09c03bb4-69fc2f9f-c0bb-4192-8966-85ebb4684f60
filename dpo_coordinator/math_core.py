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
* For one preference pair with chosen ``c`` and rejected ``r`` and a frozen
  reference weight ``W_ref``::

      Delta = (S_c(W) - S_c(W_ref)) - (S_r(W) - S_r(W_ref))
      L     = beta * softplus(-Delta) = beta * (-log sigmoid(Delta))

  i.e. beta is an outer multiplier on the negative-log-sigmoid of the
  relative-reference margin, exactly as specified.
* A step commit averages the per-pair gradients over the *declared* pair set
  and applies plain gradient descent with the step learning rate::

      W_new = W - lr * (1/N) * sum_p grad L_p

All heavy linear algebra is chunked over positions so that the
``(chunk, V)`` logits/softmax buffers stay small even for V=4096 and long
sequences; gradients are accumulated in float64.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np

# Positions processed per matmul/softmax chunk.  The scale scenario has
# length 512, so a 1024 chunk covers a whole reply in one GEMM; for longer
# sequences it still bounds the temporary buffers.  With V=4096 and float32
# each (chunk, V) temporary is ~8-16 MiB.
_CHUNK = 1024

# Precision used for the chunked logits/softmax/GEMM work.  The canonical
# weights and the accumulated score/gradient stay float64; float32 compute is
# ~2x faster and stays far inside the 1e-5 acceptance tolerance (and is the
# usual PyTorch default).  Tests may override this module global (the finite
# difference check runs in float64).
COMPUTE_DTYPE: np.dtype = np.dtype(np.float32)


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


def score_and_grad(
    w: np.ndarray,
    reply: Reply,
) -> tuple[float, np.ndarray]:
    """Return ``(S, dS/dW)`` for one reply.

    ``dS/dW`` has shape ``(V, D)`` and is accumulated chunk by chunk::

        dS/dW[v, d] = sum_j (1[t_j = v] - softmax(z_j)[v]) * h_j[d]
    """
    w = np.asarray(w, dtype=np.float64)
    v_size, d_size = w.shape
    wc = np.asarray(w, dtype=COMPUTE_DTYPE)
    tokens = np.asarray(reply.tokens, dtype=np.int64)
    mask = np.asarray(reply.mask)
    h_all = np.asarray(reply.h)

    valid = _valid_index(mask)
    grad = np.zeros((v_size, d_size), dtype=np.float64)
    score = 0.0
    if valid.size == 0:
        return 0.0, grad

    for start in range(0, valid.size, _CHUNK):
        idx = valid[start : start + _CHUNK]
        hc = np.asarray(h_all[idx], dtype=COMPUTE_DTYPE)        # (n, D)
        tc = tokens[idx]
        z = hc @ wc.T                                            # (n, V)

        # Stable log-softmax.
        zmax = z.max(axis=1, keepdims=True)
        exp_z = np.exp(z - zmax)
        sum_exp = exp_z.sum(axis=1, keepdims=True)
        lse = zmax + np.log(sum_exp)

        rows = np.arange(z.shape[0])
        logp_t = z[rows, tc] - lse[:, 0]
        score += float(logp_t.sum(dtype=np.float64))

        # softmax(z) and its Jacobian contribution dS/dZ.
        # d log p_t / d z_v = 1[v = t] - softmax(z)_v.
        probs = exp_z / sum_exp                                 # (n, V)
        d_score_d_z = -probs
        d_score_d_z[rows, tc] += 1.0                           # one-hot(t) - p

        # dS/dW = (dS/dZ)^T @ H ; accumulated into the float64 gradient.
        grad += d_score_d_z.T @ hc

    return score, grad


def response_score(w: np.ndarray, reply: Reply) -> float:
    """Forward-only reply score against ``w`` (used for reference weights)."""
    w = np.asarray(w, dtype=np.float64)
    wc = np.asarray(w, dtype=COMPUTE_DTYPE)
    tokens = np.asarray(reply.tokens, dtype=np.int64)
    mask = np.asarray(reply.mask)
    h_all = np.asarray(reply.h)

    valid = _valid_index(mask)
    total = 0.0
    if valid.size == 0:
        return 0.0

    for start in range(0, valid.size, _CHUNK):
        idx = valid[start : start + _CHUNK]
        hc = np.asarray(h_all[idx], dtype=COMPUTE_DTYPE)
        tc = tokens[idx]
        z = hc @ wc.T
        zmax = z.max(axis=1, keepdims=True)
        lse = zmax + np.log(np.exp(z - zmax).sum(axis=1, keepdims=True))
        rows = np.arange(z.shape[0])
        total += float((z[rows, tc] - lse[:, 0]).sum(dtype=np.float64))
    return total


def pair_loss_and_grad(
    w_cur: np.ndarray,
    w_ref: np.ndarray,
    pair: PairData,
    beta: float,
) -> PairResult:
    """Compute the DPO pair loss and its gradient w.r.t. ``w_cur``."""
    s_c, g_c = score_and_grad(w_cur, pair.chosen)
    s_r, g_r = score_and_grad(w_cur, pair.rejected)
    r_c = response_score(w_ref, pair.chosen)
    r_r = response_score(w_ref, pair.rejected)

    delta = (s_c - r_c) - (s_r - r_r)

    # L = beta * softplus(-delta);  softplus(x) = log(1 + exp(x)).
    loss = float(beta * np.logaddexp(0.0, -delta))

    # dL/dDelta = -beta * sigmoid(-delta) = -beta * exp(-softplus(delta)).
    d_loss_d_delta = float(-beta * np.exp(-np.logaddexp(0.0, delta)))

    grad = d_loss_d_delta * (g_c - g_r)

    return PairResult(
        pair_id=pair.pair_id,
        loss=loss,
        delta=float(delta),
        chosen_score=s_c,
        rejected_score=s_r,
        chosen_ref=r_c,
        rejected_ref=r_r,
        gradient=grad,
    )


def pair_fingerprint(chosen: Reply, rejected: Reply) -> bytes:
    """Deterministic content fingerprint used for retransmission dedup.

    The arrays are canonicalised to float64/int64/uint8 so that semantically
    identical payloads always hash the same way; any real content difference
    (including a changed token or mask) changes the digest.
    """
    h = hashlib.blake2b(digest_size=16)
    for reply in (chosen, rejected):
        hv = np.ascontiguousarray(np.asarray(reply.h, dtype=np.float64))
        tv = np.ascontiguousarray(np.asarray(reply.tokens, dtype=np.int64))
        mv = np.ascontiguousarray(np.asarray(reply.mask, dtype=np.uint8))
        h.update(b"reply")
        h.update(str(hv.shape).encode())
        h.update(hv.tobytes())
        h.update(str(tv.shape).encode())
        h.update(tv.tobytes())
        h.update(mv.tobytes())
    return h.digest()


def gradients_close(a: np.ndarray, b: np.ndarray, rtol: float = 1e-9, atol: float = 1e-12) -> bool:
    return bool(np.allclose(a, b, rtol=rtol, atol=atol))
