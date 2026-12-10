"""Compact streaming binary codec for micro-batches.

The JSON API is convenient for small cases, but the 4096x64 / 512 pairs /
length-512 scenario carries ~128 MiB of hidden vectors per full pass, which
makes nested JSON (Python float objects) impossible under a 128 MiB container
limit.  This codec is read/written incrementally, pair by pair, so the server
never buffers a whole batch and never materialises all hidden vectors at once.

Wire format (little-endian)::

    header : b"DPC1" | u8 version(=1) | u8 dtype_code | u8 reserved | u8 flags
             | u32 num_pairs
    per pair:
        i64 pair_id
        chosen reply:   i32 T | i32 D | T*D floats(dtype) | i32[T] tokens
                        | u8[T] mask
        rejected reply: same

dtype_code: 0 -> float32, 1 -> float64.  Token ids are int32 on the wire.
Masks are raw bytes (one byte per position, 0/1).
"""

from __future__ import annotations

import struct
from typing import BinaryIO

import numpy as np

from .math_core import PairData, Reply, pair_fingerprint

MAGIC = b"DPC1"
VERSION = 1
# Explicit little-endian dtypes so the wire format is architecture independent.
DTYPE_CODES = {0: np.dtype("<f4"), 1: np.dtype("<f8")}
CODE_DTYPES = {np.dtype("<f4"): 0, np.dtype("<f8"): 1,
               np.dtype(np.float32): 0, np.dtype(np.float64): 1}


class BinaryError(ValueError):
    """Raised when a binary payload is truncated or malformed."""


class BinaryReader:
    def __init__(self, stream: BinaryIO):
        self.stream = stream

    def read_exact(self, n: int) -> bytes:
        chunks = []
        remaining = n
        while remaining > 0:
            chunk = self.stream.read(remaining)
            if not chunk:
                raise BinaryError("truncated binary payload")
            if len(chunk) > remaining:  # pragma: no cover - defensive
                chunks.append(chunk[:remaining])
                # Push the over-read bytes back is not possible for a socket
                # file object; callers always size reads exactly, so this
                # branch is unreachable with buffered read(n).
                raise BinaryError("binary reader over-read")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def u8(self) -> int:
        return struct.unpack("<B", self.read_exact(1))[0]

    def u32(self) -> int:
        return struct.unpack("<I", self.read_exact(4))[0]

    def i32(self) -> int:
        return struct.unpack("<i", self.read_exact(4))[0]

    def i64(self) -> int:
        return struct.unpack("<q", self.read_exact(8))[0]

    def array(self, count: int, dtype: np.dtype) -> np.ndarray:
        if count < 0:
            raise BinaryError("negative array count")
        nbytes = count * np.dtype(dtype).itemsize
        raw = self.read_exact(nbytes)
        return np.frombuffer(raw, dtype=dtype).copy()


def read_header(reader: BinaryReader) -> tuple[np.dtype, int]:
    magic = reader.read_exact(4)
    if magic != MAGIC:
        raise BinaryError("bad binary magic (expected DPC1)")
    version = reader.u8()
    if version != VERSION:
        raise BinaryError(f"unsupported binary version {version}")
    code = reader.u8()
    if code not in DTYPE_CODES:
        raise BinaryError(f"unknown dtype code {code}")
    reader.u8()  # reserved
    reader.u8()  # flags
    num_pairs = reader.u32()
    return np.dtype(DTYPE_CODES[code]), num_pairs


def read_reply(reader: BinaryReader, dtype: np.dtype, v_size: int, d_size: int, where: str) -> Reply:
    t = reader.i32()
    d = reader.i32()
    if t < 0 or d < 0:
        raise BinaryError(f"{where}: negative sequence/dim")
    if d != d_size:
        raise BinaryError(f"{where}: hidden dim {d} != step weight D={d_size}")
    h = reader.array(t * d, dtype).reshape(t, d) if t > 0 else np.zeros((0, d_size), dtype=dtype)
    tokens = reader.array(t, np.dtype("<i4")).astype(np.int64)
    mask = np.frombuffer(reader.read_exact(t), dtype=np.uint8).copy() if t > 0 else np.zeros(0, dtype=np.uint8)
    if tokens.size != t or mask.size != t:
        raise BinaryError(f"{where}: token/mask length mismatch")
    if np.any(tokens < 0) or np.any(tokens >= v_size):
        bad = int(tokens[(tokens < 0) | (tokens >= v_size)][0]) if t else -1
        raise BinaryError(f"{where}: word id {bad} out of vocabulary V={v_size}")
    if np.any((mask != 0) & (mask != 1)):
        raise BinaryError(f"{where}: mask entries must be 0 or 1")
    if not np.all(np.isfinite(h)):
        raise BinaryError(f"{where}: hidden vectors contain NaN/Inf")
    return Reply(h=h, tokens=tokens, mask=mask)


def read_pair(reader: BinaryReader, dtype: np.dtype, v_size: int, d_size: int) -> PairData:
    pair_id = reader.i64()
    chosen = read_reply(reader, dtype, v_size, d_size, f"pair {pair_id} chosen")
    rejected = read_reply(reader, dtype, v_size, d_size, f"pair {pair_id} rejected")
    fp = pair_fingerprint(chosen, rejected)
    return PairData(pair_id=pair_id, key=pair_id, chosen=chosen, rejected=rejected, fingerprint=fp)


def encode_batch(pairs: list[dict], dtype: str | np.dtype = np.float32) -> bytes:
    """Encode a list of pair dicts for tests/clients.

    Each pair dict: ``{"pair_id": int, "chosen": Reply-like, "rejected": ...}``
    where a reply may be a :class:`Reply` or ``(h, tokens, mask)`` arrays.
    """
    dt = np.dtype(dtype)
    code = CODE_DTYPES[dt]
    out = bytearray()
    out += MAGIC
    out += struct.pack("<BBBB", VERSION, code, 0, 0)
    out += struct.pack("<I", len(pairs))
    for p in pairs:
        pid = int(p["pair_id"])
        out += struct.pack("<q", pid)
        for role in ("chosen", "rejected"):
            r = p[role]
            if isinstance(r, Reply):
                h, tokens, mask = r.h, r.tokens, r.mask
            else:
                h, tokens, mask = r
            h = np.asarray(h, dtype=dt)
            tokens = np.asarray(tokens, dtype=np.int64)
            mask = np.asarray(mask, dtype=np.uint8)
            t, d = h.shape
            out += struct.pack("<ii", t, d)
            out += np.ascontiguousarray(h).tobytes()
            out += np.ascontiguousarray(tokens, dtype="<i4").tobytes()
            out += np.ascontiguousarray(mask).tobytes()
    return bytes(out)
