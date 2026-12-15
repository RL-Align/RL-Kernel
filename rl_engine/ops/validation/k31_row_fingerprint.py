# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic bit-exact per-row 64-bit tensor fingerprinting for K3.1 trace.

The CUDA path invokes ``rl_engine._C.k31_row_fingerprint`` and
``rl_engine._C.k31_row_fingerprint_diff``. The reference implementation executes
the exact same SplitMix64 32-lane fixed-order fold over raw bytes so that CPU
and CUDA produce identical 64-bit signed int64 hashes bit for bit.
"""

from __future__ import annotations

import ctypes
import struct
from typing import Tuple

import torch

_MASK32 = (1 << 32) - 1
_MASK64 = (1 << 64) - 1
_SM_GAMMA = 0x9E3779B97F4A7C15
_SM_M1 = 0xBF58476D1CE4E5B9
_SM_M2 = 0x94D049BB133111EB
_P0 = 0x85EBCA6B
_P1 = 0xC2B2AE35
_P2 = 0x27D4EB2F
_P3 = 0x165667B1
_C0 = 0x9E3779B9

_DTYPE_TAGS: dict[torch.dtype, int] = {
    torch.uint8: 1,
    torch.int8: 2,
    torch.int16: 3,
    torch.int32: 4,
    torch.int64: 5,
    torch.float16: 6,
    torch.float32: 7,
    torch.float64: 8,
    torch.bool: 9,
    torch.bfloat16: 10,
}
if hasattr(torch, "float8_e4m3fn"):
    _DTYPE_TAGS[torch.float8_e4m3fn] = 11
if hasattr(torch, "float8_e5m2"):
    _DTYPE_TAGS[torch.float8_e5m2] = 12


def _splitmix64(x: int) -> int:
    x = (x + _SM_GAMMA) & _MASK64
    x = ((x ^ (x >> 30)) * _SM_M1) & _MASK64
    x = ((x ^ (x >> 27)) * _SM_M2) & _MASK64
    return (x ^ (x >> 31)) & _MASK64


def _mix_u128(
    s0: int, s1: int, s2: int, s3: int, q0: int, q1: int, q2: int, q3: int
) -> tuple[int, int, int, int]:
    return (
        (((s0 ^ q0) * _P0) + _C0) & _MASK32,
        (((s1 ^ q1) * _P1) + _P0) & _MASK32,
        (((s2 ^ q2) * _P2) + _P1) & _MASK32,
        (((s3 ^ q3) * _P3) + _P2) & _MASK32,
    )


def _u64_to_i64(val: int) -> int:
    val &= _MASK64
    return val - (1 << 64) if val >= (1 << 63) else val


def _canonical_dtype_tag(dtype: torch.dtype) -> int:
    if dtype not in _DTYPE_TAGS:
        raise TypeError(f"Unsupported dtype for k31_row_fingerprint: {dtype}")
    return _DTYPE_TAGS[dtype]


def _raw_bytes(x: torch.Tensor) -> bytes:
    cpu_t = x.detach().contiguous().cpu()
    nbytes = cpu_t.numel() * cpu_t.element_size()
    if nbytes == 0:
        return b""
    buf = (ctypes.c_ubyte * nbytes).from_address(cpu_t.data_ptr())
    return bytes(buf)


def k31_row_fingerprint_reference(x: torch.Tensor) -> torch.Tensor:
    """Pure-Python bit-exact golden reference matching ``_C.k31_row_fingerprint``."""
    if x.dim() < 1:
        raise ValueError("k31_row_fingerprint requires tensor with dim >= 1")
    dtype_tag = _canonical_dtype_tag(x.dtype)
    xc = x.detach().contiguous()
    num_rows = int(xc.size(0))
    if num_rows == 0:
        return torch.empty((0,), dtype=torch.int64, device=x.device)

    row_elems = xc.numel() // num_rows
    row_bytes = row_elems * xc.element_size()
    raw = _raw_bytes(xc)

    num_v16 = row_bytes >> 4
    tail_offset = num_v16 << 4
    tail_bytes = row_bytes - tail_offset

    init_lanes = [
        (
            (0x243F6A88 ^ ((lane * _P0) & _MASK32)) & _MASK32,
            (0x85A308D3 ^ ((lane * _P1) & _MASK32)) & _MASK32,
            (0x13198A2E ^ ((lane * _P2) & _MASK32)) & _MASK32,
            (0x03707344 ^ ((lane * _P3) & _MASK32)) & _MASK32,
        )
        for lane in range(32)
    ]
    base_merged = _splitmix64((dtype_tag ^ ((row_bytes * _SM_GAMMA) & _MASK64)) & _MASK64)

    out_vals: list[int] = []
    for r in range(num_rows):
        row_start = r * row_bytes
        row_end = row_start + row_bytes
        row_view = memoryview(raw)[row_start:row_end]
        lanes = list(init_lanes)

        if num_v16 > 0:
            words = struct.unpack_from(f"<{num_v16 * 4}I", row_view, 0)
            for v in range(num_v16):
                lane = v & 31
                s0, s1, s2, s3 = lanes[lane]
                base_w = v << 2
                lanes[lane] = _mix_u128(
                    s0,
                    s1,
                    s2,
                    s3,
                    words[base_w],
                    words[base_w + 1],
                    words[base_w + 2],
                    words[base_w + 3],
                )

        if tail_bytes > 0:
            t = [0, 0, 0, 0]
            for b in range(tail_bytes):
                t[b >> 2] |= row_view[tail_offset + b] << ((b & 3) * 8)
            t[3] ^= (tail_bytes << 24) & _MASK32
            s0, s1, s2, s3 = lanes[0]
            lanes[0] = _mix_u128(s0, s1, s2, s3, t[0], t[1], t[2], t[3])

        tree = []
        for s0, s1, s2, s3 in lanes:
            lo = s0 | (s1 << 32)
            hi = s2 | (s3 << 32)
            lane_acc = _splitmix64(
                (_splitmix64(lo) ^ ((_splitmix64(hi) * _SM_M1) & _MASK64)) & _MASK64
            )
            tree.append(lane_acc)

        off = 16
        while off > 0:
            nxt = []
            for i in range(off):
                rhs = ((tree[i + off] * _SM_M2) + _SM_GAMMA) & _MASK64
                nxt.append(_splitmix64((tree[i] ^ rhs) & _MASK64))
            tree = nxt
            off >>= 1

        merged = _splitmix64((base_merged ^ tree[0]) & _MASK64)
        out_vals.append(_u64_to_i64(merged))

    return torch.tensor(out_vals, dtype=torch.int64, device=x.device)


def k31_row_fingerprint_diff_reference(
    hash_a: torch.Tensor,
    hash_b: torch.Tensor,
) -> torch.Tensor:
    """Reference diff returning ``int64[2] = [mismatch_count, first_mismatch_row]``."""
    if hash_a.dim() != 1 or hash_b.dim() != 1 or hash_a.shape != hash_b.shape:
        raise ValueError("hash_a and hash_b must be 1D tensors of identical length")
    if hash_a.dtype != torch.int64 or hash_b.dtype != torch.int64:
        raise TypeError("hash_a and hash_b must have dtype torch.int64")
    if hash_a.numel() == 0:
        return torch.tensor([0, -1], dtype=torch.int64, device=hash_a.device)
    neq = hash_a != hash_b
    count = int(neq.sum().item())
    if count == 0:
        return torch.tensor([0, -1], dtype=torch.int64, device=hash_a.device)
    first = int(torch.nonzero(neq, as_tuple=False)[0].item())
    return torch.tensor([count, first], dtype=torch.int64, device=hash_a.device)


def _get_cuda_ext():
    try:
        from rl_engine import _C
    except ImportError:
        return None
    if not hasattr(_C, "k31_row_fingerprint"):
        return None
    return _C


def k31_row_fingerprint(x: torch.Tensor, *, allow_fallback: bool = True) -> torch.Tensor:
    """Compute bit-exact 64-bit per-row fingerprints ``int64[T]``.

    On CUDA, dispatches to ``rl_engine._C.k31_row_fingerprint``. When
    ``allow_fallback=False`` and the CUDA extension is absent on a CUDA tensor,
    raises ``RuntimeError`` (fail closed).
    """
    if x.dim() < 1:
        raise ValueError("k31_row_fingerprint requires tensor with dim >= 1")
    xc = x.detach().contiguous()
    if xc.is_cuda:
        _canonical_dtype_tag(xc.dtype)
        ext = _get_cuda_ext()
        if ext is not None:
            return ext.k31_row_fingerprint(xc)
        if not allow_fallback:
            raise RuntimeError(
                "rl_engine._C.k31_row_fingerprint is unavailable; refusing silent fallback"
            )
    return k31_row_fingerprint_reference(xc)


def k31_row_fingerprint_diff(
    hash_a: torch.Tensor,
    hash_b: torch.Tensor,
    *,
    allow_fallback: bool = True,
) -> Tuple[int, int]:
    """Compare two per-row fingerprint vectors and return ``(mismatch_count, first_row)``."""
    a = hash_a.detach().contiguous()
    b = hash_b.detach().contiguous()
    if a.device != b.device:
        raise ValueError("hash tensors must be on the same device")
    if a.is_cuda and b.is_cuda:
        ext = _get_cuda_ext()
        if ext is not None and hasattr(ext, "k31_row_fingerprint_diff"):
            res = ext.k31_row_fingerprint_diff(a, b)
            return int(res[0].item()), int(res[1].item())
        if not allow_fallback:
            raise RuntimeError(
                "rl_engine._C.k31_row_fingerprint_diff is unavailable; refusing silent fallback"
            )
    res = k31_row_fingerprint_diff_reference(a, b)
    return int(res[0].item()), int(res[1].item())


def tensor_digest_64(x: torch.Tensor, *, allow_fallback: bool = True) -> str:
    """Compute a 16-hex-char deterministic 64-bit digest of an entire tensor."""
    if x.numel() == 0:
        tag = _canonical_dtype_tag(x.dtype)
        return f"{_splitmix64(tag):016x}"
    flat = x.detach().contiguous().reshape(1, -1)
    h = int(k31_row_fingerprint(flat, allow_fallback=allow_fallback)[0].item())
    return f"{h & _MASK64:016x}"
