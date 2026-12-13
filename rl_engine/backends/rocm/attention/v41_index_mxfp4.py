# SPDX-License-Identifier: Apache-2.0
"""MXFP4 index keys/queries and batch-invariant index logits shared by actor and rollout.

Codes follow the 1017 reference ``fp4_act_quant``: per 32 values a power-of-two
scale ``2**ceil(log2(max(amax, 6 * 2**-126) / 6))`` stored as an E8M0 exponent,
E2M1 values rounded to nearest even, two per byte with the even index in the
low nibble. ``decode(encode(x))`` equals ``fp4_roundtrip(x)`` bit for bit.

``index_logits`` scores ``sum_h relu(q[t, h] . k[n]) * w[t, h]`` in FP32. Each
32-value block product is an exact integer sum, so it does not depend on the
reduction order; the four blocks of a head and then the heads are added in
index order. A row's logits therefore do not depend on the batch or tile shape.
"""

import torch
import triton
import triton.language as tl

HEAD_DIM = 128
BLOCK = 32


@triton.jit
def _encode(X, C, S, D: tl.constexpr):
    row, block = tl.program_id(0), tl.program_id(1)
    half = tl.arange(0, 16)
    even = tl.load(X + row * D + block * 32 + 2 * half).to(tl.float32)
    odd = tl.load(X + row * D + block * 32 + 2 * half + 1).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(even), 0), tl.max(tl.abs(odd), 0))
    ratio = tl.maximum(amax, 6.0 * (2.0**-126)) * (1.0 / 6.0)
    bits = ratio.to(tl.uint32, bitcast=True)
    exponent = (bits >> 23) + ((bits & 0x7FFFFF) != 0).to(tl.uint32)
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    lo = _nibble(even, scale)
    hi = _nibble(odd, scale)
    tl.store(C + row * (D // 2) + block * 16 + half, (lo | (hi << 4)).to(tl.uint8))
    tl.store(S + row * (D // 32) + block, exponent.to(tl.uint8))


@triton.jit
def _nibble(x, scale):
    v = tl.minimum(tl.abs(x / scale), 6.0)
    code = tl.where(
        v > 5,
        7,
        tl.where(
            v >= 3.5,
            6,
            tl.where(
                v > 2.5,
                5,
                tl.where(
                    v >= 1.75,
                    4,
                    tl.where(v > 1.25, 3, tl.where(v >= 0.75, 2, tl.where(v > 0.25, 1, 0))),
                ),
            ),
        ),
    )
    sign = (x.to(tl.uint32, bitcast=True) >> 31) & 1
    return (code | (sign << 3)).to(tl.uint32)


@triton.jit
def _twice(code):
    """2 * |E2M1 value| with sign: integers in [-12, 12]."""
    m = code & 7
    mag = tl.where(m < 2, m, (2 + (m & 1)) << ((m >> 1) - 1))
    return tl.where((code & 8) != 0, -mag, mag)


@triton.jit
def _pow2(exponent):
    return (exponent.to(tl.uint32) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _value(code, scale):
    """Signed E2M1 value times scale; the sign survives on zero as in the reference cast."""
    mag = (tl.abs(_twice(code)).to(tl.float32) * 0.5) * scale
    return tl.where((code & 8) != 0, -mag, mag)


@triton.jit
def _decode(C, S, Y, D: tl.constexpr):
    row, block = tl.program_id(0), tl.program_id(1)
    half = tl.arange(0, 16)
    byte = tl.load(C + row * (D // 2) + block * 16 + half).to(tl.int32)
    scale = _pow2(tl.load(S + row * (D // 32) + block))
    base = Y + row * D + block * 32 + 2 * half
    tl.store(base, _value(byte & 15, scale).to(tl.bfloat16))
    tl.store(base + 1, _value(byte >> 4, scale).to(tl.bfloat16))


@triton.jit
def _block_values(C, rows, mask, b):
    """[R, 32] twice-values of block b for the given rows of a [*, 64]-byte code matrix."""
    byte = tl.load(
        C + rows[:, None] * 64 + b * 16 + tl.arange(0, 16)[None, :], mask[:, None], other=0
    ).to(tl.int32)
    pair = tl.join(_twice(byte & 15), _twice(byte >> 4))
    return tl.reshape(pair, (rows.shape[0], 32)).to(tl.bfloat16)


@triton.jit
def _logits(QC, QS, KC, KS, W, OUT, T, N, H: tl.constexpr, BT: tl.constexpr, BN: tl.constexpr):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    tm, nm = t < T, n < N
    acc = tl.zeros((BT, BN), tl.float32)
    for h in range(H):
        rows = t * H + h
        head = tl.zeros((BT, BN), tl.float32)
        for b in tl.static_range(4):
            q = _block_values(QC, rows, tm, b)
            k = _block_values(KC, n, nm, b)
            exact = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
            sq = _pow2(tl.load(QS + rows * 4 + b, tm, other=127))
            sk = _pow2(tl.load(KS + n * 4 + b, nm, other=127))
            head = head + exact * sq[:, None] * sk[None, :] * 0.25
        w = tl.load(W + rows, tm, other=0.0)
        acc = acc + tl.maximum(head, 0.0) * w[:, None]
    tl.store(OUT + t[:, None] * N + n[None, :], acc, tm[:, None] & nm[None, :])


def _check_rocm(*tensors):
    for x in tensors:
        if x.device.type != "cuda" or not torch.version.hip:
            raise ValueError("MXFP4 index ops require AMD ROCm tensors")


def encode(x):
    """BF16 [..., 128] -> (uint8 codes [..., 64], uint8 E8M0 exponents [..., 4])."""
    _check_rocm(x)
    if x.dtype != torch.bfloat16 or x.shape[-1] != HEAD_DIM:
        raise ValueError("MXFP4 index encoding takes BF16 [..., 128]")
    flat = x.reshape(-1, HEAD_DIM).contiguous()
    codes = torch.empty(flat.shape[0], HEAD_DIM // 2, dtype=torch.uint8, device=x.device)
    scales = torch.empty(flat.shape[0], HEAD_DIM // BLOCK, dtype=torch.uint8, device=x.device)
    if flat.shape[0]:
        with torch.cuda.device(x.device):
            _encode[(flat.shape[0], HEAD_DIM // BLOCK)](
                flat, codes, scales, HEAD_DIM, enable_fp_fusion=False
            )
    lead = x.shape[:-1]
    return codes.reshape(*lead, HEAD_DIM // 2), scales.reshape(*lead, HEAD_DIM // BLOCK)


def decode(codes, scales):
    _check_rocm(codes, scales)
    flat_c = codes.reshape(-1, HEAD_DIM // 2).contiguous()
    flat_s = scales.reshape(-1, HEAD_DIM // BLOCK).contiguous()
    y = torch.empty(flat_c.shape[0], HEAD_DIM, dtype=torch.bfloat16, device=codes.device)
    if flat_c.shape[0]:
        with torch.cuda.device(codes.device):
            _decode[(flat_c.shape[0], HEAD_DIM // BLOCK)](flat_c, flat_s, y, HEAD_DIM)
    return y.reshape(*codes.shape[:-1], HEAD_DIM)


def index_logits(q_codes, q_scales, k_codes, k_scales, weights, *, tile=(32, 64)):
    """Q [T, H, 64]/[T, H, 4], K [N, 64]/[N, 4], FP32 weights [T, H] -> FP32 [T, N]."""
    _check_rocm(q_codes, q_scales, k_codes, k_scales, weights)
    t, h = weights.shape
    n = k_codes.shape[0]
    if (
        weights.dtype != torch.float32
        or q_codes.shape != (t, h, HEAD_DIM // 2)
        or q_scales.shape != (t, h, HEAD_DIM // BLOCK)
        or k_codes.shape != (n, HEAD_DIM // 2)
        or k_scales.shape != (n, HEAD_DIM // BLOCK)
        or any(x.dtype != torch.uint8 for x in (q_codes, q_scales, k_codes, k_scales))
    ):
        raise ValueError("index_logits got inconsistent MXFP4 shapes or dtypes")
    out = torch.empty(t, n, dtype=torch.float32, device=weights.device)
    if t and n:
        bt, bn = tile
        with torch.cuda.device(weights.device):
            _logits[(triton.cdiv(t, bt), triton.cdiv(n, bn))](
                q_codes.contiguous(),
                q_scales.contiguous(),
                k_codes.contiguous(),
                k_scales.contiguous(),
                weights.contiguous(),
                out,
                t,
                n,
                h,
                bt,
                bn,
                enable_fp_fusion=False,
            )
    return out
