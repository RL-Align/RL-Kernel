# SPDX-License-Identifier: Apache-2.0
"""Hopper LoRA up projection with one owner per output tile and direct BF16 writeback."""

from inspect import signature

import torch
import triton
import triton.language as tl

try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language.nvidia.hopper import (
        fence_async_shared,
        mbarrier,
        tma,
        warpgroup_mma,
    )
    from triton.experimental.gluon.language.nvidia.hopper.mbarrier import allocate_mbarrier
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor as HopperDescriptor
except ImportError:
    gluon = None

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except ImportError:
    TensorDescriptor = None


def _accepts_call(fn, *args, **kwargs):
    """Check Python-side API differences before entering a launch or CUDA Graph."""
    if not callable(fn):
        return False
    try:
        sig = signature(getattr(fn, "fn", fn))
    except (TypeError, ValueError):
        # Some native APIs do not expose signatures.
        return True
    try:
        sig.bind(*args, **kwargs)
    except TypeError:
        return False
    return True


if gluon is not None and not (
    _accepts_call(getattr(HopperDescriptor, "from_tensor", None), None, None, None)
    and _accepts_call(getattr(mbarrier, "wait", None), None, 0, deps=[])
    and _accepts_call(warpgroup_mma, None, None, None, use_acc=False)
    and _accepts_call(getattr(tma, "async_copy_global_to_shared", None), None, None, None, None)
    and _accepts_call(getattr(tma, "async_copy_shared_to_global", None), None, None, None)
    and _accepts_call(getattr(tma, "store_wait", None), 0)
):
    gluon = None

if not _accepts_call(getattr(TensorDescriptor, "from_tensor", None), None, None):
    TensorDescriptor = None


if gluon is not None:

    @gluon.jit
    def _up_fp32_tma(H, B, Base, Out, scale, N: gl.constexpr):
        pid = gl.program_id(0)
        row = pid // (N // 64) * 64
        col = pid % (N // 64) * 64
        layout: gl.constexpr = gl.NVMMADistributedLayout([3, 0], [4, 1], [16, 64, 16])
        h = gl.allocate_shared_memory(gl.bfloat16, [64, 64], H.layout)
        b = gl.allocate_shared_memory(gl.bfloat16, [64, 64], B.layout)
        base = gl.allocate_shared_memory(gl.float32, [64, 64], Base.layout)

        # One completion barrier covers two BF16 tiles and the FP32 residual.
        ready = allocate_mbarrier()
        mbarrier.init(ready, count=1)
        mbarrier.expect(ready, 64 * 64 * (2 + 2 + 4))
        tma.async_copy_global_to_shared(Base, [row, col], ready, base)
        tma.async_copy_global_to_shared(H, [row, 0], ready, h)
        tma.async_copy_global_to_shared(B, [col, 0], ready, b)
        mbarrier.wait(ready, 0, deps=[h, b, base])
        mbarrier.invalidate(ready)

        # One warpgroup owns the same four consecutive K=16 steps as _up_tma.
        zero = gl.full([64, 64], 0, gl.float32, layout=layout)
        acc = warpgroup_mma(h, b.permute([1, 0]), zero, use_acc=False)
        result = base.load(layout) + acc * scale
        y = gl.allocate_shared_memory(gl.bfloat16, [64, 64], Out.layout, result.to(gl.bfloat16))
        fence_async_shared()
        tma.async_copy_shared_to_global(Out, [row, col], y)
        tma.store_wait(0)

    def _descriptor(t):
        layout = gl.NVMMASharedLayout(128, t.element_size() * 8)
        return HopperDescriptor.from_tensor(t, [64, 64], layout)


@triton.jit
def _up(
    H,
    B,
    B1,
    Base,
    Out,
    s0,
    s1,
    M,
    N: tl.constexpr,
    SPLIT: tl.constexpr,
    SH: tl.constexpr,
    SB: tl.constexpr,
    SY: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    # Adjacent programs reuse the same B tile across several groups of rows.
    pid = tl.program_id(0)
    cols: tl.constexpr = tl.cdiv(N, BN)
    group = pid // (8 * cols)
    first = group * 8
    # M is nonzero. Round up without adding BM - 1 to a potentially large M.
    rows = tl.minimum((M - 1) // BM + 1 - first, 8).to(tl.int32)
    lane = pid % (8 * cols)
    # Keep grid division in 32 bits, then widen before computing coordinates and
    # multiplying by row strides. Strided views can exceed 2**31 at small M.
    i = (first + lane % rows).to(tl.int64) * BM + tl.arange(0, BM)
    tile = (lane // rows).to(tl.int64) * BN
    j = tile + tl.arange(0, BN)
    if SPLIT:
        # Each B uses its own rank columns, weight pointer and alpha.
        if tile >= SPLIT:
            H = H + SH // 2
            B = B1
            col = j - SPLIT
            scale = s1
        else:
            col = j
            scale = s0
    else:
        col = j
        scale = s0
    mask = (i[:, None] < M) & (j[None, :] < N)
    base = tl.load(Base + i[:, None] * SY + j[None, :], mask, 0.0).to(tl.float32)
    k = tl.arange(0, K)
    h = tl.load(H + i[:, None] * SH + k[None, :], i[:, None] < M, 0.0).to(tl.bfloat16)
    w = tl.load(B + col[:, None] * SB + k[None, :], j[:, None] < N, 0.0)
    # A single dot traverses K in order. No split-K, cross-CTA sum, or atomics.
    acc = tl.dot(h, tl.trans(w), out_dtype=tl.float32)
    # Round the FP32 product before the add, including non-power-of-two scales.
    scaled = acc * scale
    tl.store(Out + i[:, None] * N + j[None, :], (base + scaled).to(tl.bfloat16), mask)


@triton.jit
def _up_tma(H, B, Base, Out, scale, N: tl.constexpr):
    # One CTA per complete 64x64 tile. Traverse N first to reuse H across CTAs.
    pid = tl.program_id(0)
    row = pid // (N // 64) * 64
    col = pid % (N // 64) * 64
    h = H.load([row, 0])
    b = B.load([col, 0])
    # Same single ordered K=64 dot as _up. Defer the large base tile so it need
    # not stay live across the matrix multiply. Keep explicit FP32 rounding.
    acc = tl.dot(h, tl.trans(b), out_dtype=tl.float32)
    base = Base.load([row, col]).to(tl.float32)
    result = base + acc * scale
    i = row + tl.arange(0, 64)
    j = col + tl.arange(0, 64)
    tl.store(Out + i[:, None] * N + j[None, :], result.to(tl.bfloat16))


def _use_tma(base, h, b):
    # Small problems do not reliably amortize descriptor setup. Keep the pointer
    # path for those, row tails, strided views and unaligned storage offsets.
    m, n = base.shape
    return (
        b.shape[1] == 64
        and h.dtype == torch.bfloat16
        and m % 64 == n % 64 == 0
        and m * n >= 4096 * 1024
        and m * n < 2**31
        and all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in (base, h, b))
        and torch.cuda.get_device_capability(base.device) == (9, 0)
    )


def up(base, h, b, scale, *, second=None):
    """Input h can be the FP32 output of DeepGEMM. Round at the original BF16 boundary."""
    m, n = base.shape
    k = b.shape[1]
    split = 0
    b1, scale1 = b, scale
    if second is not None:
        b1, scale1 = second
        split = b.shape[0]
        if not split or not b1.shape[0]:
            raise ValueError("empty paired projection")
    if not (
        k in (16, 32, 64)
        and base.dtype in (torch.bfloat16, torch.float32)
        and h.dtype in (torch.bfloat16, torch.float32)
        and h.shape[0] == m
        and (
            (not split and h.shape[1] == k)
            or (split and h.shape[1] == 128 and h.stride(0) == 128 and k == 16)
        )
        and b.shape[0] + (b1.shape[0] if split else 0) == n
        and b1.shape[1] == k
        and b.stride(0) == b1.stride(0)
        and b.dtype == b1.dtype == torch.bfloat16
        and base.is_cuda
        and all(
            t.ndim == 2 and t.device == base.device and t.stride(1) == 1 for t in (base, h, b, b1)
        )
    ):
        raise ValueError("Invalid DSv4 up-projection layout")
    out = torch.empty((m, n), device=base.device, dtype=torch.bfloat16)
    if not m or not n:
        return out
    with torch.cuda.device(base.device):
        if (
            (gluon is not None or TensorDescriptor is not None)
            and not split
            and _use_tma(base, h, b)
        ):
            if base.dtype == torch.float32 and m * n >= 2**25 and gluon is not None:
                _up_fp32_tma[(m // 64 * (n // 64),)](
                    _descriptor(h),
                    _descriptor(b),
                    _descriptor(base),
                    _descriptor(out),
                    float(scale),
                    n,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
                return out
            if TensorDescriptor is not None:
                # Preserve the full base precision. Each descriptor covers one aligned tile.
                _up_tma[(m // 64 * (n // 64),)](
                    TensorDescriptor.from_tensor(h, [64, 64]),
                    TensorDescriptor.from_tensor(b, [64, 64]),
                    TensorDescriptor.from_tensor(base, [64, 64]),
                    out,
                    float(scale),
                    n,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
                return out
        # Fixed dispatch. Small decode tiles minimize inactive rows, wider tiles reuse B.
        if m <= 16 or (k == 16 and n <= 2048):
            bm, bn, warps = 16, 64, 1
        elif m <= 64 or k == 32:
            bm, bn, warps = 32, 64, 2
        elif m <= 256:
            bm, bn, warps = 64, 64, 4
        else:
            bm, bn, warps = 64, 128, 4
        if split and split % bn:
            raise ValueError("Paired output boundary must align to a tile")
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
        _up[grid](
            h,
            b,
            b1,
            base,
            out,
            float(scale),
            float(scale1),
            m,
            n,
            split,
            h.stride(0),
            b.stride(0),
            base.stride(0),
            k,
            bm,
            bn,
            num_warps=warps,
            enable_fp_fusion=False,
        )
        return out
