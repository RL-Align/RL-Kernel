# SPDX-License-Identifier: Apache-2.0
"""Shared pieces of the Inkling 2 Mini batch-invariant Triton kernels.

Every kernel in this package follows three rules:

* Fixed launch configuration. Block sizes, warps and stages are constants;
  nothing depends on the number of rows, there is no autotune and no split-K
  inside a per-row reduction. A row's result therefore depends only on that
  row's inputs.
* ``enable_fp_fusion=False``. ptxas must not contract a separate multiply and
  add into FFMA, so elementwise arithmetic rounds exactly like eager PyTorch.
  Bit-critical forward products and folds additionally use ``mul_rn`` /
  ``add_rn`` (inline PTX), which no Triton version can re-associate.
* Transcendentals come from libdevice (``expf``, ``tanhf``, ``logf``,
  ``rsqrtf``) and divisions use ``div_rn``. On B200 these are bit-identical to
  the PyTorch CUDA kernels.

Reductions over tokens (parameter gradients) are split into fixed-size token
chunks and the chunk partials are left-folded in chunk order. They are
deterministic run to run without atomics; the result depends on the token
count, as any sum over tokens does.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Passed to every launch: keep multiply and add as separate roundings.
LAUNCH_OPTS = {"enable_fp_fusion": False}

# Token-chunk size for parameter-gradient reductions.
TOKEN_CHUNK = 1024


def require_cuda(*tensors: torch.Tensor) -> None:
    for tensor in tensors:
        if not tensor.is_cuda:
            raise RuntimeError("Inkling 2 Triton kernels require CUDA tensors")


@triton.jit
def mul_rn(a, b):
    """FP32 ``a * b`` as one PTX ``mul.rn.f32`` per element (operands broadcast).

    Inline assembly is opaque to Triton and LLVM: the product cannot be
    re-associated with a neighbouring multiply or contracted into an FMA.
    Triton 3.8 rewrites ``p * (v * inv)`` (scalar, vector, scalar) for some
    unroll counts, which changed AttnRes bits for exactly five sources; every
    bit-critical forward product goes through this helper instead.

    It also keeps the operation scalar. LLVM's SLP vectorizer otherwise packs
    neighbouring FP32 ops into ``mul.rn.f32x2`` / ``add.rn.f32x2``, and the
    CUDA 13.0 ptxas (V13.0.88, which ``flashinfer`` selects through
    ``TRITON_PTXAS_BLACKWELL_PATH``) contracts such a pair into ``FFMA2``
    despite ``.rn`` and ``--fmad=false``; Triton's bundled ptxas does not.
    Scalar ``.rn`` operations are never contracted by either.
    """
    a, b = tl.broadcast(tl.cast(a, tl.float32), tl.cast(b, tl.float32))
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def add_rn(a, b):
    """FP32 ``a + b`` as one PTX ``add.rn.f32`` per element (see ``mul_rn``)."""
    a, b = tl.broadcast(tl.cast(a, tl.float32), tl.cast(b, tl.float32))
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def one_minus_rn(a):
    """FP32 ``1 - a`` as one PTX ``sub.rn.f32`` per element (see ``mul_rn``)."""
    return tl.inline_asm_elementwise(
        "sub.rn.f32 $0, 0f3F800000, $1;",
        "=r,r",
        [tl.cast(a, tl.float32)],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def tree_sum_rows(x, BM: tl.constexpr, N: tl.constexpr):
    """Adjacent-pair tree over axis 1 of a ``[BM, N]`` tile, N a power of two.

    Equal to ``rl_engine.ops.norm.fixed_tree.fixed_sum_last`` on the row
    zero-padded to N: adding a zero pad is exact, so the padded tree and the
    odd-level-padding tree produce the same bits.
    """
    LOG: tl.constexpr = N.bit_length() - 1
    y = x
    for i in tl.static_range(LOG):
        y = tl.sum(tl.reshape(y, [BM, N >> (i + 1), 2]), axis=2)
    return tl.reshape(y, [BM])


@triton.jit
def _matmul_partial_kernel(
    A,
    B,
    C,
    M,
    N,
    K,
    K_CHUNK,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cs,
    stride_cm,
    stride_cn,
    IEEE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_s = tl.program_id(2)
    rm = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
    rn = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
    rk = tl.arange(0, BK).to(tl.int64)
    k_lo = pid_s * K_CHUNK
    k_hi = tl.minimum(k_lo + K_CHUNK, K)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(k_lo, k_hi, BK):
        kk = k0 + rk
        a = tl.load(
            A + rm[:, None] * stride_am + kk[None, :] * stride_ak,
            mask=(rm[:, None] < M) & (kk[None, :] < k_hi),
            other=0.0,
        )
        b = tl.load(
            B + kk[:, None] * stride_bk + rn[None, :] * stride_bn,
            mask=(kk[:, None] < k_hi) & (rn[None, :] < N),
            other=0.0,
        )
        if IEEE:
            acc = tl.dot(a, b, acc, input_precision="ieee")
        else:
            acc = tl.dot(a, b, acc)
    tl.store(
        C + pid_s.to(tl.int64) * stride_cs + rm[:, None] * stride_cm + rn[None, :] * stride_cn,
        acc.to(C.dtype.element_ty),
        mask=(rm[:, None] < M) & (rn[None, :] < N),
    )


@triton.jit
def _left_fold_kernel(WS, OUT, S, NUMEL, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < NUMEL
    ptr = WS + offs
    acc = tl.load(ptr, mask=mask, other=0.0)
    for _ in range(1, S):
        # 64-bit pointer step: no int32 overflow, and no Triton-only method on a
        # range() variable (mypy types it as int).
        ptr += NUMEL
        acc = acc + tl.load(ptr, mask=mask, other=0.0)
    tl.store(OUT + offs, acc.to(OUT.dtype.element_ty), mask=mask)


_MM_BM, _MM_BN, _MM_BK = 64, 64, 32


def det_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.float32,
    k_chunk: int | None = None,
) -> torch.Tensor:
    """``a @ b`` with FP32 accumulation and a fixed tile/K order.

    ``a`` is ``[M, K]`` and ``b`` is ``[K, N]`` (any strides). Rows of the
    output are independent of M. With ``k_chunk`` the K axis is cut into
    fixed chunks whose FP32 partials are left-folded in order: use it only
    for reductions over tokens (parameter gradients), never per-row outputs.
    FP32 operands use IEEE FP32 products (no TF32).
    """
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("det_matmul expects [M, K] @ [K, N]")
    if a.dtype != b.dtype or a.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError("det_matmul operands must share BF16 or FP32 dtype")
    require_cuda(a, b)
    m, k = a.shape
    n = b.shape[1]
    if k_chunk is None or k_chunk >= k:
        chunks, k_chunk = 1, max(k, 1)
    else:
        if k_chunk % _MM_BK:
            raise ValueError("k_chunk must be a multiple of the K tile")
        chunks = triton.cdiv(k, k_chunk)
    if chunks == 1:
        out = torch.empty((1, m, n), device=a.device, dtype=out_dtype)
    else:
        out = torch.empty((chunks, m, n), device=a.device, dtype=torch.float32)
    if m and n:
        grid = (triton.cdiv(m, _MM_BM), triton.cdiv(n, _MM_BN), chunks)
        _matmul_partial_kernel[grid](
            a,
            b,
            out,
            m,
            n,
            k,
            k_chunk,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            IEEE=a.dtype == torch.float32,
            BM=_MM_BM,
            BN=_MM_BN,
            BK=_MM_BK,
            num_warps=4,
            num_stages=3,
            **LAUNCH_OPTS,
        )
    if chunks == 1:
        return out[0]
    return left_fold(out, out_dtype=out_dtype)


def left_fold(partials: torch.Tensor, *, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Left-fold FP32 ``partials[0] + partials[1] + ...`` along dim 0."""
    if partials.dtype != torch.float32:
        raise TypeError("partials must be FP32")
    partials = partials.contiguous()
    out = torch.empty(partials.shape[1:], device=partials.device, dtype=out_dtype)
    numel = out.numel()
    if numel:
        block = 1024
        _left_fold_kernel[(triton.cdiv(numel, block),)](
            partials, out, partials.shape[0], numel, BLOCK=block, num_warps=4, **LAUNCH_OPTS
        )
    return out


@triton.jit
def _colsum_partial_kernel(X, WS, R, C, ROW_CHUNK, BR: tl.constexpr, BC: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_s = tl.program_id(1)
    cols = pid_c * BC + tl.arange(0, BC)
    r_lo = pid_s * ROW_CHUNK
    r_hi = tl.minimum(r_lo + ROW_CHUNK, R)
    acc = tl.zeros((BR, BC), dtype=tl.float32)
    for r0 in range(r_lo, r_hi, BR):
        rows = r0 + tl.arange(0, BR)
        acc += tl.load(
            X + rows[:, None].to(tl.int64) * C + cols[None, :],
            mask=(rows[:, None] < r_hi) & (cols[None, :] < C),
            other=0.0,
        ).to(tl.float32)
    tl.store(WS + pid_s * C + cols, tl.sum(acc, axis=0), mask=cols < C)


def det_colsum(x: torch.Tensor, *, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Deterministic FP32 sum over dim 0 of a contiguous ``[R, C]`` tensor."""
    require_cuda(x)
    x = x.contiguous()
    r, c = x.shape
    chunks = max(1, triton.cdiv(r, TOKEN_CHUNK))
    ws = torch.empty((chunks, c), device=x.device, dtype=torch.float32)
    if r == 0:
        ws.zero_()
    elif c:
        bc = 128
        _colsum_partial_kernel[(triton.cdiv(c, bc), chunks)](
            x, ws, r, c, TOKEN_CHUNK, BR=32, BC=bc, num_warps=4, **LAUNCH_OPTS
        )
    return left_fold(ws, out_dtype=out_dtype)
