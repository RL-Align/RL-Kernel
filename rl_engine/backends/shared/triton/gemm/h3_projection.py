# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Fixed-order Triton GEMM for the H3 projection rows (contract ``h3-projection-gemm-v1``).

One program owns one output tile and walks the whole reduction axis in ascending
``BLOCK_K`` steps, accumulating into FP32 registers. There is no split-K, no
stream-K, no atomics, no autotuning and no dependence of the tile shape, the
instruction sequence or the order of the reduction on ``M``, ``N`` or the grid:

* a token's output bytes are independent of how many tokens share the call and of
  its position (``M`` only decides how many programs run, not what each computes);
* a tensor-parallel output shard (a block of whole rows of ``W``) equals the same columns of
  the full product, because ``N`` only selects which tiles exist;
* the reduction axis is always ``K`` in ascending order (``T`` ascending for ``d_weight``).

Arithmetic: BF16 operands use the tensor-core ``tl.dot`` with an FP32 accumulator;
FP32 operands use ``input_precision="ieee"`` (no TF32, no reduced-precision reductions).
The bias is added once in FP32 and the result is rounded once to the output dtype.
``gemm_f32`` is the FP32 (``ieee``) arithmetic for operands of which either may be stored in BF16:
they are widened to FP32 in registers after the load (exact), so its bytes are those of ``gemm``
on FP32 copies of the operands, without the copies.
The accumulation order inside one MMA instruction is the architecture's, so the contract
is bitwise per architecture family (Hopper wgmma, Ampere/Ada mma.sync), not across them;
tile configurations below are fixed per dtype and therefore part of the contract.
"""

from __future__ import annotations

import torch

try:  # pragma: no cover - import guard mirrors the other Triton backends
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover
    HAS_TRITON = False

CONTRACT = "h3-projection-gemm-v1"
# Fixed tile configurations (part of the contract; changing one changes the bytes).
CONFIG_BF16 = dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, num_warps=8, num_stages=3)
CONFIG_FP32 = dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, num_warps=4, num_stages=3)
# FP32 ``ieee`` products with a narrow output (a LoRA ``x A^T``: N = the rank) by row count. The
# FP32 dot lowers to one FMA chain per output element in ascending K, whatever BLOCK_M, BLOCK_N
# and the warps; BLOCK_K stays CONFIG_FP32's, so even the zero-padded K steps are the same. These
# give CONFIG_FP32's bytes (tests/models/minimax_h3/test_h3_parallel_lora.py) and keep a narrow
# output from running on a handful of CTAs: (rows up to, config).
NARROW_FP32 = (
    (1024, dict(BLOCK_M=16, BLOCK_N=32, BLOCK_K=32, num_warps=2, num_stages=3)),
    (8192, dict(BLOCK_M=32, BLOCK_N=64, BLOCK_K=32, num_warps=4, num_stages=3)),
    (None, dict(BLOCK_M=32, BLOCK_N=64, BLOCK_K=32, num_warps=2, num_stages=3)),
)
# The same for an output of few rows and many columns (a LoRA dA: r rows, K columns).
SHORT_FP32 = dict(BLOCK_M=32, BLOCK_N=32, BLOCK_K=32, num_warps=2, num_stages=3)

if HAS_TRITON:

    @triton.jit
    def _projection_kernel(
        a_ptr,
        b_ptr,
        bias_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        HAS_BIAS: tl.constexpr,
        IEEE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BLOCK_K)):
            k_rem = K - k * BLOCK_K
            a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_rem), other=0.0)
            b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_rem) & (offs_n[None, :] < N), other=0.0)
            if IEEE:  # BF16 operands of gemm_f32 are widened here (a no-op for FP32 ones)
                acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="ieee")
            else:
                acc = tl.dot(a, b, acc)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk
        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
            acc = acc + bias[None, :]
        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        tl.store(
            c_ptrs,
            acc.to(c_ptr.dtype.element_ty),
            mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
        )

    @triton.jit
    def _units_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cu,
        stride_cm,
        stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """``_projection_kernel``'s ``IEEE`` program for K-unit ``program_id(2)``: the unit's
        ``K`` columns of A and rows of B, into its own ``(M, N)`` slice of C."""

        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        unit = tl.program_id(2)
        a_ptr += unit * K * stride_ak
        b_ptr += unit * K * stride_bk
        c_ptr += unit * stride_cu
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BLOCK_K)):
            k_rem = K - k * BLOCK_K
            a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_rem), other=0.0)
            b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_rem) & (offs_n[None, :] < N), other=0.0)
            acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="ieee")
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk
        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        tl.store(c_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def available() -> bool:
    return bool(HAS_TRITON and torch.cuda.is_available())


def _require(*tensors: torch.Tensor) -> torch.dtype:
    if not HAS_TRITON:
        raise RuntimeError("triton is required for the H3 projection rows (no cuBLAS fallback)")
    dtype = tensors[0].dtype
    if dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"h3 projection GEMM supports float32 and bfloat16, got {dtype}")
    for t in tensors:
        if not t.is_cuda or t.dtype != dtype or t.device != tensors[0].device:
            raise ValueError("h3 projection GEMM needs same-dtype tensors on one CUDA device")
    return dtype


def gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    a_t: bool = False,
    b_t: bool = False,
) -> torch.Tensor:
    """``C = A @ B (+ bias)`` with reduction in ascending index order.

    ``a`` is ``(M, K)`` (``a_t``: given as ``(K, M)``), ``b`` is ``(K, N)`` (``b_t``: given as
    ``(N, K)``). Operands may be strided; nothing is copied. FP32 accumulate, one rounding.
    """

    dtype = _require(a, b) if bias is None else _require(a, b, bias)
    config = CONFIG_BF16 if dtype == torch.bfloat16 else CONFIG_FP32
    return _launch(a, b, bias, out_dtype or dtype, a_t, b_t, config, ieee=dtype == torch.float32)


def _launch(a, b, bias, out_dtype, a_t, b_t, config, *, ieee):
    if a_t:
        k, m = a.shape
        sam, sak = a.stride(1), a.stride(0)
    else:
        m, k = a.shape
        sam, sak = a.stride(0), a.stride(1)
    if b_t:
        n, kb = b.shape
        sbk, sbn = b.stride(1), b.stride(0)
    else:
        kb, n = b.shape
        sbk, sbn = b.stride(0), b.stride(1)
    if k != kb:
        raise ValueError(f"reduction axes differ: {k} vs {kb}")
    if m == 0 or n == 0 or k == 0:
        raise ValueError("h3 projection GEMM needs non-empty operands")
    c = torch.empty((m, n), device=a.device, dtype=out_dtype)
    grid = (triton.cdiv(m, config["BLOCK_M"]), triton.cdiv(n, config["BLOCK_N"]))
    _projection_kernel[grid](
        a,
        b,
        bias if bias is not None else c,
        c,
        m,
        n,
        k,
        sam,
        sak,
        sbk,
        sbn,
        c.stride(0),
        c.stride(1),
        HAS_BIAS=bias is not None,
        IEEE=ieee,
        BLOCK_M=config["BLOCK_M"],
        BLOCK_N=config["BLOCK_N"],
        BLOCK_K=config["BLOCK_K"],
        num_warps=config["num_warps"],
        num_stages=config["num_stages"],
        # No multiply outside tl.dot: the flag changes no instruction, it guards later edits.
        **({} if torch.version.hip is not None else {"enable_fp_fusion": False}),
    )
    return c


def narrow_fp32_config(rows: int) -> dict:
    """The ``NARROW_FP32`` tiles for an FP32 ``ieee`` product of ``rows`` output rows."""

    for limit, config in NARROW_FP32:
        if limit is None or rows <= limit:
            return config
    raise AssertionError("NARROW_FP32 ends with an unbounded entry")


def gemm_f32(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.float32,
    a_t: bool = False,
    b_t: bool = False,
    config: dict | None = None,
) -> torch.Tensor:
    """``C = A @ B`` in FP32 ``ieee`` arithmetic (``gemm``'s FP32 configuration) for operands
    stored as FP32 or BF16, each widened to FP32 in registers: bitwise ``gemm(a.float(),
    b.float())``. Same layouts and strides as ``gemm``; nothing is copied. ``config``: tiles of
    the same bytes for a narrow output (``narrow_fp32_config``); ``None`` is ``CONFIG_FP32``."""

    if not HAS_TRITON:
        raise RuntimeError("triton is required for the H3 projection rows (no cuBLAS fallback)")
    for t in (a, b):
        if t.dtype not in (torch.float32, torch.bfloat16):
            raise TypeError(f"gemm_f32 takes float32 or bfloat16 operands, got {t.dtype}")
        if not t.is_cuda or t.device != a.device:
            raise ValueError("gemm_f32 needs tensors on one CUDA device")
    return _launch(a, b, None, out_dtype, a_t, b_t, config or CONFIG_FP32, ieee=True)


def linear_forward(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    """``y = x @ W^T (+ bias)`` for ``x (T, K)`` and ``W (N, K)``."""

    return gemm(x, weight, bias=bias, b_t=True)


def linear_backward_input(grad: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``dx = g @ W`` for ``g (T, N)`` and ``W (N, K)``; reduction over ``N`` ascending."""

    return gemm(grad, weight)


def linear_backward_weight(
    grad: torch.Tensor, x: torch.Tensor, *, with_bias: bool
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``dW = g^T @ x`` and ``db = sum_t g`` with the token axis reduced in ascending order."""

    dweight = gemm(grad, x, a_t=True)
    if not with_bias:
        return dweight, None
    ones = torch.ones(grad.shape[0], 1, device=grad.device, dtype=grad.dtype)
    dbias = gemm(grad, ones, a_t=True).reshape(-1)
    return dweight, dbias


def units_gemm_f32(
    a: torch.Tensor, b: torch.Tensor, units: int, *, config: dict | None = None
) -> torch.Tensor:
    """The ``units`` K-units of ``A @ B`` in one launch, FP32 ``ieee``: ``(units, M, N)`` FP32
    whose slice ``i`` is bitwise ``gemm_f32(a[:, unit i], b[unit i], config=config)``.

    ``a`` is ``(M, K)``, ``b`` is ``(K, N)``, each FP32 or BF16 and strided as ``gemm_f32``
    takes them; unit ``i`` is ``K / units`` columns of ``a`` and the same rows of ``b``. Each
    output element is the same FMA chain over its unit's ``K`` as ``gemm_f32``'s, on the same
    tiles; only the unit's base addresses differ.
    """

    if not HAS_TRITON:
        raise RuntimeError("triton is required for the H3 projection rows (no cuBLAS fallback)")
    for t in (a, b):
        if t.dtype not in (torch.float32, torch.bfloat16) or t.dim() != 2:
            raise TypeError(f"units_gemm_f32 takes 2-D float32 or bfloat16 operands, got {t.dtype}")
        if not t.is_cuda or t.device != a.device:
            raise ValueError("units_gemm_f32 needs tensors on one CUDA device")
    m, k = a.shape
    if b.shape[0] != k:
        raise ValueError(f"reduction axes differ: {k} vs {b.shape[0]}")
    if units < 1 or k % units:
        raise ValueError(f"{k} columns do not split into {units} units")
    width, n = k // units, b.shape[1]
    if m == 0 or n == 0 or width == 0:
        raise ValueError("units_gemm_f32 needs non-empty operands")
    config = config or CONFIG_FP32
    c = torch.empty((units, m, n), device=a.device, dtype=torch.float32)
    grid = (triton.cdiv(m, config["BLOCK_M"]), triton.cdiv(n, config["BLOCK_N"]), units)
    _units_kernel[grid](
        a,
        b,
        c,
        m,
        n,
        width,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        c.stride(2),
        BLOCK_M=config["BLOCK_M"],
        BLOCK_N=config["BLOCK_N"],
        BLOCK_K=config["BLOCK_K"],
        num_warps=config["num_warps"],
        num_stages=config["num_stages"],
    )
    return c
