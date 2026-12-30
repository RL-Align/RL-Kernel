# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Batch-invariant token projections with optional bias (Cosmos3 RFC #1476, row 10).

Adapted from the Wan CUDA and autograd implementation by @daii-0818
(#1364, bcc2dde6). Select a backend explicitly so changes in row count or
layout cannot silently change which implementation runs.
"""

from __future__ import annotations

from functools import lru_cache

import torch
from torch import Tensor

from rl_engine.ops.autograd.backward_runtime import record_backward
from rl_engine.reference.gemm.token_linear import validate_token_linear

TRITON_GEMM = "rl_engine.backends.shared.triton.gemm.token_linear._gemm"
QUACK_GEMM = "quack.gemm.gemm"
BIAS_GRAD = "rl_engine.backends.shared.triton.gemm.token_linear._sum_columns"


def _quack_aligned(t: Tensor) -> bool:
    """Quack accepts BF16 matrices with 16-byte aligned rows or columns."""
    row_stride, col_stride = t.stride()
    return t.data_ptr() % 16 == 0 and (
        (col_stride == 1 and row_stride % 8 == 0) or (row_stride == 1 and col_stride % 8 == 0)
    )


def _quack_gemm(a, b, bias, out, transpose_b):
    import quack.gemm as quack

    if not hasattr(quack, "run_gemm_plan"):
        # Older Quack releases use the untuned interface with B in [K, N] order.
        from quack.gemm_interface import gemm

        gemm(a, b.t() if transpose_b else b, out=out, bias=bias, tuned=False)
        return None

    from quack.gemm_config import default_config

    config = default_config(a.device)
    # Smaller, unclustered tiles spread small SM90 projections across more SMs.
    small = config.device_capacity == 9 and out.numel() <= 128 * 64 * 128
    return quack.gemm(
        a,
        b,
        out,
        C=None,
        tile_count_semaphore=None,
        tile_M=64 if small else config.tile_m,
        tile_N=128 if small else config.tile_n,
        cluster_M=1 if small else config.cluster_m,
        cluster_N=config.cluster_n,
        pingpong=config.pingpong,
        is_dynamic_persistent=config.is_dynamic_persistent,
        rowvec_bias=None if bias is None else bias.unsqueeze(0),
        b_kn=not transpose_b,
        split_k=1,
    )


@lru_cache(maxsize=128)
def _bf16_launcher(
    device, m, n, k, a_stride, b_stride, backend, transpose_b, bias_dtype, fixed_tile
):
    """Key on the bias dtype (None for no bias), never on tensors or streams."""
    if backend == "triton":
        from rl_engine.backends.shared.triton.gemm.token_linear import prepare_bf16

        if transpose_b:
            b_stride = b_stride[::-1]
        return prepare_bf16(device, m, n, k, a_stride, b_stride, bias_dtype, fixed_tile)

    import quack.gemm as quack

    plan = None

    def launch(a, b, bias, out):
        nonlocal plan
        # Quack's first call both computes the output and returns the reusable plan.
        if plan is None:
            plan = _quack_gemm(a, b, bias, out, transpose_b)
        else:
            row_bias = None if bias is None else bias.unsqueeze(0)
            quack.run_gemm_plan(plan, a, b, out, None, rowvec_bias=row_bias)

    return launch


def _gemm(
    a: Tensor,
    b: Tensor,
    bias: Tensor | None,
    dtype: torch.dtype,
    backend: str,
    *,
    transpose_b: bool = False,
    fixed_tile: bool = False,
) -> Tensor:
    m, k = a.shape
    n = b.shape[0 if transpose_b else 1]
    if backend == "quack" and n * dtype.itemsize % 16:
        raise ValueError(
            f"token_linear: Quack output row stride must be a multiple of 16 bytes, "
            f"got N={n} ({dtype})"
        )

    cacheable = a.dtype == b.dtype == dtype == torch.bfloat16 and not torch.compiler.is_compiling()
    if cacheable and backend == "triton":
        # Quack operands have already been checked at the call site.
        cacheable = (
            a.data_ptr() % 16 == 0
            and b.data_ptr() % 16 == 0
            and (bias is None or bias.data_ptr() % 16 == 0)
        )
    if cacheable:
        bias_dtype = None if bias is None else bias.dtype
        launch = _bf16_launcher(
            a.get_device(),
            m,
            n,
            k,
            a.stride(),
            b.stride(),
            backend,
            transpose_b,
            bias_dtype,
            fixed_tile,
        )
        out = a.new_empty((m, n))
        launch(a, b, bias, out)
        return out

    if transpose_b:
        b = b.t()
    if backend == "triton":
        from rl_engine.backends.shared.triton.gemm.token_linear import gemm

        return gemm(a, b, bias, dtype, fixed_tile)

    out = a.new_empty((m, n), dtype=dtype)
    _quack_gemm(a, b, bias, out, transpose_b=False)
    return out


class _TokenLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, out_dtype, backend, fixed_tile):
        # Both dX and dW have K columns, even when the inputs have padded strides.
        if (
            backend == "quack"
            and out_dtype == torch.bfloat16
            and (x.requires_grad or weight.requires_grad)
            and x.size(1) % 8
        ):
            raise ValueError(
                f"token_linear: Quack BF16 backward requires K divisible by 8, got K={x.size(1)}"
            )
        ctx.save_for_backward(x, weight)
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.backend = backend
        ctx.fixed_tile = fixed_tile
        return _gemm(x, weight, bias, out_dtype, backend, transpose_b=True, fixed_tile=fixed_tile)

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        # The FP32 output path needs a real IEEE FP32 upstream, including in backward.
        backend = "triton" if dy.dtype == torch.float32 else ctx.backend
        need_dx, need_dw, need_db = ctx.needs_input_grad[:3]
        dx = dw = db = None
        kernels = []
        with torch.cuda.device(x.get_device()):
            if backend == "quack" and (need_dx or need_dw) and not _quack_aligned(dy):
                # A contiguous slice can still start at an unaligned storage offset.
                dy = dy.clone(memory_format=torch.contiguous_format)
            if need_dx:
                dx = _gemm(dy, weight, None, x.dtype, backend, fixed_tile=ctx.fixed_tile)
            if need_dw:
                dw = _gemm(dy.t(), x, None, weight.dtype, backend, fixed_tile=ctx.fixed_tile)
            if dx is not None or dw is not None:
                kernels.append(QUACK_GEMM if backend == "quack" else TRITON_GEMM)
            if need_db:
                from rl_engine.backends.shared.triton.gemm.token_linear import bias_gradient

                db = bias_gradient(dy, ctx.bias_dtype)
                kernels.append(BIAS_GRAD)
        record_backward(
            "token_linear",
            kernel_id="+".join(kernels),
            impl="token_linear_bwd",
            family="quack" if QUACK_GEMM in kernels else "triton",
        )
        return dx, dw, db, None, None, None


def token_linear(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    backend: str = "triton",
    fixed_tile: bool = False,
) -> Tensor:
    """Project BF16 x[..., K] using weight[N, K] and optional BF16/FP32 bias[N].

    fixed_tile keeps the BF16 tile independent of the matrix sizes; Triton only.
    """
    validate_token_linear(x, weight, bias)
    if out_dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("out_dtype must be bfloat16 or float32")
    if fixed_tile and backend == "quack":
        raise ValueError("token_linear: fixed_tile supports only backend='triton'")
    if not x.is_cuda or torch.version.hip is not None:
        raise ValueError("token_linear requires NVIDIA CUDA")
    if backend not in ("triton", "quack"):
        raise ValueError(f"unknown token_linear backend: {backend}")
    device = x.get_device()
    if bias is not None:
        bias = bias.contiguous()
    flat = x if x.ndim == 2 else x.reshape(-1, x.shape[-1])
    if backend == "quack":
        if torch.cuda.get_device_capability(device) not in ((9, 0), (10, 0)):
            raise ValueError("Quack token_linear requires SM90 or SM100")
        if not _quack_aligned(flat) or not _quack_aligned(weight):
            raise ValueError("Quack requires 16-byte aligned row- or column-major operands")
        if bias is not None and bias.data_ptr() % 16:
            raise ValueError("Quack requires a 16-byte aligned bias")
    with torch.cuda.device(device):
        if torch.is_grad_enabled() and (
            x.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad)
        ):
            y = _TokenLinear.apply(flat, weight, bias, out_dtype, backend, fixed_tile)
        else:
            y = _gemm(
                flat, weight, bias, out_dtype, backend, transpose_b=True, fixed_tile=fixed_tile
            )
    return y if x.ndim == 2 else y.view(*x.shape[:-1], weight.shape[0])


class TokenLinearOp:
    """Default CUDA candidate for the WS1 operator harness."""

    __call__ = staticmethod(token_linear)
