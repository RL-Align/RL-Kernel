# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Fixed-tile SM90 projections and device-side dispatch sorting for Kimi-K3.1."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor

from rl_engine.contracts.operators.latent_moe import (
    RMS_NORM_EPS,
    SITU_BETA,
    SITU_LINEAR_BETA,
    LatentMoEContractError,
)
from rl_engine.kernels.ops.cuda.moe.k31_combine import k31_moe_combine_cuda
from rl_engine.ops.activation.situ_glu import SITU_PROFILES
from rl_engine.ops.activation.situ_glu import situ_glu as _situ_glu
from rl_engine.ops.autograd.canonical_backward import CanonicalBackwardSession, CanonicalRowOrder

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError as exc:
    if exc.name != "triton":
        raise
    triton = None  # type: ignore[assignment]


def dispatch_order(experts: Tensor, keys: Tensor) -> tuple[Tensor, Tensor]:
    """Two stable device sorts avoid combining an expert ID with a 63-bit key."""
    by_key = torch.argsort(keys, stable=True)
    by_expert = torch.argsort(experts.index_select(0, by_key), stable=True)
    return by_key.index_select(0, by_expert), by_key


if triton is not None:

    @triton.jit(do_not_specialize=["m", "k"])
    def _gemm(
        a,
        b,
        c,
        m,
        n: tl.constexpr,
        k,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        FULL_TILES: tl.constexpr = False,
    ):
        tile = tl.program_id(0)
        n_tiles = tl.cdiv(n, BLOCK_N)
        # Reuse the same weight tiles across up to eight adjacent row tiles.
        group_m: tl.constexpr = 8
        first_m = tile // (group_m * n_tiles) * group_m
        group_rows = tl.minimum(tl.cdiv(m, BLOCK_M) - first_m, group_m)
        in_group = tile % (group_m * n_tiles)
        row = (first_m + in_group % group_rows) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        col = in_group // group_rows * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        inner = tl.arange(0, BLOCK_K).to(tl.int64)
        a_tile = a + row[:, None] * stride_am + inner[None, :] * stride_ak
        b_tile = b + inner[:, None] * stride_bk + col[None, :] * stride_bn

        accum = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        for block in range(tl.cdiv(k, BLOCK_K)):
            # All K3.1 projections span full N and K tiles. Only arbitrary
            # reduction lengths (e.g. dW) need the inner mask. Removing it
            # lets the compiler pipeline vectorized loads on Hopper.
            if FULL_TILES:
                lhs = tl.load(a_tile, row[:, None] < m, other=0)
                rhs = tl.load(b_tile)
            else:
                valid = tl.cast(block, tl.int64) * BLOCK_K + inner < k
                lhs = tl.load(a_tile, (row[:, None] < m) & valid[None, :], other=0)
                rhs = tl.load(b_tile, valid[:, None] & (col[None, :] < n), other=0)
            accum = tl.dot(lhs, rhs, accum, input_precision="ieee")
            a_tile += tl.full((), BLOCK_K, tl.int64) * stride_ak
            b_tile += tl.full((), BLOCK_K, tl.int64) * stride_bk

        tl.store(
            c + row[:, None] * n + col[None, :], accum, (row[:, None] < m) & (col[None, :] < n)
        )


def require_sm90(device: torch.device) -> None:
    if (
        device.type != "cuda"
        or torch.version.hip is not None
        or torch.cuda.get_device_capability(device) != (9, 0)
    ):
        raise LatentMoEContractError("strict latent MoE projections require NVIDIA Hopper SM90")
    if triton is None:
        raise LatentMoEContractError("strict latent MoE projections require Triton")


def matmul(a: Tensor, b: Tensor) -> Tensor:
    """BF16 operands, one full FP32 accumulation per output tile, one BF16 store."""
    # Triton reads raw storage, including when a strided view carries a lazy sign.
    a, b = a.resolve_neg(), b.resolve_neg()
    m, k = a.shape
    n = b.shape[1]
    if k == 0:
        return a.new_zeros((m, n))
    result = a.new_empty((m, n))
    if m:
        block_m, block_n, block_k = 64, 128, 64
        with torch.cuda.device(a.device):
            _gemm[(triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)](
                a,
                b,
                result,
                m,
                n,
                k,
                *a.stride(),
                *b.stride(),
                block_m,
                block_n,
                block_k,
                FULL_TILES=k % block_k == 0 and n % block_n == 0,
            )
    return result


@dataclass(frozen=True)
class ParameterReduction:
    session: CanonicalBackwardSession | None
    parameter_id: str | None
    slot: int | None
    order: CanonicalRowOrder | None = None
    empty_in_session: bool = False
    fixed_size: bool = False


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, reduction):
        ctx.save_for_backward(x, weight)
        ctx.reduction = reduction
        return matmul(x, weight.t())

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        dx = matmul(dy, weight) if ctx.needs_input_grad[0] else None
        dw = None
        if ctx.needs_input_grad[1]:

            def reducer(rows: Tensor, grads: Tensor) -> Tensor:
                return matmul(grads.t(), rows)

            reduction = ctx.reduction
            if reduction is None:
                dw = reducer(x, dy)
            elif reduction.empty_in_session:
                assert reduction.session is not None and reduction.parameter_id is not None
                dw = (
                    None
                    if reduction.parameter_id in reduction.session.uses
                    else torch.zeros_like(weight)
                )
            elif reduction.session is None:
                assert reduction.order is not None
                dw = reducer(reduction.order.select(x), reduction.order.select(dy))
            else:
                assert reduction.parameter_id is not None and reduction.slot is not None
                dw = reduction.session.submit_linear(
                    reduction.parameter_id,
                    reduction.slot,
                    x,
                    dy,
                    reducer,
                    fixed_size=reduction.fixed_size,
                )
        return dx, dw, None


def linear(x: Tensor, weight: Tensor, reduction: ParameterReduction | None) -> Tensor:
    return cast(Tensor, _Linear.apply(x, weight, reduction))


# The native RMSNorm kernels compute row * H in signed int32. Bound each launch
# even when the loaded extension predates this operator. Only row-local work
# is chunked, so dgamma is still reduced once over the entire logical batch.
_RMSNORM_MAX_ELEMENTS = torch.iinfo(torch.int32).max


def _rmsnorm_chunks(x: Tensor) -> Iterator[slice]:
    rows = _RMSNORM_MAX_ELEMENTS // x.shape[1]
    for start in range(0, x.shape[0], rows):
        yield slice(start, start + rows)


class _RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, reduction):
        from rl_engine.backends.extension import _C

        # The native op multiplies by its weight before the BF16 store.
        # Use a unit weight to round the normalized value first, as in HF.
        unit = torch.ones_like(weight)
        with torch.cuda.device(x.device):
            if 0 < x.numel() <= _RMSNORM_MAX_ELEMENTS:
                y, rstd = _C.rmsnorm_forward(x, unit, RMS_NORM_EPS)
            else:
                y = torch.empty_like(x)
                rstd = x.new_empty((x.shape[0],), dtype=torch.float32)
                for chunk in _rmsnorm_chunks(x):
                    yc, rc = _C.rmsnorm_forward(x[chunk], unit, RMS_NORM_EPS)
                    y[chunk].copy_(yc)
                    rstd[chunk].copy_(rc)
                    del yc, rc
        ctx.save_for_backward(x, weight, rstd, y if ctx.needs_input_grad[1] else None)
        ctx.reduction = reduction
        return y * weight

    @staticmethod
    def backward(ctx, dy):
        from rl_engine.backends.extension import _C
        from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32

        x, weight, rstd, normalized = ctx.saved_tensors
        dy = dy.resolve_neg().contiguous()
        dx, dw = None, None
        with torch.cuda.device(x.device):
            if ctx.needs_input_grad[0]:
                unit = torch.ones_like(weight)
                if 0 < x.numel() <= _RMSNORM_MAX_ELEMENTS:
                    dx = _C.rmsnorm_backward_dx(dy * weight, x, unit, rstd)
                else:
                    dx = torch.empty_like(x)
                    for chunk in _rmsnorm_chunks(x):
                        dx[chunk].copy_(
                            _C.rmsnorm_backward_dx(dy[chunk] * weight, x[chunk], unit, rstd[chunk])
                        )
            if ctx.needs_input_grad[1]:
                # Differentiate the BF16 product before the canonical FP32 fold.
                rows = (dy * normalized).float()

                def reducer(ordered: Tensor) -> Tensor:
                    if ordered.shape[0] == 0:
                        return torch.zeros_like(weight)
                    return reduce_rows_fp32(ordered).to(weight.dtype)

                reduction = ctx.reduction
                if reduction is None:
                    dw = reducer(rows)
                elif reduction.empty_in_session:
                    assert reduction.session is not None and reduction.parameter_id is not None
                    dw = (
                        None
                        if reduction.parameter_id in reduction.session.uses
                        else torch.zeros_like(weight)
                    )
                elif reduction.session is None:
                    assert reduction.order is not None
                    dw = reducer(reduction.order.select(rows))
                else:
                    assert reduction.parameter_id is not None and reduction.slot is not None
                    dw = reduction.session.submit_rows(
                        reduction.parameter_id,
                        reduction.slot,
                        rows,
                        reducer,
                        fixed_size=reduction.fixed_size,
                    )
        return dx, dw, None


def rmsnorm(x: Tensor, weight: Tensor, reduction: ParameterReduction | None) -> Tensor:
    from rl_engine.backends.extension import _C

    if not hasattr(_C, "rmsnorm_forward") or not hasattr(_C, "rmsnorm_backward_dx"):
        raise LatentMoEContractError("strict latent RMSNorm requires the CUDA RMSNorm extension")
    return cast(
        Tensor,
        _RMSNorm.apply(x.resolve_neg().contiguous(), weight.resolve_neg().contiguous(), reduction),
    )


def situ_glu(packed: Tensor) -> Tensor:
    """One CUDA arithmetic profile for dense, shared and routed activations."""
    return _situ_glu(
        packed.resolve_neg().contiguous(),
        beta=SITU_BETA,
        linear_beta=SITU_LINEAR_BETA,
        impl="cuda",
    )


def situ_glu_backend() -> str:
    return SITU_PROFILES["cuda"]


def combine_slots(rows: Tensor, inv: Tensor) -> Tensor:
    """Read each returned row once in ascending slot order, with no FP32 row buffer."""
    # A scalar or one-row upstream gradient (for example, rows.sum()) can
    # share one aligned row. Preserve its zero row stride through resolve_neg.
    broadcast = rows.stride(0) == 0 and len(rows) > 1
    count = len(rows)
    rows = (rows[:1] if broadcast else rows).resolve_neg()
    # The shared combine vectorizes eight BF16 elements per load. An offset
    # contiguous slice can be misaligned even after calling contiguous().
    if rows.stride(1) != 1 or rows.stride(0) % 8 or rows.data_ptr() % 16:
        rows = rows.clone(memory_format=torch.contiguous_format)
    if broadcast:
        rows = rows.expand(count, -1)
    return k31_moe_combine_cuda(rows, inv, out_dtype=torch.bfloat16)
