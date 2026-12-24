# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Triton forward for the soft-capped selected-token linear log-prob.

The forward emits one FP32 ``(max, non-target sumexp, target_z)`` partial per canonical
128-column vocabulary tile and merges the partials in ascending tile order.
The shared BF16 GPU backward reuses the fixed-order Triton GEMM kernel
and native PyTorch softcap VJP; it is not a fused backward kernel.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice

from rl_engine.reference.logprob.softcap_linear_logp import (
    CANONICAL_VOCAB_TILE,
    INTERNAL_VOCAB_TILE,
    _validate_shapes,
    chunked_softcap_linear_logp_backward,
)

_BLOCK_N = 64
_BLOCK_V = INTERNAL_VOCAB_TILE
_BLOCK_D = 32
_TILE_V = CANONICAL_VOCAB_TILE
_SUBTILES = _TILE_V // _BLOCK_V
_MERGE_BLOCK_N = 256
CONTRACT_VERSION = "triton-lm-head-softcap-logprob-bf16-target-excluded-v3"


@triton.jit
def _halves_sum64(x, BLOCK_N: tl.constexpr):
    x = tl.sum(tl.reshape(x, (BLOCK_N, 2, 32)), axis=1)
    x = tl.sum(tl.reshape(x, (BLOCK_N, 2, 16)), axis=1)
    x = tl.sum(tl.reshape(x, (BLOCK_N, 2, 8)), axis=1)
    x = tl.sum(tl.reshape(x, (BLOCK_N, 2, 4)), axis=1)
    x = tl.sum(tl.reshape(x, (BLOCK_N, 2, 2)), axis=1)
    x = tl.sum(tl.reshape(x, (BLOCK_N, 2, 1)), axis=1)
    return tl.reshape(x, (BLOCK_N,))


@triton.jit
def _softcap_partial_kernel(
    h_ptr,
    w_ptr,
    b_ptr,
    t_ptr,
    part_max_ptr,
    part_sum_ptr,
    part_zt_ptr,
    N,
    D,
    V,
    multiplier,
    cap,
    stride_hn,
    stride_hd,
    stride_wv,
    stride_wd,
    HAS_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TILE_V: tl.constexpr,
    SUBTILES: tl.constexpr,
    projection_ptr=None,
):
    pid = tl.program_id(0)
    tile = tl.program_id(1)
    rows = pid.to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = rows < N
    target = tl.load(t_ptr + rows, mask=row_mask, other=0)
    col_base = tile.to(tl.int64) * TILE_V

    run_max = tl.full((BLOCK_N,), float("-inf"), tl.float32)
    run_sum = tl.zeros((BLOCK_N,), tl.float32)
    run_zt = tl.zeros((BLOCK_N,), tl.float32)

    for sub in range(0, SUBTILES):
        v0 = col_base + sub * BLOCK_V
        vcols = v0.to(tl.int64) + tl.arange(0, BLOCK_V)
        vmask = vcols < V

        acc = tl.zeros((BLOCK_N, BLOCK_V), tl.float32)
        for d0 in range(0, D, BLOCK_D):
            offs_d = d0 + tl.arange(0, BLOCK_D)
            d_mask = offs_d < D
            h = tl.load(
                h_ptr + rows[:, None] * stride_hn + offs_d[None, :] * stride_hd,
                mask=row_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            w = tl.load(
                w_ptr + vcols[:, None] * stride_wv + offs_d[None, :] * stride_wd,
                mask=vmask[:, None] & d_mask[None, :],
                other=0.0,
            )
            # Carry the accumulator through each MMA, as the CUDA kernel does.
            acc = tl.dot(h, tl.trans(w), acc, input_precision="ieee")

        if HAS_BIAS:
            acc += tl.load(b_ptr + vcols, mask=vmask, other=0.0).to(tl.float32)[None, :]

        # Five BF16 stores in the pinned model; float32 remains the arithmetic accumulator.
        projected = acc.to(tl.bfloat16).to(tl.float32)
        if projection_ptr is not None:
            tl.store(
                projection_ptr + rows[:, None] * V + vcols[None, :],
                projected,
                mask=row_mask[:, None] & vmask[None, :],
            )
        scaled = (projected * multiplier).to(tl.bfloat16).to(tl.float32)
        normalized = tl.div_rn(scaled, cap).to(tl.bfloat16).to(tl.float32)
        squashed = libdevice.tanh(normalized).to(tl.bfloat16).to(tl.float32)
        z = (squashed * cap).to(tl.bfloat16).to(tl.float32)
        is_target = (vcols[None, :] == target[:, None]) & vmask[None, :]
        run_zt += tl.sum(tl.where(is_target, z, 0.0), axis=1)
        z = tl.where(vmask[None, :], z, float("-inf"))

        tile_max = tl.max(z, axis=1)
        new_max = tl.maximum(run_max, tile_max)
        other_exp = tl.where(is_target, 0.0, libdevice.exp(z - new_max[:, None]))
        run_sum = run_sum * libdevice.exp(run_max - new_max) + _halves_sum64(other_exp, BLOCK_N)
        run_max = new_max

    index = tile.to(tl.int64) * N + rows
    tl.store(part_max_ptr + index, run_max, mask=row_mask)
    tl.store(part_sum_ptr + index, run_sum, mask=row_mask)
    tl.store(part_zt_ptr + index, run_zt, mask=row_mask)


@triton.jit
def _softcap_merge_kernel(
    part_max_ptr,
    part_sum_ptr,
    part_zt_ptr,
    logp_ptr,
    lse_ptr,
    N,
    n_tiles,
    tile_stride,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid.to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = rows < N
    rows64 = rows.to(tl.int64)

    global_max = tl.full((BLOCK_N,), float("-inf"), tl.float32)
    for tile in tl.range(0, n_tiles, loop_unroll_factor=16):
        global_max = tl.maximum(
            global_max,
            tl.load(
                part_max_ptr + tl.cast(tile, tl.int64) * tile_stride + rows64,
                mask=row_mask,
                other=float("-inf"),
            ),
        )

    other_sum = tl.zeros((BLOCK_N,), tl.float32)
    target_z = tl.zeros((BLOCK_N,), tl.float32)
    for tile in tl.range(0, n_tiles, loop_unroll_factor=16):
        base = rows64 + tl.cast(tile, tl.int64) * tile_stride
        pm = tl.load(part_max_ptr + base, mask=row_mask, other=float("-inf"))
        ps = tl.load(part_sum_ptr + base, mask=row_mask, other=0.0)
        pz = tl.load(part_zt_ptr + base, mask=row_mask, other=0.0)
        other_sum = other_sum + ps * libdevice.exp(pm - global_max)
        target_z = target_z + pz

    # log1p retains the small tail when the selected probability is nearly one.
    relative_tail = other_sum * libdevice.exp(global_max - target_z)
    logp = tl.where(other_sum == 0.0, 0.0, -libdevice.log1p(relative_tail))
    lse = global_max + libdevice.log(other_sum + libdevice.exp(target_z - global_max))
    tl.store(logp_ptr + rows, logp, mask=row_mask)
    tl.store(lse_ptr + rows, lse, mask=row_mask)


def triton_softcap_linear_logp_partials(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    target_ids: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    cap: float,
    multiplier: float,
    _shard_targets: bool = False,
    _projections: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if hidden.device.type != "cuda":
        raise RuntimeError(
            "triton softcap_linear_logp requires a GPU tensor "
            f"(CUDA / ROCm), got device '{hidden.device}'."
        )
    if hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError("Triton softcap_linear_logp requires bfloat16 hidden and weight")
    multiplier, cap = _validate_shapes(
        hidden, weight, target_ids, bias, multiplier, cap, check_target_range=not _shard_targets
    )
    hidden_2d = hidden.reshape(-1, hidden.size(-1)).contiguous()
    weight_c = weight.contiguous() if hidden_2d.size(0) else weight
    target_1d = target_ids.reshape(-1).to(device=hidden_2d.device, dtype=torch.int64).contiguous()
    bias_t = bias.contiguous() if bias is not None else hidden_2d
    n, d = hidden_2d.shape
    vocab = weight_c.size(0)
    n_tiles = (vocab + _TILE_V - 1) // _TILE_V
    part_max = torch.empty((n_tiles, n), device=hidden_2d.device, dtype=torch.float32)
    part_sum = torch.empty((n_tiles, n), device=hidden_2d.device, dtype=torch.float32)
    part_zt = torch.empty((n_tiles, n), device=hidden_2d.device, dtype=torch.float32)
    projection = None
    if _projections is not None:
        if bias is not None or not _shard_targets:
            raise ValueError("projection cache requires bias-free shard partials")
        projection = hidden_2d.new_empty((n, vocab))
        _projections.append(projection)
    if n == 0:
        return part_max, part_sum, part_zt
    grid = (triton.cdiv(n, _BLOCK_N), n_tiles)
    with torch.cuda.device(hidden_2d.device):
        _softcap_partial_kernel[grid](
            hidden_2d,
            weight_c,
            bias_t,
            target_1d,
            part_max,
            part_sum,
            part_zt,
            n,
            d,
            vocab,
            float(multiplier),
            float(cap),
            hidden_2d.stride(0),
            hidden_2d.stride(1),
            weight_c.stride(0),
            weight_c.stride(1),
            HAS_BIAS=bias is not None,
            BLOCK_N=_BLOCK_N,
            BLOCK_V=_BLOCK_V,
            # Two consecutive K steps in one load group. Keep a single FP32
            # accumulator and the same 64-column statistical subtile.
            BLOCK_D=(
                64
                if _shard_targets
                and d == 6656
                and not torch.version.hip
                and torch.cuda.get_device_capability(hidden.device)[0] == 9
                else _BLOCK_D
            ),
            TILE_V=_TILE_V,
            SUBTILES=_SUBTILES,
            projection_ptr=projection,
            enable_fp_fusion=False,
        )
    return part_max, part_sum, part_zt


def triton_merge_softcap_partials(
    part_max: torch.Tensor,
    part_sum: torch.Tensor,
    part_zt: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if part_max.ndim != 2 or part_max.shape != part_sum.shape or part_max.shape != part_zt.shape:
        raise ValueError("partial tensors must share shape [tiles, rows]")
    n_tiles, n = part_max.shape
    if n_tiles == 0:
        raise ValueError("at least one canonical tile is required")
    for partial in (part_max, part_sum, part_zt):
        if partial.device != part_max.device or partial.dtype != torch.float32:
            raise ValueError("partials must share a GPU device and use float32")
        if partial.device.type != "cuda" or partial.stride() != part_max.stride():
            raise ValueError("partials must have matching GPU layouts")
    if n and part_max.stride() not in ((n, 1), (3 * n, 1)):
        raise ValueError("expected planar or interleaved partials")
    logp = torch.empty(n, device=part_max.device, dtype=torch.float32)
    lse = torch.empty(n, device=part_max.device, dtype=torch.float32)
    if n == 0:
        return logp, lse
    with torch.cuda.device(part_max.device):
        width = 32 if part_max.stride(0) == 3 * n else _MERGE_BLOCK_N
        _softcap_merge_kernel[(triton.cdiv(n, width),)](
            part_max,
            part_sum,
            part_zt,
            logp,
            lse,
            n,
            n_tiles,
            part_max.stride(0),
            BLOCK_N=width,
            num_warps=1 if width == 32 else 4,
            enable_fp_fusion=False,
        )
    return logp, lse


def triton_softcap_linear_logp(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    target_ids: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    cap: float,
    multiplier: float,
) -> torch.Tensor:
    if hidden.device.type != "cuda":
        raise RuntimeError(
            "TritonSoftcapLinearLogpOp requires a GPU tensor "
            f"(CUDA / ROCm), got device '{hidden.device}'."
        )
    return _TritonSoftcapLinearLogpFunction.apply(hidden, weight, bias, target_ids, cap, multiplier)


class _TritonSoftcapLinearLogpFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, bias, target_ids, cap, multiplier):
        # The partials entry checks the target range before launching the kernel.
        multiplier, cap = _validate_shapes(
            hidden, weight, target_ids, bias, multiplier, cap, check_target_range=False
        )
        hidden_2d = hidden.reshape(-1, hidden.size(-1)).contiguous()
        weight_c = weight.contiguous() if hidden_2d.size(0) else weight
        target_1d = (
            target_ids.reshape(-1).to(device=hidden_2d.device, dtype=torch.long).contiguous()
        )
        bias_t = bias.contiguous() if bias is not None else hidden_2d.new_empty(0)
        part_max, part_sum, part_zt = triton_softcap_linear_logp_partials(
            hidden_2d,
            weight_c,
            target_1d,
            bias_t if bias is not None else None,
            cap=cap,
            multiplier=multiplier,
        )
        logp, lse = triton_merge_softcap_partials(part_max, part_sum, part_zt)
        ctx.save_for_backward(hidden_2d, weight_c, bias_t, target_1d, lse, logp)
        ctx.has_bias = bias is not None
        ctx.cap = cap
        ctx.multiplier = multiplier
        ctx.lead_shape = hidden.shape[:-1]
        ctx.hidden_dtype = hidden.dtype
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return logp.reshape(hidden.shape[:-1])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_logp):
        hidden_2d, weight, bias_t, target_1d, lse, logp = ctx.saved_tensors
        grad_hidden, grad_weight, grad_bias = chunked_softcap_linear_logp_backward(
            grad_logp,
            hidden_2d,
            weight,
            target_1d,
            bias_t if ctx.has_bias else None,
            lse,
            selected_logp=logp,
            cap=ctx.cap,
            multiplier=ctx.multiplier,
            lead_shape=ctx.lead_shape,
            hidden_dtype=ctx.hidden_dtype,
            weight_dtype=ctx.weight_dtype,
            bias_dtype=ctx.bias_dtype,
            compute_grad_hidden=ctx.needs_input_grad[0],
            compute_grad_weight=ctx.needs_input_grad[1],
            compute_grad_bias=ctx.needs_input_grad[2],
        )
        return grad_hidden, grad_weight, grad_bias, None, None, None


class TritonSoftcapLinearLogpOp:
    def __call__(
        self,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        target_ids: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        *,
        cap: float,
        multiplier: float,
    ) -> torch.Tensor:
        return self.apply(hidden, weight, target_ids, bias, cap=cap, multiplier=multiplier)

    def apply(
        self,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        target_ids: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        *,
        cap: float,
        multiplier: float,
    ) -> torch.Tensor:
        return triton_softcap_linear_logp(
            hidden, weight, target_ids, bias, cap=cap, multiplier=multiplier
        )


__all__ = [
    "CONTRACT_VERSION",
    "TritonSoftcapLinearLogpOp",
    "triton_merge_softcap_partials",
    "triton_softcap_linear_logp",
    "triton_softcap_linear_logp_partials",
]
