# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict Kimi-K3.1 router: batch-invariant gate GEMM, top-16 selection, weights, dX backward.

``k31_router`` is the autograd entry (gradient to the hidden states only; the gate
and the bias are frozen). Every stage is batch invariant: the logits come from
``k31_gate_gemm`` (fixed per-output FMA order, tile independent; the repo row-wise
det-GEMM stays available as ``gemm="rowwise"``), the rest from the K3.1
instantiation of the DSv4 router kernel. Contract: docs/contracts/k31_router.md.
"""

from __future__ import annotations

import torch
from torch import Tensor

from rl_engine.contracts.operators.k31_router import K31RouterContract
from rl_engine.kernels.ops.cuda.router.k31_router import (
    k31_route_backward_dx_cuda,
    k31_route_topk_cuda,
)


def _check_hidden(hidden: Tensor, contract: K31RouterContract) -> None:
    if not hidden.is_cuda or hidden.dim() != 2 or hidden.shape[1] != contract.hidden_size:
        raise ValueError(f"hidden must be a CUDA [T, {contract.hidden_size}] tensor")
    if hidden.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError("hidden must be FP32, BF16 or FP16")


def k31_gate_logits(
    hidden: Tensor, weight: Tensor, *, gemm: str = "fma", config: int = -1
) -> Tensor:
    """FP32 logits ``[T, 896]``, batch invariant (no cuBLAS).

    ``gemm="fma"`` (default): ``k31_gate_gemm``, profile ``k31-gate-gemm-fp32-v1``: exact FP32
    FMA chains, tile independent. It reads an FP32 or BF16 hidden in place (BF16 widens
    exactly, as NeMo's ``h.float()``) and an FP32 gate; ``config`` (0..3) forces a tile shape,
    every config gives identical bits. ``gemm="rowwise"``: the repo's row-wise det-GEMM
    (``lm_head_sm90_forward_fp32``, one CTA per logit; slow, needs the SM90 build).
    """
    from rl_engine.backends.extension import _C

    if hidden.device != weight.device:
        raise ValueError("gate weight and hidden must share a device")
    if gemm == "fma":
        if _C is None or not hasattr(_C, "k31_gate_gemm"):
            raise RuntimeError("rebuild rl_engine._C with k31_gate_gemm")
        if hidden.dtype not in (torch.float32, torch.bfloat16):
            hidden = hidden.float()
        return _C.k31_gate_gemm(hidden.contiguous(), weight.float().contiguous(), config)
    if gemm != "rowwise":
        raise ValueError("gemm must be 'fma' or 'rowwise'")
    if _C is None or not hasattr(_C, "lm_head_sm90_forward_fp32"):
        raise RuntimeError("gemm='rowwise' needs rl_engine._C built with KERNEL_ALIGN_FORCE_SM90=1")
    return _C.lm_head_sm90_forward_fp32(hidden.float().contiguous(), weight.float(), None)


def k31_router_forward(
    hidden: Tensor,
    weight: Tensor,
    bias: Tensor,
    contract: K31RouterContract,
    *,
    validate: bool = True,
    gemm: str = "fma",
) -> tuple[Tensor, Tensor, Tensor]:
    """``(weights FP32 [T, 16], ids int32 [T, 16], logits FP32 [T, 896])``.

    ``validate=False`` skips every host-side check and cast (CUDA-graph decode): ``hidden`` must
    be a contiguous CUDA FP32/BF16 ``[T, 7168]``, ``weight`` a contiguous FP32 ``[896, 7168]``,
    ``bias`` a contiguous FP32 ``[896]``; the extension still checks dtype and shape.
    """
    if validate:
        contract.validate_gate(weight, bias)
        _check_hidden(hidden, contract)
        bias = bias.to(torch.float32).contiguous()
    logits = k31_gate_logits(hidden, weight, gemm=gemm)
    weights, ids = k31_route_topk_cuda(logits, bias, contract.routed_scaling_factor)
    return weights, ids, logits


def k31_router_backward_dx(
    logits: Tensor,
    ids: Tensor,
    d_weights: Tensor,
    weight: Tensor,
    contract: K31RouterContract,
    out_dtype: torch.dtype = torch.float32,
) -> Tensor:
    """``dL/dhidden`` ``[T, H]``: 16-row gather-dgrad through the frozen gate."""
    return k31_route_backward_dx_cuda(
        logits, ids, d_weights, weight.contiguous(), contract.routed_scaling_factor, out_dtype
    )


class _K31RouterFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, bias, contract):
        weights, ids, logits = k31_router_forward(hidden, weight, bias, contract)
        ctx.save_for_backward(logits, ids, weight)
        ctx.contract = contract
        ctx.hidden_dtype = hidden.dtype
        ctx.mark_non_differentiable(ids)
        return weights, ids

    @staticmethod
    def backward(ctx, d_weights, _d_ids):
        logits, ids, weight = ctx.saved_tensors
        dx = k31_router_backward_dx(
            logits,
            ids,
            d_weights,
            weight,
            ctx.contract,
            torch.float32 if ctx.hidden_dtype == torch.float16 else ctx.hidden_dtype,
        )
        return dx.to(ctx.hidden_dtype), None, None, None


def k31_router(
    hidden: Tensor, weight: Tensor, bias: Tensor, contract: K31RouterContract
) -> tuple[Tensor, Tensor]:
    """``(weights FP32 [T, 16], ids int32 [T, 16])`` with autograd to ``hidden``."""
    return _K31RouterFn.apply(hidden, weight, bias, contract)
