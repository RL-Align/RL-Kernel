# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen4-35B-A3B low-rank hyper-connection mix and residual write-back."""

from __future__ import annotations

from functools import partial

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from rl_engine.reference.mhc import qwen4_hc as reference
from rl_engine.reference.mhc.qwen4_hc import HIDDEN, RANK, STREAMS, WIDTH


def _check_inputs(first: Tensor, second: Tensor, third: Tensor | None, *, launch_pdl: bool) -> None:
    device = first.device
    tensors = (first, second) if third is None else (first, second, third)
    for x in tensors:
        if (
            x.ndim != 2
            or x.layout != torch.strided
            or x.dtype != torch.bfloat16
            or x.device != device
        ):
            raise ValueError("Qwen4 HC requires BF16 strided matrices on one device")
    if device.type == "cpu":
        sm = 0
    elif device.type == "cuda" and torch.version.hip is None:
        sm = torch.cuda.get_device_capability(device)[0]
        if sm < 8:
            raise ValueError("Qwen4 HC CUDA requires NVIDIA SM80 or newer")
    else:
        raise ValueError("Qwen4 HC staged backends are CPU and NVIDIA CUDA")
    if launch_pdl and sm < 9:
        raise ValueError("Programmatic dependent launch requires NVIDIA SM90 or newer")


def _check_gemm_range(*tensors: Tensor) -> None:
    # The inherited Triton GEMM addresses an operand relative to its data pointer.
    if any(
        max(x.numel(), (x.shape[0] - 1) * x.stride(0) + (x.shape[1] - 1) * x.stride(1)) >= 2**31
        for x in tensors
        if x.numel()
    ):
        raise ValueError("Qwen4 HC operand exceeds the CUDA GEMM index range")


def qwen4_hc_lowrank_mix(
    normalized: Tensor, down_weight: Tensor, up_weight: Tensor, *, launch_pdl: bool = False
) -> tuple[Tensor, Tensor | None]:
    """Mix normalized [T, 8192] residuals into [T, 2048] sublayer inputs.

    Weights use [out, in] layout. The down weight is [256, 8192], or packs four
    injection rows after the 256 down rows as [260, 8192] or [272, 8192].
    The up weight is [8192, 256]. The second output is the optional [T, 4]
    injection logits, used by the next residual combine.
    """
    _check_inputs(normalized, down_weight, up_weight, launch_pdl=launch_pdl)
    if (
        normalized.shape[1] != WIDTH
        or down_weight.shape[1] != WIDTH
        or down_weight.shape[0] not in (RANK, RANK + STREAMS, RANK + 16)
        or up_weight.shape != (WIDTH, RANK)
    ):
        raise ValueError("Invalid Qwen4 HC residual or projection shape")
    with torch.autocast(normalized.device.type, enabled=False):
        if normalized.device.type == "cpu" or not normalized.numel():
            return reference.lowrank_mix(normalized, down_weight, up_weight)

        _check_gemm_range(normalized, down_weight, up_weight)
        from rl_engine.backends.cuda.mhc.qwen4_hc import down_silu_cuda, gate_mix_cuda, linear_cuda

        return reference.lowrank_mix(
            normalized,
            down_weight,
            up_weight,
            linear=linear_cuda,
            down_silu=down_silu_cuda,
            gate_mix=partial(gate_mix_cuda, launch_pdl=launch_pdl),
        )


class _WriteBack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, block, alpha, launch_pdl):
        ctx.save_for_backward(block, alpha)
        if residual.is_cuda and residual.numel():
            from rl_engine.backends.cuda.mhc.qwen4_hc import write_back_cuda

            return write_back_cuda(residual, block, alpha, launch_pdl=launch_pdl)
        return reference.write_back(residual, block, alpha)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        block, alpha = ctx.saved_tensors
        grads = reference.write_back_vjp(
            grad, block, alpha, needs_input_grad=ctx.needs_input_grad[:3]
        )
        return (*grads, None)


def qwen4_hc_write_back(
    residual: Tensor,
    block_output: Tensor,
    injection_logits: Tensor | None = None,
    *,
    alpha: Tensor | None = None,
    launch_pdl: bool = False,
) -> Tensor:
    """Supply BF16 injection logits or the FP32 alpha used by hc_combine_norm."""
    _check_inputs(residual, block_output, injection_logits, launch_pdl=launch_pdl)
    tokens = residual.shape[0]
    if residual.shape[1] != WIDTH or block_output.shape != (tokens, HIDDEN):
        raise ValueError("Invalid Qwen4 HC residual or sublayer output shape")

    if injection_logits is not None and injection_logits.shape != (tokens, STREAMS):
        raise ValueError("Qwen4 HC injection logits must have shape [tokens, 4]")
    if injection_logits is not None:
        if alpha is not None:
            raise ValueError("provide only one of injection_logits and alpha")
        alpha = reference.injection_alpha(injection_logits)
    elif alpha is not None and (
        alpha.dtype != torch.float32
        or alpha.shape != (tokens, STREAMS)
        or alpha.layout != torch.strided
        or alpha.device != residual.device
    ):
        raise ValueError("alpha must be a strided FP32 [tokens, 4] tensor on the residual device")
    return _WriteBack.apply(residual, block_output, alpha, launch_pdl)
