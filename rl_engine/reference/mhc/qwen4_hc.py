# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Reference arithmetic for Qwen4 hyper-connections."""

import torch
from torch import Tensor
from torch.nn import functional as F

from rl_engine.kernels.ops.pytorch.mhc.dsv4_mhc import fma_f32
from rl_engine.ops.autograd.vjp_fp32 import reduce_rows_fp32

STREAMS = 4
HIDDEN = 2048
RANK = 256
WIDTH = STREAMS * HIDDEN


def _torch_gate_mix(normalized: Tensor, logits: Tensor) -> Tensor:
    streams = normalized.unflatten(1, (STREAMS, HIDDEN)).unbind(1)
    gates = logits.unflatten(1, (STREAMS, HIDDEN)).unbind(1)
    mixed = torch.zeros_like(streams[0], dtype=torch.float32)
    for x, g in zip(streams, gates, strict=True):
        mixed = torch.addcmul(mixed, x.float(), g.float().sigmoid())
    return (mixed / STREAMS).to(normalized.dtype)


def _torch_down_silu(down: Tensor) -> tuple[Tensor, Tensor | None]:
    low_rank = F.silu(down[:, :RANK].float() / STREAMS).to(down.dtype)
    injection = down[:, RANK : RANK + STREAMS] if down.shape[1] > RANK else None
    return low_rank, injection


def lowrank_mix(
    normalized,
    down_weight,
    up_weight,
    *,
    linear=F.linear,
    down_silu=_torch_down_silu,
    gate_mix=_torch_gate_mix,
):
    down = linear(normalized, down_weight)
    low_rank, injection = down_silu(down)
    logits = linear(low_rank, up_weight)
    return gate_mix(normalized, logits), injection


def injection_alpha(logits: Tensor) -> Tensor:
    """FP32 gain shared by standalone write-back and QW4-12 combine."""
    return 2.0 * (logits.float() / STREAMS).sigmoid()


def write_back(residual: Tensor, block_output: Tensor, alpha: Tensor | None) -> Tensor:
    streams = residual.unflatten(1, (STREAMS, HIDDEN)).float()
    update = block_output.float()[:, None, :]
    if alpha is None:
        result = streams + update
    elif residual.is_cuda:
        # Eager CUDA baseline for the benchmark.
        result = torch.addcmul(streams, update, alpha[..., None])
    else:
        result = fma_f32(alpha[..., None], update, streams)
    return result.flatten(1).to(residual.dtype)


def write_back_vjp(
    grad: Tensor,
    block_output: Tensor,
    alpha: Tensor | None,
    *,
    needs_input_grad: tuple[bool, bool, bool],
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    """Keep the residual cotangent and the gradient of the saved alpha in FP32."""
    dtype = block_output.dtype
    d_residual = grad.to(dtype) if needs_input_grad[0] else None
    d_block = d_alpha = None
    dy = grad.unflatten(1, (STREAMS, HIDDEN)).float()
    if needs_input_grad[1]:
        scaled = dy if alpha is None else dy * alpha[..., None]
        d_block = reduce_rows_fp32(scaled.transpose(0, 1)).to(dtype)
    if needs_input_grad[2] and alpha is not None:
        if dy.is_cuda and dy.numel():
            from rl_engine.backends.cuda.mhc.qwen4_hc import alpha_grad_cuda

            d_alpha = alpha_grad_cuda(dy, block_output)
        else:
            d_alpha = (dy * block_output.float()[:, None, :]).sum(dim=-1)
    return d_residual, d_block, d_alpha
