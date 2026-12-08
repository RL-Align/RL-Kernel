# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Reference arithmetic for Qwen4 hyper-connections."""

import torch
from torch import Tensor
from torch.nn import functional as F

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


def lowrank_mix(normalized, down_weight, up_weight, *, linear=F.linear, gate_mix=_torch_gate_mix):
    down = linear(normalized, down_weight)
    low_rank = F.silu(down[:, :RANK].float() / STREAMS).to(normalized.dtype)
    logits = linear(low_rank, up_weight)
    injection = down[:, RANK : RANK + STREAMS] if down.shape[1] > RANK else None
    return gate_mix(normalized, logits), injection


def write_back(residual: Tensor, block_output: Tensor, injection_logits: Tensor | None) -> Tensor:
    update = block_output.float()[:, None, :]
    if injection_logits is not None:
        gain = 2 * (injection_logits.float() / STREAMS).sigmoid()
        update = update * gain[..., None]

    return (residual.unflatten(1, (STREAMS, HIDDEN)).float() + update).flatten(1).to(residual.dtype)


def write_back_vjp(
    grad: Tensor,
    block_output: Tensor,
    injection_logits: Tensor | None,
    *,
    needs_input_grad: tuple[bool, bool, bool],
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    """Apply the write-back VJP to a BF16 or accumulated FP32 residual gradient."""
    dtype = block_output.dtype
    d_residual = grad.to(dtype) if needs_input_grad[0] else None
    d_block = d_injection = None
    if needs_input_grad[1] or needs_input_grad[2]:
        dy = grad.unflatten(1, (STREAMS, HIDDEN)).float()
        gate = None if injection_logits is None else (injection_logits.float() / STREAMS).sigmoid()
        if needs_input_grad[1]:
            scaled = dy if gate is None else dy * (2 * gate)[..., None]
            d_block = scaled.sum(dim=1).to(dtype)
        if needs_input_grad[2] and gate is not None:
            weighted = (dy * block_output.float()[:, None, :]).sum(dim=-1)
            d_injection = (weighted * (2 / STREAMS) * gate * (1 - gate)).to(dtype)
    return d_residual, d_block, d_injection
