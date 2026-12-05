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
