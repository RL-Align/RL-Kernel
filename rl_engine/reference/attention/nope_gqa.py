# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Independent dense PyTorch oracle for the six Nemotron NoPE layers."""

import torch

from rl_engine.contracts.operators.nope_gqa import NoPEGQAAttentionContract

_DEFAULT = NoPEGQAAttentionContract()


def reference_nope_gqa(q, k, v, *, contract=_DEFAULT, dtype=torch.float64):
    """Return unrounded output and natural-log LSE. Use differentiable FP32/64 leaves."""
    contract.validate_shapes(q.shape, k.shape, v.shape)
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("the oracle requires FP32 or FP64")
    if dtype == torch.float32 and q.is_cuda and torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("disable TF32 for the FP32 reference")
    group = q.size(1) // k.size(1)
    with torch.autocast(q.device.type, enabled=False):
        q, k, v = (x.to(dtype) for x in (q, k, v))
        query = torch.arange(q.size(2), device=q.device) + k.size(2) - q.size(2)
        key = torch.arange(k.size(2), device=q.device)
        scores = (q @ k.repeat_interleave(group, dim=1).transpose(-1, -2)) * contract.scale
        scores.masked_fill_(key[None, :] > query[:, None], -torch.inf)
        return scores.softmax(-1) @ v.repeat_interleave(group, dim=1), scores.logsumexp(-1)
