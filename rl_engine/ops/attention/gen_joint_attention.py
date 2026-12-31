# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Public packed BAGEL generation and cached-prefill attention API."""

import torch
from torch import Tensor

from rl_engine.backends.cuda.attention.gen_joint_attention import (
    pack_bagel_joint_branches,
    unpad_bagel_joint_attention,
)
from rl_engine.runtime.registry import kernel_registry

__all__ = ["gen_joint_attention", "pack_bagel_joint_branches", "unpad_bagel_joint_attention"]


def gen_joint_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    *,
    causal: bool = False,
    softmax_scale: float | None = None,
    return_lse: bool = False,
    backend: str = "auto",
    allow_fa4_fastmath: bool = False,
    num_splits: int = 1,
) -> Tensor | tuple[Tensor, Tensor]:
    """Apply packed BF16 GQA. Optional detached FP32 LSE is [Hq, total_q]."""
    if q.device.type != "cuda" or torch.version.hip is not None:
        raise ValueError("gen_joint_attention requires NVIDIA CUDA tensors")
    op = kernel_registry.get_op("gen_joint_attention", device=q.device)
    return op(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        causal=causal,
        softmax_scale=softmax_scale,
        return_lse=return_lse,
        backend=backend,
        allow_fa4_fastmath=allow_fa4_fastmath,
        num_splits=num_splits,
    )
