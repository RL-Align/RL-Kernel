# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from collections.abc import Callable
from typing import Literal

import torch

from rl_engine.backends.cuda.attention.flash_attn import StrictFlashAttention4Core, packed_kernel_id


def packed_attention(
    core: StrictFlashAttention4Core,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    segment: Literal["image", "text", "joint"] | None = None,
    readback: Callable[..., None] | None = None,
    lengths: tuple[int, ...],
) -> torch.Tensor:
    """Run image, text or joint self-attention on concatenated unpadded THD samples.

    Supply the segment for profile readback. Token counts alone cannot identify it.
    """
    if segment is None and readback is not None:
        raise ValueError("attention readback requires a segment")
    if segment is not None and segment not in ("image", "text", "joint"):
        raise ValueError("unknown attention segment")
    if (
        q.shape != k.shape
        or q.shape != v.shape
        or q.shape[1:] != (24, 128)
        or q.dtype != torch.bfloat16
    ):
        raise ValueError("expected BF16 [tokens, 24, 128] self-attention")
    result = core.forward_packed_with_lse(
        q, k, v, q_lengths=lengths, kv_lengths=lengths, causal=False
    )
    if readback is not None:
        readback(
            operator=f"{segment}_attention",
            dtype=q.dtype,
            shape=(q.size(-2), q.size(-1)),
            kernel_id=packed_kernel_id(result),
        )
    return result.out
