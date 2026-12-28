# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from collections.abc import Callable
from typing import Literal

import torch

from rl_engine.backends.cuda.attention.flash_attn import StrictFlashAttention4Core, packed_kernel_id


def block_causal_attention(
    core: StrictFlashAttention4Core,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    segment: Literal["text", "condition", "target"],
    lengths: tuple[int, ...],
    prefix_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    readback: Callable[..., None] | None = None,
    prefix_lengths: tuple[int, ...] = (),
) -> torch.Tensor:
    """Attend one block per sample. Current blocks use unpadded THD.

    For images supply earlier tokens as right-padded BSHD in sequence order.
    Stored and differentiable prefixes take the same path. Each image sees itself.
    """
    if segment not in ("text", "condition", "target"):
        raise ValueError("unknown attention segment")
    if (
        q.shape != k.shape
        or q.shape != v.shape
        or q.shape[1:] != (32, 128)
        or any(t.dtype != torch.bfloat16 for t in (q, k, v))
    ):
        raise ValueError("expected BF16 [tokens, 32, 128] blocks")
    kv_lengths = lengths
    if segment == "text":
        if prefix_kv is not None or prefix_lengths:
            raise ValueError("causal text takes no prefix")
    else:
        if prefix_kv is None or not lengths or len(prefix_lengths) != len(lengths):
            raise ValueError("each image requires a prefix")
        pk, pv = prefix_kv
        if (
            pk.shape != pv.shape
            or pk.ndim != 4
            or pk.size(0) != len(lengths)
            or pk.shape[2:] != (32, 128)
            or pk.dtype != q.dtype
            or pv.dtype != q.dtype
        ):
            raise ValueError("expected matching BF16 prefix tensors")
        if any(type(n) is not int or not 0 < n <= pk.size(1) for n in prefix_lengths):
            raise ValueError("invalid prefix lengths")
        if any(type(n) is not int or n <= 0 for n in lengths) or sum(lengths) != q.size(0):
            raise ValueError("invalid block lengths")

        def join(prefix: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
            if len(lengths) == 1:
                return torch.cat((prefix[0, : prefix_lengths[0]], current))
            return torch.cat(
                [
                    part
                    for i, block in enumerate(current.split(lengths))
                    for part in (prefix[i, : prefix_lengths[i]], block)
                ]
            )

        k, v = join(pk, k), join(pv, v)
        kv_lengths = tuple(a + b for a, b in zip(prefix_lengths, lengths, strict=True))
    result = core.forward_packed_with_lse(
        q, k, v, q_lengths=lengths, kv_lengths=kv_lengths, causal=segment == "text"
    )
    if readback is not None:
        readback(
            operator=f"block_causal_attention_{segment}",
            dtype=q.dtype,
            shape=(q.size(1), k.size(1), q.size(2)),
            kernel_id=packed_kernel_id(result),
        )
    return result.out
