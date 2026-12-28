# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from collections.abc import Callable

import torch

from rl_engine.backends.cuda.attention.flash_attn import StrictFlashAttention4Core, packed_kernel_id


def gen_joint_attention(
    core: StrictFlashAttention4Core,
    q: torch.Tensor,
    gen_k: torch.Tensor,
    gen_v: torch.Tensor,
    und_k: torch.Tensor,
    und_v: torch.Tensor,
    *,
    readback: Callable[..., None] | None = None,
    und_lengths: tuple[int, ...],
) -> torch.Tensor:
    """GEN attention in BSHD. Pass the GEN-facing UND keys after the model's own norm.

    UND is right-padded. Fresh and cached UND tensors use the same path.
    """
    if (
        q.ndim != 4
        or q.shape[2:] != (16, 128)
        or gen_k.shape != (*q.shape[:2], 8, 128)
        or gen_k.shape != gen_v.shape
    ):
        raise ValueError("expected GEN with 16 query and 8 KV heads of width 128")
    if (
        und_k.ndim != 4
        or und_k.shape != und_v.shape
        or und_k.shape[2:] != (8, 128)
        or und_k.size(0) != q.size(0)
    ):
        raise ValueError("expected matching UND batch with 8 KV heads")
    if any(t.dtype != torch.bfloat16 for t in (q, gen_k, gen_v, und_k, und_v)):
        raise ValueError("expected BF16 attention inputs")
    if (
        len(und_lengths) != q.size(0)
        or not und_lengths
        or any(type(n) is not int or not 0 < n <= und_k.size(1) for n in und_lengths)
    ):
        raise ValueError("invalid UND lengths")

    def join(und: torch.Tensor, gen: torch.Tensor) -> torch.Tensor:
        if len(und_lengths) == 1:
            return torch.cat((und[:, : und_lengths[0]], gen), dim=1).squeeze(0)
        return torch.cat([part for i, n in enumerate(und_lengths) for part in (und[i, :n], gen[i])])

    result = core.forward_packed_with_lse(
        q.flatten(0, 1),
        join(und_k, gen_k),
        join(und_v, gen_v),
        q_lengths=(q.size(1),) * q.size(0),
        kv_lengths=tuple(n + q.size(1) for n in und_lengths),
        causal=False,
    )
    if readback is not None:
        readback(
            operator="joint_attention",
            dtype=q.dtype,
            shape=(q.size(-2), gen_k.size(-2), q.size(-1)),
            kernel_id=packed_kernel_id(result),
        )
    return result.out.reshape_as(q)
