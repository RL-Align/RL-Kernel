# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""FlashAttention 2, the attention route of the released LongCat-Video-Avatar 1.6 config.

The calls have the arguments of LongCat-Video at 58eb336edc5c (``enable_flashattn2``), with one
difference: ``deterministic=True``. FlashAttention ignores ``torch.use_deterministic_algorithms``,
and its default backward does not repeat bit for bit.

There is no fallback. Another dtype, a CPU tensor or a missing package raises an error.
"""

from collections.abc import Sequence
from itertools import accumulate
from typing import Any

import torch


def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Attend over BF16 ``[B, S, H, D]`` tensors. All keys are attended."""
    package = _checked_package(q, k, v, ndim=4)
    scale = q.shape[-1] ** -0.5
    return package.flash_attn_func(
        q, k, v, dropout_p=0.0, softmax_scale=scale, deterministic=True
    )


def flash_attention_varlen(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, q_lens: Sequence[int], k_lens: Sequence[int]
) -> torch.Tensor:
    """Attend over samples that are packed along the first axis of BF16 ``[S, H, D]`` tensors.

    Sample ``i`` has ``q_lens[i]`` queries and attends to its own ``k_lens[i]`` keys only.
    """
    q_lens, k_lens = list(q_lens), list(k_lens)
    if (
        any(type(n) is not int or n < 1 for n in q_lens + k_lens)
        or len(q_lens) != len(k_lens)
        or (sum(q_lens), sum(k_lens)) != (len(q), len(k))
    ):
        raise ValueError(
            f"lengths {q_lens} and {k_lens} do not split {len(q)} queries and {len(k)} keys"
        )
    package = _checked_package(q, k, v, ndim=3)
    ends_q, ends_k = (
        torch.tensor([0, *accumulate(lens)], device=q.device, dtype=torch.int32)
        for lens in (q_lens, k_lens)
    )
    return package.flash_attn_varlen_func(
        q, k, v, ends_q, ends_k, max(q_lens), max(k_lens), deterministic=True
    )


def _checked_package(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, ndim: int) -> Any:
    for name, x in (("q", q), ("k", k), ("v", v)):
        if x.dtype != torch.bfloat16 or x.device != q.device:
            raise ValueError(f"{name} must be bfloat16 on {q.device}, got {x.dtype} on {x.device}")
        if x.ndim != ndim or not x.numel():
            raise ValueError(
                f"{name} must have {ndim} dimensions and not be empty, got {tuple(x.shape)}"
            )
    if k.shape != v.shape:
        raise ValueError(f"k and v must have one shape, got {tuple(k.shape)} and {tuple(v.shape)}")
    if ndim == 4 and len(q) != len(k):
        raise ValueError(f"q has a batch of {len(q)}, but k has {len(k)}")
    if q.shape[-2:] != k.shape[-2:]:  # FlashAttention would repeat the keys of fewer heads
        raise ValueError(f"q has heads {tuple(q.shape[-2:])}, but k has {tuple(k.shape[-2:])}")
    try:
        import flash_attn
    except ImportError as error:
        raise RuntimeError("flash_attn is not installed, and no other route is approved") from error
    if q.device.type != "cuda":
        raise ValueError(f"FlashAttention needs CUDA tensors, got {q.device}")
    return flash_attn
