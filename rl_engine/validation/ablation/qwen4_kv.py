# SPDX-License-Identifier: Apache-2.0
"""Qwen4 KV precision controls with a fixed sparse attention selection."""

import math
from collections.abc import Callable

import torch
from torch import Tensor


def fp8_roundtrip(value: Tensor, scale: float) -> Tensor:
    """Emulate a vLLM E4M3 KV cache with a frozen per-tensor scale."""
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("FP8 cache scale must be positive and finite")
    limit = torch.finfo(torch.float8_e4m3fn).max
    encoded = (value.float() / scale).clamp(-limit, limit).to(torch.float8_e4m3fn)
    return (encoded.float() * scale).to(value.dtype)


def kv_variants(
    key: Tensor,
    value: Tensor,
    roundtrip: Callable[[Tensor], Tensor],
    *,
    k_scale: float,
    v_scale: float,
) -> dict[str, tuple[Tensor, Tensor]]:
    key_fp4, value_fp4 = roundtrip(key), roundtrip(value)
    return {
        "bf16": (key, value),
        "nvfp4_k": (key_fp4, value),
        "nvfp4_v": (key, value_fp4),
        "nvfp4_kv": (key_fp4, value_fp4),
        "fp8_kv": (fp8_roundtrip(key, k_scale), fp8_roundtrip(value, v_scale)),
    }


def selected_gqa(
    query: Tensor, key: Tensor, value: Tensor, selection: Tensor
) -> tuple[Tensor, Tensor]:
    """FP32 GQA over ordered token indices, with negative entries masked.

    Q is [rows, Q heads, D], K/V are [tokens, KV heads, D], and selection
    is [rows, visible tokens including padding]. Return output and natural-log LSE.
    """
    if key.shape != value.shape:
        raise ValueError("key and value shapes must match")
    grouped_query = query.float().unflatten(1, (key.shape[1], -1))
    valid = selection >= 0
    if key.shape[0] == 0:
        if valid.any():
            raise IndexError("cannot select tokens from an empty KV cache")
        return (
            grouped_query.new_zeros(query.shape),
            grouped_query.new_full(query.shape[:2], float("-inf")),
        )
    indices = selection.clamp_min(0).long()
    scores = torch.einsum("rkgd,rskd->rkgs", grouped_query, key[indices].float())
    scores = (scores * query.shape[-1] ** -0.5).masked_fill(~valid[:, None, None, :], float("-inf"))
    probabilities = scores.softmax(dim=-1).masked_fill(~valid[:, None, None, :], 0)
    selected_values = value[indices].float().masked_fill(~valid[:, :, None, None], 0)
    out = torch.einsum("rkgs,rskd->rkgd", probabilities, selected_values)
    return out.flatten(1, 2), scores.logsumexp(dim=-1).flatten(1, 2)


def packed_rows(codes: Tensor, scales: Tensor) -> Tensor:
    """Return vLLM's row bytes: packed E2M1 followed by E4M3 scale bytes."""
    if codes.dtype != torch.uint8 or scales.element_size() != 1:
        raise ValueError("codes must be uint8 and scales must use 1-byte elements")
    return torch.cat((codes, scales.contiguous().view(torch.uint8)), dim=-1)


def read_paged_rows(cache: Tensor, slots: Tensor) -> Tensor:
    """Read nonnegative physical slots in the requested logical order."""
    if (slots < 0).any():
        raise ValueError("physical slots must be nonnegative")
    return cache[slots // cache.shape[1], slots % cache.shape[1]]
