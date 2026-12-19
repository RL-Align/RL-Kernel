# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Transitional vLLM-Ascend Attention R path as one Dynamo/ACL-graph node.

vLLM-Ascend keeps packed + paged KV; the in-repo Ascend attention op wants
dense ``[B,H,S,D]``. The rollout R path therefore:

1. lets the framework write the KV cache (``reshape_and_cache``, outside this
   module);
2. gathers each request's pages into dense K/V;
3. runs ``DeterministicAttentionAscendOp``;
4. writes the packed output rows.

Steps 2–4 are Python loops over requests plus a ``_C_npu`` pybind entry.
Dynamo cannot trace either, and vLLM captures the decoder layer with no graph
breaks allowed, so the whole arithmetic block is registered as one custom op.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

_ATTENTION_OP: Any | None = None


def _attention_op() -> Any:
    global _ATTENTION_OP
    if _ATTENTION_OP is None:
        from rl_engine.backends.ascend.attention.deterministic_attn import (
            DeterministicAttentionAscendOp,
        )

        _ATTENTION_OP = DeterministicAttentionAscendOp()
    return _ATTENTION_OP


def gather_ascend_paged_kv(
    key_cache: Tensor,
    value_cache: Tensor,
    block_table_row: Tensor,
    *,
    seq_len: int,
    use_bnsd: bool,
) -> tuple[Tensor, Tensor]:
    """Gather one request's paged K/V into dense ``[Hkv, S, D]`` (B4)."""

    if seq_len < 1:
        raise RuntimeError("Ascend paged KV gather requires positive seq_len")
    if key_cache.ndim != 4 or value_cache.ndim != 4:
        raise RuntimeError(
            "Ascend KV cache must be 4-D "
            f"[blocks, ...], got K={tuple(key_cache.shape)} V={tuple(value_cache.shape)}"
        )
    if use_bnsd:
        # [blocks, Hkv, block_size, D]
        block_size = int(key_cache.size(2))
        num_pages = (seq_len + block_size - 1) // block_size
        pages = block_table_row[:num_pages].to(dtype=torch.long)
        key = key_cache.index_select(0, pages).permute(1, 0, 2, 3).reshape(
            key_cache.size(1), -1, key_cache.size(3)
        )
        value = value_cache.index_select(0, pages).permute(1, 0, 2, 3).reshape(
            value_cache.size(1), -1, value_cache.size(3)
        )
    else:
        # [blocks, block_size, Hkv, D]
        block_size = int(key_cache.size(1))
        num_pages = (seq_len + block_size - 1) // block_size
        pages = block_table_row[:num_pages].to(dtype=torch.long)
        key = key_cache.index_select(0, pages).reshape(-1, key_cache.size(2), key_cache.size(3))
        value = value_cache.index_select(0, pages).reshape(
            -1, value_cache.size(2), value_cache.size(3)
        )
        key = key.permute(1, 0, 2).contiguous()
        value = value.permute(1, 0, 2).contiguous()
    return key[:, :seq_len].contiguous(), value[:, :seq_len].contiguous()


def run_ascend_vllm_attention_r(
    query: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    block_tables: Tensor,
    query_start_loc: Tensor,
    seq_lens: Tensor,
    output: Tensor,
    *,
    num_actual: int,
    num_heads: int,
    head_size: int,
    scale: float,
    use_bnsd: bool,
) -> None:
    """B4/B5 gather + dense Ascend attention into ``output`` (mutates in place)."""

    if query_start_loc.device.type != "cpu" or seq_lens.device.type != "cpu":
        raise RuntimeError(
            "Ascend Attention R custom op requires CPU query_start_loc / seq_lens; "
            "device .tolist() is forbidden under ACL-graph GLOBAL capture"
        )
    if key_cache.dtype != query.dtype or value_cache.dtype != query.dtype:
        raise RuntimeError("strict Ascend Attention requires an unquantized KV cache")

    # Read the live CPU tensors on every execution, including ACL-graph replay.
    # The captured ``num_actual`` argument is ignored because it would freeze
    # the capture-time token count.
    del num_actual
    starts = [int(value) for value in query_start_loc.tolist()]
    lengths = [int(value) for value in seq_lens.tolist()]
    if len(starts) < 2:
        raise RuntimeError("Ascend query_start_loc must contain at least two entries")
    num_actual = starts[-1]
    if num_actual < 0 or num_actual > output.size(0):
        raise RuntimeError("Ascend Attention num_actual is outside the output buffer")
    if num_actual < output.size(0):
        output[num_actual:].zero_()
    if num_actual == 0:
        return
    request_count = len(starts) - 1
    if len(lengths) < request_count:
        raise RuntimeError(
            "Ascend seq_lens shorter than query_start_loc request count: "
            f"{len(lengths)} < {request_count}"
        )
    if block_tables.size(0) < request_count:
        raise RuntimeError(
            "Ascend block_tables shorter than request count: "
            f"{block_tables.size(0)} < {request_count}"
        )

    ascend_op = _attention_op()
    output_heads = output.view(output.size(0), int(num_heads), int(head_size))
    next_token = 0
    for request_index in range(request_count):
        q_start = starts[request_index]
        q_end = starts[request_index + 1]
        if q_end < q_start:
            raise RuntimeError("Ascend query_start_loc is not non-decreasing")
        query_len = q_end - q_start
        if query_len == 0:
            continue
        if q_end > num_actual:
            raise RuntimeError("Ascend query range exceeds num_actual_tokens")
        if q_start != next_token:
            raise RuntimeError(
                "Ascend query ranges must be contiguous from 0 without gaps "
                f"(expected start {next_token}, got {q_start})"
            )
        next_token = q_end
        seq_len = lengths[request_index]
        if seq_len < query_len:
            raise RuntimeError(
                f"Ascend seq_lens[{request_index}]={seq_len} < query_len={query_len}"
            )
        key_dense, value_dense = gather_ascend_paged_kv(
            key_cache,
            value_cache,
            block_tables[request_index],
            seq_len=seq_len,
            use_bnsd=use_bnsd,
        )
        # B5: packed [T,H,D] -> [1,H,S,D]
        q_dense = query[q_start:q_end].transpose(0, 1).unsqueeze(0).contiguous()
        if q_dense.size(1) != int(num_heads):
            raise RuntimeError(
                f"Ascend query head count mismatch: got {q_dense.size(1)}, "
                f"expected {num_heads}"
            )
        attn_out = ascend_op.forward(
            q_dense,
            key_dense.unsqueeze(0),
            value_dense.unsqueeze(0),
            causal=True,
            scale=float(scale),
            key_padding_mask=None,
        )
        output_heads[q_start:q_end].copy_(attn_out.squeeze(0).transpose(0, 1))

    if next_token != num_actual:
        raise RuntimeError(
            "Ascend attention did not cover every actual token: "
            f"covered={next_token}, num_actual={num_actual}"
        )


@torch.library.custom_op("rl_kernel::ascend_vllm_attention_r", mutates_args={"output"})
def ascend_vllm_attention_r(
    query: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    block_tables: Tensor,
    query_start_loc: Tensor,
    seq_lens: Tensor,
    output: Tensor,
    num_actual: int,
    num_heads: int,
    head_size: int,
    scale: float,
    use_bnsd: bool,
) -> None:
    """Graph-safe entry for the transitional Ascend Attention R arithmetic."""

    run_ascend_vllm_attention_r(
        query,
        key_cache,
        value_cache,
        block_tables,
        query_start_loc,
        seq_lens,
        output,
        num_actual=num_actual,
        num_heads=num_heads,
        head_size=head_size,
        scale=scale,
        use_bnsd=use_bnsd,
    )


@ascend_vllm_attention_r.register_fake
def _ascend_vllm_attention_r_fake(
    query: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    block_tables: Tensor,
    query_start_loc: Tensor,
    seq_lens: Tensor,
    output: Tensor,
    num_actual: int,
    num_heads: int,
    head_size: int,
    scale: float,
    use_bnsd: bool,
) -> None:
    del (
        query,
        key_cache,
        value_cache,
        block_tables,
        query_start_loc,
        seq_lens,
        output,
        num_actual,
        num_heads,
        head_size,
        scale,
        use_bnsd,
    )


__all__ = [
    "ascend_vllm_attention_r",
    "gather_ascend_paged_kv",
    "run_ascend_vllm_attention_r",
]
