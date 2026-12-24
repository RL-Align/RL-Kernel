# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Eager paged KV reader for the Ascend dense deterministic attention kernel."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor


def _schedule(metadata: Any, name: str) -> list[int]:
    # The runner refreshes device buffers after speculative token acceptance.
    # Reading them synchronizes the host, so this path must remain outside graphs.
    values = getattr(metadata, name + "_gpu", None)
    if values is None:
        values = getattr(metadata, name, None)
    if (
        not isinstance(values, Tensor)
        or values.ndim != 1
        or values.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(f"expected an exact 1-D integer {name} tensor")
    return values.tolist()


def _requests(metadata: Any, actual: int, block_size: int, table: Tensor):
    starts = _schedule(metadata, "query_start_loc")
    lengths = _schedule(metadata, "seq_lens")
    if not starts or starts[0] != 0:
        raise ValueError("query_start_loc must start at zero")
    requests = []
    for row, (start, end) in enumerate(zip(starts, starts[1:])):
        # vLLM-Ascend may append synthetic requests to satisfy the FIA layout.
        # They need neither valid KV lengths nor rows in the block table.
        if start == actual:
            break
        if not start <= end <= actual:
            raise ValueError("invalid query boundary within num_actual_tokens")
        if start == end:
            continue
        if row >= len(lengths) or row >= table.size(0):
            raise ValueError("missing KV metadata for an active request")
        length = lengths[row]
        if length < end - start:
            raise ValueError("seq_len is shorter than the current query")
        count = (length + block_size - 1) // block_size
        if count > table.size(1):
            raise ValueError("block table cannot cover seq_len")
        requests.append((start, end, length, table[row, :count]))
    if not requests or requests[-1][1] != actual:
        raise ValueError("query_start_loc does not cover num_actual_tokens")
    return requests


def _gather(cache: Tensor, pages: Tensor, length: int, bnsd: bool) -> Tensor:
    # Normalize both [blocks,H,S,D] and [blocks,S,H,D] to [1,H,total,D].
    selected = cache.index_select(0, pages)
    if bnsd:
        selected = selected.transpose(1, 2)
    return selected.flatten(0, 1)[:length].transpose(0, 1).unsqueeze(0).contiguous()


def paged_dense_attention(
    kernel: Any,
    query: Tensor,
    kv_cache: Any,
    metadata: Any,
    output: Tensor,
    *,
    num_kv_heads: int,
    scale: float,
    use_bnsd: bool,
) -> Tensor:
    """Consume the cache after the framework's write. Query rows are packed THD."""
    actual = int(metadata.num_actual_tokens)
    if query.ndim != 3 or not 0 <= actual <= query.size(0):
        raise ValueError("invalid packed query or num_actual_tokens")
    if (
        output.shape[0] != query.shape[0]
        or output.numel() != query.numel()
        or output.dtype != query.dtype
        or output.device != query.device
    ):
        raise ValueError("attention output must match the packed query")
    if not actual:
        return output.zero_()
    if not metadata.causal:
        raise RuntimeError("Ascend rollout requires causal attention")
    if not isinstance(kv_cache, (tuple, list, Tensor)) or len(kv_cache) != 2:
        raise ValueError("expected a pair of K/V caches")
    key, value = kv_cache
    if key.ndim != 4 or value.shape != key.shape or key.size(-1) != query.size(-1):
        raise ValueError("invalid 4-D KV cache layout")
    if any(x.device != query.device or x.dtype != query.dtype for x in (key, value)):
        raise ValueError("expected unquantized KV caches matching the query")
    block_size = key.size(2 if use_bnsd else 1)
    if block_size <= 0 or key.size(1 if use_bnsd else 2) != num_kv_heads:
        raise ValueError("invalid block size or KV head count")
    table = metadata.block_tables
    if (
        not isinstance(table, Tensor)
        or table.ndim != 2
        or table.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("expected a 2-D integer block table")
    requests = _requests(metadata, actual, block_size, table)
    # Validate all live pages before writing any output. Unused slots may be -1.
    pages = torch.cat([r[3] for r in requests]).to(device=query.device, dtype=torch.long)
    if not bool(((pages >= 0) & (pages < key.size(0))).all()):
        raise ValueError("block table page outside KV cache")
    heads = output.view_as(query)
    heads[actual:].zero_()
    offset = 0
    for start, end, length, row in requests:
        ids = pages[offset : offset + row.numel()]
        offset += row.numel()
        q = query[start:end].transpose(0, 1).unsqueeze(0).contiguous()
        k = _gather(key, ids, length, use_bnsd)
        v = _gather(value, ids, length, use_bnsd)
        # Bottom-right causal alignment includes the entire cached prefix.
        result = kernel.forward(q, k, v, causal=True, scale=scale)
        heads[start:end].copy_(result.squeeze(0).transpose(0, 1))
    return output
