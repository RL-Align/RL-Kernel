# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ascend paged decode and dense causal attention over a paged KV cache."""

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
    one_per_row = True
    for row, (start, end) in enumerate(zip(starts, starts[1:])):
        # vLLM-Ascend may append synthetic requests to satisfy the FIA layout.
        # They need neither valid KV lengths nor rows in the block table.
        if start == actual:
            break
        if not start <= end <= actual:
            raise ValueError("invalid query boundary within num_actual_tokens")
        one_per_row = one_per_row and end == start + 1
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
    # Skipped zero-query rows break the one-to-one correspondence between
    # packed queries and schedule rows. Keep those batches on the dense path.
    return requests, one_per_row


def _gather(cache: Tensor, pages: Tensor, length: int, bnsd: bool) -> Tensor:
    # Normalize both [blocks,H,S,D] and [blocks,S,H,D] to [1,H,total,D].
    selected = cache.index_select(0, pages)
    if bnsd:
        selected = selected.transpose(1, 2)
    return selected.flatten(0, 1)[:length].transpose(0, 1).unsqueeze(0).contiguous()


def _valid_kv_pages(x: Tensor) -> bool:
    # vLLM-Ascend may store [K0, V0, K1, V1, ...]. Only the outer
    # stride may have a gap. Match the 32-byte BF16 pitch check in C++.
    if x.is_contiguous():
        return True
    row = x.size(2) * x.size(3)
    return (
        x.stride(3) == 1
        and x.stride(2) == x.size(3)
        and x.stride(1) == row
        and x.stride(0) >= x.size(1) * row
        and x.stride(0) % 16 == 0
    )


def _can_page(kernel, query, key, value, table, bnsd):
    # Pass the original views through without copying the KV pool.
    return (
        query.device.type in ("npu", "privateuseone")
        and query.dtype == torch.bfloat16
        and query.shape[-1] == 128
        and 0 < table.size(1) <= 1024
        and 0 < key.size(1 if bnsd else 2) <= 1024
        and _valid_kv_pages(key)
        and _valid_kv_pages(value)
        and not (torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value)))
        and callable(getattr(kernel, "forward_paged_decode", None))
    )


def _decode(kernel, query, key, value, lengths, slots, table, scale, bnsd):
    # Only the compact schedule is packed. Keep int64 IDs intact, including
    # malformed values that would alias a valid page if narrowed to int32.
    n = query.size(0)
    schedule = torch.cat(
        (lengths[:n, None].long(), slots[:n, None].long(), table[:n].long()), dim=1
    ).contiguous()
    return kernel.forward_paged_decode(query, key, value, schedule, scale, bnsd)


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
    graph_decode: bool = False,
    provenance: dict[str, Any] | None = None,
) -> Tensor:
    """Consume the cache after the framework's write. Query rows are packed THD."""
    actual = query.size(0) if graph_decode else int(metadata.num_actual_tokens)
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
    if graph_decode:
        return _graph_decode(
            kernel, query, key, value, metadata, output, block_size, scale, use_bnsd
        )
    requests, one_per_row = _requests(metadata, actual, block_size, table)
    # Validate all live pages before writing any output. Unused slots may be -1.
    pages = torch.cat([r[3] for r in requests]).to(device=query.device, dtype=torch.long)
    if not bool(((pages >= 0) & (pages < key.size(0))).all()):
        raise ValueError("block table page outside KV cache")
    heads = output.view_as(query)
    heads[actual:].zero_()
    native = one_per_row and _can_page(kernel, query, key, value, table, use_bnsd)
    if provenance is not None:
        provenance["dense_kv_materialized"] = not native
    if native:
        # Eager has already validated these real requests. Synthetic rows
        # are excluded, so no slot_mapping is needed (all lengths positive).
        lengths = getattr(metadata, "seq_lens_gpu", None)
        if lengths is None:
            lengths = metadata.seq_lens
        lengths = lengths[:actual].to(query.device)
        result = _decode(
            kernel,
            query[:actual],
            key,
            value,
            lengths,
            lengths,
            table[:actual].to(query.device),
            scale,
            use_bnsd,
        )
        heads[:actual].copy_(result)
        return output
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


def _graph_decode(kernel, query, key, value, metadata, output, block_size, scale, bnsd):
    """One token per row. All replay-dependent decisions stay on device."""
    rows = query.size(0)
    table = metadata.block_tables
    lengths = getattr(metadata, "seq_lens_gpu", None)
    slots = getattr(metadata, "slot_mapping", None)
    for x in (lengths, slots):
        if (
            not isinstance(x, Tensor)
            or x.ndim != 1
            or x.size(0) < rows
            or x.device != query.device
            or x.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("graph decode requires resident seq_lens_gpu and slot_mapping")
    if table.device != query.device or table.size(0) < rows or not table.size(1) or not key.size(0):
        raise ValueError("graph decode requires a resident block table covering the bucket")
    if _can_page(kernel, query, key, value, table, bnsd):
        result = _decode(kernel, query, key, value, lengths, slots, table, scale, bnsd)
        output.view_as(query).copy_(result)
        return output
    capacity = block_size * table.size(1)
    positions = torch.arange(capacity, device=query.device, dtype=torch.int32)
    # Bound temporary dense storage per launch. Loop bounds depend only on
    # capture shapes, never the live batch, page IDs or sequence lengths.
    row_bytes = table.size(1) * key[0].numel() * key.element_size()
    chunk = max(1, (32 << 20) // row_bytes)
    for start in range(0, rows, chunk):
        batch = slice(start, min(start + chunk, rows))
        ids = table[batch]
        size = lengths[batch, None]
        active = slots[batch, None] >= 0
        valid = (positions[None, :] < size) & active
        legal = (ids >= 0) & (ids < key.size(0))
        needed = valid.view(ids.size(0), -1, block_size).any(dim=-1)
        bad = (needed & ~legal).any(dim=1, keepdim=True) | (size > capacity) | (size <= 0)
        pages = torch.where(needed & legal, ids, 0).flatten().long()

        def gather(cache):
            blocks = cache.index_select(0, pages)
            if bnsd:
                blocks = blocks.transpose(1, 2)
            dense = blocks.reshape(ids.size(0), capacity, blocks.size(2), blocks.size(3))
            # Padded cache values can be uninitialized (including NaN).
            return torch.where(valid[:, :, None, None], dense, 0.0).transpose(1, 2).contiguous()

        # Give padded rows a finite dummy key. Invalid live metadata produces
        # a visible NaN rather than silently attending to a substituted page.
        mask = valid | (positions[None, :] == 0)
        result = kernel.forward(
            query[batch].unsqueeze(2),
            gather(key),
            gather(value),
            causal=True,
            scale=scale,
            key_padding_mask=mask,
        ).squeeze(2)
        result = torch.where(bad[:, :, None], float("nan"), result)
        output.view_as(query)[batch].copy_(torch.where(active[:, :, None], result, 0.0))
    return output
