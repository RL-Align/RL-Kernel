# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Logical paged KV attention using a dense attention backend."""

from collections.abc import Callable, Sequence
from itertools import accumulate

import torch
from torch import Tensor


def _concat(parts: Sequence[Tensor]) -> Tensor:
    return parts[0] if len(parts) == 1 else torch.cat(parts)


def _select_pages(cache: Tensor, ids: Sequence[Tensor]) -> tuple[Tensor, ...]:
    pages = cache.index_select(0, _concat(ids))
    return (pages,) if len(ids) == 1 else pages.split([part.numel() for part in ids])


class _GatherPages(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, cache: Tensor, ids_by_request: Sequence[Tensor], lengths: Sequence[int]
    ) -> tuple[Tensor, ...]:
        # Requests outside the loss must not contribute zero-filled gradients.
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(*ids_by_request)
        ctx.cache_shape = cache.shape
        ctx.lengths = tuple(lengths)
        return _select_pages(cache, ids_by_request)

    @staticmethod
    def backward(ctx, *grads: Tensor | None) -> tuple[Tensor | None, None, None]:
        active = [
            (ids, grad, length)
            for ids, grad, length in zip(ctx.saved_tensors, grads, ctx.lengths, strict=True)
            if grad is not None
        ]
        if not active:
            return None, None, None
        ids_by_request, grad_parts, lengths = zip(*active, strict=True)
        ids, grad = _concat(ids_by_request), _concat(grad_parts)
        result = grad.new_zeros(ctx.cache_shape)
        # index_select's backward adds into zeros, which turns -0 into +0.
        if ids.unique().numel() == ids.numel():
            return result.index_copy_(0, ids, grad), None, None

        page_size = grad.size(1)
        tails = {
            end - 1: length % page_size
            for end, length in zip(
                accumulate(part.numel() for part in ids_by_request), lengths, strict=True
            )
            if length % page_size
        }
        positions: dict[int, list[int]] = {}
        for i, page in enumerate(ids.tolist()):
            positions.setdefault(page, []).append(i)
        first = ids.new_tensor([indices[0] for indices in positions.values()])
        result.index_copy_(0, ids.index_select(0, first), grad.index_select(0, first))
        acc_dtype = torch.float32 if grad.dtype in (torch.float16, torch.bfloat16) else grad.dtype
        for page, (i, *copies) in positions.items():
            if not copies:
                continue
            merged = grad[i].to(acc_dtype, copy=True)
            used = tails.get(i, page_size)
            for j in copies:
                length = tails.get(j, page_size)
                overlap = min(used, length)
                merged[:overlap].add_(grad[j, :overlap])
                # A partial occurrence must not add zeros to other tokens.
                if length > used:
                    merged[used:length].copy_(grad[j, used:length])
                    used = length
            result[page].copy_(merged)
        return result, None, None


def _page_ids(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    page_ids: Tensor,
    kv_length: int,
) -> Tensor:
    if q.ndim != 4 or q.size(0) != 1 or not 0 < q.size(2) <= kv_length:
        raise ValueError("q must contain one non-empty suffix of the logical KV sequence")
    if k_cache.ndim != 4 or v_cache.shape != k_cache.shape or not k_cache.size(1):
        raise ValueError("K/V caches must share shape [pages, page_size, Hkv, D]")
    if k_cache.device != q.device or v_cache.device != q.device or page_ids.device != q.device:
        raise ValueError("queries, caches and page IDs must share one device")
    if page_ids.ndim != 1 or page_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("page IDs must be a 1-D integer tensor")
    page_size = k_cache.size(1)
    page_count = (kv_length + page_size - 1) // page_size
    ids = page_ids[:page_count].long()
    if ids.numel() != page_count or ((ids < 0) | (ids >= k_cache.size(0))).any().item():
        raise ValueError("page IDs do not cover the logical KV sequence")
    return ids


def _logical_kv(pages: Tensor, length: int) -> Tensor:
    return pages.flatten(0, 1)[:length].transpose(0, 1).unsqueeze(0)


def _attend_requests(
    attend: Callable[..., tuple[Tensor, Tensor]],
    queries: Sequence[Tensor],
    caches: tuple[Tensor, Tensor],
    ids_by_request: Sequence[Tensor],
    lengths: Sequence[int],
    scale: float | None,
) -> tuple[tuple[Tensor, Tensor], ...]:
    def gather(cache: Tensor) -> tuple[Tensor, ...]:
        if torch.is_grad_enabled() and cache.requires_grad:
            return _GatherPages.apply(cache, ids_by_request, lengths)
        return _select_pages(cache, ids_by_request)

    keys, values = map(gather, caches)
    return tuple(
        attend(q, _logical_kv(k, length), _logical_kv(v, length), causal=True, scale=scale)
        for q, k, v, length in zip(queries, keys, values, lengths, strict=True)
    )


def paged_attention_batch_with_lse(
    attend: Callable[..., tuple[Tensor, Tensor]],
    requests: Sequence[tuple[Tensor, Tensor, int]],
    k_cache: Tensor,
    v_cache: Tensor,
    *,
    scale: float | None = None,
) -> tuple[tuple[Tensor, Tensor], ...]:
    """Attend to shared caches for a batch of (q, page_ids, kv_length) requests.

    Use this entry point when differentiating several requests together. A
    single gather per cache lets autograd join their gradients without adding
    dense zero gradients from separate calls.
    """
    if not requests:
        return ()
    queries, tables, lengths = zip(*requests, strict=True)
    ids = tuple(
        _page_ids(q, k_cache, v_cache, table, length)
        for q, table, length in zip(queries, tables, lengths, strict=True)
    )
    return _attend_requests(attend, queries, (k_cache, v_cache), ids, lengths, scale)


def paged_attention_with_lse(
    attend: Callable[..., tuple[Tensor, Tensor]],
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    page_ids: Tensor,
    kv_length: int,
    *,
    scale: float | None = None,
    pages_per_chunk: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Attend from one request's suffix queries to its logical KV prefix.

    Queries use [1, Hq, Sq, D] and caches use [pages, page_size, Hkv, D].
    Only pages covering kv_length are read. Optional chunking bounds the KV
    gather and merges FP32 output/LSE in logical order for inference. Its
    arithmetic can round differently from a single dense call.
    """
    ids = _page_ids(q, k_cache, v_cache, page_ids, kv_length)
    page_count = ids.numel()

    if pages_per_chunk is None:
        pages_per_chunk = page_count
    if pages_per_chunk <= 0:
        raise ValueError("pages_per_chunk must be positive")
    if pages_per_chunk >= page_count:
        return _attend_requests(attend, (q,), (k_cache, v_cache), (ids,), (kv_length,), scale)[0]
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k_cache, v_cache)):
        raise ValueError("chunked paged attention is inference only")
    page_size = k_cache.size(1)
    sq = q.size(2)
    query_start = kv_length - sq
    out = q.new_zeros(q.shape, dtype=torch.float32)
    lse = out.new_full(q.shape[:-1], float("-inf"))
    for start in range(0, page_count, pages_per_chunk):
        end = min(start + pages_per_chunk, page_count)
        key_start, key_end = start * page_size, min(end * page_size, kv_length)
        k, v = (
            _logical_kv(cache.index_select(0, ids[start:end]), key_end - key_start)
            for cache in (k_cache, v_cache)
        )

        # Within this chunk, queries before its first key see nothing, queries
        # inside it use suffix-aligned causality, and later queries see all keys.
        first = max(0, key_start - query_start)
        last = max(0, key_end - query_start)
        parts = [
            (torch.zeros_like(out[:, :, :first]), torch.full_like(lse[:, :, :first], float("-inf")))
        ]
        for lo, hi, causal in ((first, last, True), (last, sq, False)):
            if lo < hi:
                parts.append(
                    attend(q[:, :, lo:hi], k, v, causal=causal, scale=scale, output_fp32=True)
                )
        chunk_out, chunk_lse = (torch.cat(items, dim=2) for items in zip(*parts, strict=True))

        peak = torch.maximum(lse, chunk_lse)
        peak = peak.masked_fill(peak.isneginf(), 0)
        a, b = (lse - peak).exp(), (chunk_lse - peak).exp()
        total = a + b
        numerator = out * a.unsqueeze(-1) + chunk_out * b.unsqueeze(-1)
        # A visible partition contributes weight one. Clamp only the empty merge.
        out = numerator / total.clamp_min(1).unsqueeze(-1)
        lse = peak + total.log()
    return out.to(q.dtype), lse
