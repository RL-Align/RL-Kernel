# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 DSA exact top-k: a thin layer over the batch-invariant ``stable_topk``.

No new kernel: selection runs ``stable_topk_per_row_cuda`` (``impl="cuda"``) or its PyTorch
golden (``impl="golden"``). This module adds the contract checks, packed-varlen row ranges
and local-to-global index mapping. See docs/contracts/dsa_topk.md.
"""

from __future__ import annotations

import functools

import torch
from torch import Tensor

from rl_engine.contracts.operators.dsa_topk import DSATopKContract, validate_cu_seqlens


@functools.lru_cache(maxsize=None)
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _auto_threads(scores: Tensor) -> int:
    """Block size tuned on H100 (0 = the kernel's own choice). Speed only, never the bytes.

    Up to one row per SM, short rows (< 32K) run fastest with 512 threads (about 6% below the
    kernel default); every other shape keeps the kernel default (1024 for few long rows, else 256).
    """
    rows, width = scores.shape
    index = scores.device.index
    if rows <= _sm_count(torch.cuda.current_device() if index is None else index) and width < 32768:
        return 512
    return 0


def dsa_topk_select(
    scores: Tensor,
    row_starts: Tensor,
    row_ends: Tensor,
    *,
    contract: DSATopKContract,
    impl: str = "cuda",
    check_ranges: bool = True,
    out: Tensor | None = None,
    threads: int = 0,
) -> Tensor:
    """FP32 ``scores [R, W]`` -> int32 ``[R, top_k]`` request-local indices, -1 padded.

    Row ``r`` ranks columns ``[row_starts[r], row_ends[r])``; an index is
    ``column - row_starts[r]``. ``check_ranges=False`` skips the device sync of the range check;
    ``out`` reuses a preallocated buffer. ``threads`` (CUDA only: 256/512/1024, 0 = tuned auto) only
    changes speed, never the bytes. With ``check_ranges=False`` and ``out`` the call allocates
    nothing, syncs nothing and is CUDA-graph capturable.
    """
    contract.validate(scores, row_starts, row_ends, check_ranges=check_ranges)
    if impl == "cuda":
        from rl_engine.kernels.ops.cuda.topk import stable_topk_per_row_cuda

        return stable_topk_per_row_cuda(
            scores,
            row_starts,
            row_ends,
            contract.top_k,
            out=out,
            threads=threads or _auto_threads(scores),
        )
    if impl == "golden":
        from rl_engine.kernels.ops.pytorch.topk import stable_topk_per_row

        res = stable_topk_per_row(scores, row_starts, row_ends, contract.top_k)
        if out is not None:
            out.copy_(res)
            return out
        return res
    raise ValueError("impl must be 'cuda' or 'golden'")


def packed_causal_ranges(
    cu_seqlens: Tensor,
    *,
    query_start: int = 0,
    query_end: int | None = None,
    device: torch.device | str = "cpu",
) -> tuple[Tensor, Tensor, Tensor]:
    """Causal document ranges for packed queries ``[query_start, query_end)``.

    Columns of the score matrix are packed global key positions. Query ``i`` of the sequence
    starting at ``s`` sees keys ``[s, i]`` (itself included). Returns int32
    ``(row_starts, row_ends, seq_starts)``; ``row_starts`` is the sequence start, so
    ``dsa_topk_select`` returns in-sequence indices and ``to_global_indices`` adds it back.
    A context-parallel query shard is just a ``[query_start, query_end)`` slice: its rows get
    the same ranges, hence the same global indices, as in the unsharded run.
    """
    bounds = validate_cu_seqlens(cu_seqlens)
    total = bounds[-1]
    query_end = total if query_end is None else query_end
    if not 0 <= query_start <= query_end <= total:
        raise ValueError(f"query range [{query_start}, {query_end}) must lie within [0, {total}]")
    cu = torch.as_tensor(bounds, dtype=torch.int64)
    pos = torch.arange(query_start, query_end, dtype=torch.int64)
    seq = torch.bucketize(pos, cu[1:], right=True)  # sequence id of each query
    starts = cu[seq]
    ends = pos + 1
    to = lambda t: t.to(device=device, dtype=torch.int32)  # noqa: E731
    return to(starts), to(ends), to(starts)


def dsa_topk_prefill(
    scores: Tensor,
    cu_seqlens: Tensor,
    *,
    contract: DSATopKContract,
    query_start: int = 0,
    query_end: int | None = None,
    impl: str = "cuda",
    global_indices: bool = True,
) -> Tensor:
    """Packed causal prefill top-k. ``scores`` is ``[Q, T]`` (queries ``[query_start, query_end)``
    against all ``T`` packed keys). Returns global key indices (or in-sequence ones)."""
    starts, ends, seq_starts = packed_causal_ranges(
        cu_seqlens, query_start=query_start, query_end=query_end, device=scores.device
    )
    if scores.ndim != 2 or scores.shape[0] != starts.numel():
        raise ValueError("scores rows must equal the number of selected queries")
    local = dsa_topk_select(scores, starts, ends, contract=contract, impl=impl)
    return to_global_indices(local, seq_starts) if global_indices else local


def dsa_topk_decode(
    scores: Tensor,
    context_lens: Tensor,
    *,
    contract: DSATopKContract,
    impl: str = "cuda",
    check_ranges: bool = True,
    zero_starts: Tensor | None = None,
    out: Tensor | None = None,
    threads: int = 0,
) -> Tensor:
    """One query per sequence over its full history: ``scores [N, W]``, ``context_lens [N]``
    (int32, keys ``[0, context_len)``, the new token included). Returns local indices, which
    equal the position in the sequence's history.

    Graph/hot path: pass int32 ``context_lens``, a preallocated zero int32 ``zero_starts [N]``
    and ``out``, with ``check_ranges=False``: no allocation, copy or host sync."""
    ends = context_lens.reshape(-1).to(torch.int32).contiguous()
    starts = torch.zeros_like(ends) if zero_starts is None else zero_starts
    return dsa_topk_select(
        scores,
        starts,
        ends,
        contract=contract,
        impl=impl,
        check_ranges=check_ranges,
        out=out,
        threads=threads,
    )


def to_global_indices(local: Tensor, seq_starts: Tensor) -> Tensor:
    """Add each row's sequence start to non-negative local indices; ``-1`` padding is kept."""
    if local.dtype != torch.int32 or seq_starts.dtype != torch.int32:
        raise ValueError("local and seq_starts must be int32")
    if seq_starts.shape != (local.shape[0],) or seq_starts.device != local.device:
        raise ValueError("seq_starts must be int32 [R] on the indices' device")
    return torch.where(local >= 0, local + seq_starts[:, None], local)


def sort_indices_ascending(indices: Tensor) -> Tensor:
    """Re-order each row's valid indices ascending (``-1`` padding stays last).

    For consumers that need position order (e.g. NeMo's short-sequence ``arange`` path)
    instead of rank order. Pure function of the row's index set.
    """
    big = torch.iinfo(torch.int32).max
    s = torch.where(indices >= 0, indices, big).sort(dim=1).values
    return torch.where(s == big, -1, s).to(torch.int32)
