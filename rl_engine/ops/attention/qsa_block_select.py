# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen4-35B-A3B QSA top-512 block selection with the current partial block (QW4-23).

Blocks are ranked by the existing batch-invariant ``stable_topk`` kernel, so
equal scores keep the larger block ID on every path that selects through it.
Two score layouts are supported:

- request-local (``qsa_select_blocks``): row ``r`` holds the blocks of its own
  request from column 0, as vLLM lays out both prefill and decode;
- packed (``qsa_select_blocks_packed``): the blocks of every document in a
  packed batch side by side, as DeepGEMM's MQA logits give them for DSv4.

The token expansion follows vLLM's ``qsa_selected_tokens``
(vllm-project/vllm#71659, ``vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py``
at ``90d317c0``).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from rl_engine.contracts.operators.qsa_block_select import QSABlockSelectContract

_INT32_MAX = torch.iinfo(torch.int32).max


@dataclass(frozen=True)
class PackedQSABlockRanges:
    """Per-query block ranges for queries ``[query_start, query_end)`` of a packed batch.

    In the packed layout, document ``d``'s complete blocks follow those of
    documents ``0..d-1`` in ``cu_seqlens`` order. Selected block IDs are local
    to the query's document.
    """

    contract: QSABlockSelectContract
    row_starts: Tensor  # int32 [Q]: first score column of the query's document
    row_ends: Tensor  # int32 [Q]: row_starts + complete blocks the query sees
    query_positions: Tensor  # int32 [Q]: position inside the document
    seq_starts: Tensor  # int32 [Q]: packed index of the document's first token
    total_blocks: int


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_row_vector(tensor: object, name: str, rows: int) -> None:
    # A [1] tensor would broadcast over every row instead of failing.
    if (
        not isinstance(tensor, Tensor)
        or tensor.shape != (rows,)
        or tensor.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(f"{name} must be an int32/int64 tensor of shape [{rows}]")


def _check_scores(scores: object) -> None:
    if not isinstance(scores, Tensor) or scores.ndim != 2:
        raise ValueError("scores must be a 2-D tensor")


def _check_request_local_width(
    scores: Tensor,
    row_ends: Tensor,
    *,
    compress_ratio: int,
    max_position: int | None,
    check_width: bool | None,
) -> None:
    rows, width = scores.shape
    if max_position is not None:
        if not _is_int(max_position) or max_position < -1:
            raise ValueError(f"max_position must be an int >= -1, got {max_position!r}")
        needed = (max_position + 1) // compress_ratio
        if width < needed:
            raise ValueError(
                f"scores shape {tuple(scores.shape)} does not cover {rows} queries x "
                f"{needed} blocks"
            )
    if check_width is not None and not isinstance(check_width, bool):
        raise ValueError(f"check_width must be a bool or None, got {check_width!r}")
    verify_rows = (max_position is None) if check_width is None else check_width
    if not verify_rows or rows == 0:
        return
    if row_ends.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "qsa_select_blocks cannot inspect CUDA query_positions during graph capture; "
            "pass max_position or check_width=False"
        )
    needed = int(row_ends.max().item())
    if width < needed:
        raise ValueError(
            f"scores shape {tuple(scores.shape)} does not cover {rows} queries x {needed} blocks"
        )


def _select_blocks(
    scores: Tensor,
    row_starts: Tensor,
    row_ends: Tensor,
    *,
    block_topk: int,
    impl: str,
    out: Tensor | None,
) -> Tensor:
    if impl == "cuda":
        from rl_engine.kernels.ops.cuda.topk import stable_topk_per_row_cuda

        return stable_topk_per_row_cuda(scores, row_starts, row_ends, block_topk, out=out)
    if impl == "golden":
        from rl_engine.kernels.ops.pytorch.topk import stable_topk_per_row

        selected = stable_topk_per_row(scores, row_starts, row_ends, block_topk)
        if out is None:
            return selected
        # Reject what the CUDA kernel rejects instead of casting or broadcasting.
        if out.dtype != torch.int32 or out.shape != selected.shape:
            raise ValueError(
                f"out must be int32 {tuple(selected.shape)}, got {out.dtype} {tuple(out.shape)}"
            )
        return out.copy_(selected)
    raise ValueError(f"impl must be 'cuda' or 'golden', got {impl!r}")


def qsa_packed_causal_block_ranges(
    cu_seqlens: Tensor,
    *,
    contract: QSABlockSelectContract,
    query_start: int = 0,
    query_end: int | None = None,
    device: torch.device | str = "cpu",
) -> PackedQSABlockRanges:
    """Build the per-query block ranges of a packed batch from CPU ``cu_seqlens``.

    ``[query_start, query_end)`` picks a slice of the packed queries, such as one
    context-parallel shard; by default all queries are included. Every document
    starts at position 0; for chunked prefill or cached prefixes, pass absolute
    positions to ``qsa_select_blocks`` instead. ``query_positions`` and
    ``seq_starts`` also serve the request-local layout and the expansion.
    """
    if (
        not isinstance(cu_seqlens, Tensor)
        or cu_seqlens.device.type != "cpu"
        or cu_seqlens.ndim != 1
        or cu_seqlens.numel() == 0
        or cu_seqlens.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("cu_seqlens must be a nonempty 1-D int32/int64 CPU tensor")
    bounds = cu_seqlens.tolist()
    if (
        bounds[0] != 0
        or any(b < a for a, b in zip(bounds, bounds[1:], strict=False))
        or bounds[-1] > _INT32_MAX
    ):
        raise ValueError("cu_seqlens must start at 0, never decrease, and end <= INT32_MAX")
    total_tokens = bounds[-1]
    if query_end is None:
        query_end = total_tokens
    if not (
        _is_int(query_start)
        and _is_int(query_end)
        and 0 <= query_start <= query_end <= total_tokens
    ):
        raise ValueError(
            f"query range [{query_start!r}, {query_end!r}) must lie within [0, {total_tokens}]"
        )

    ratio = contract.compress_ratio
    block_offsets = [0]
    for start, end in zip(bounds, bounds[1:], strict=False):
        block_offsets.append(block_offsets[-1] + (end - start) // ratio)

    cu = torch.tensor(bounds, dtype=torch.int64)
    positions = torch.arange(query_start, query_end, dtype=torch.int64)
    doc_ids = torch.bucketize(positions, cu[1:], right=True)
    seq_starts = cu[doc_ids]
    query_positions = positions - seq_starts
    row_starts = torch.tensor(block_offsets[:-1], dtype=torch.int64)[doc_ids]
    row_ends = row_starts + torch.div(query_positions + 1, ratio, rounding_mode="floor")

    def to_device(t: Tensor) -> Tensor:
        return t.to(device=device, dtype=torch.int32)

    return PackedQSABlockRanges(
        contract=contract,
        row_starts=to_device(row_starts),
        row_ends=to_device(row_ends),
        query_positions=to_device(query_positions),
        seq_starts=to_device(seq_starts),
        total_blocks=block_offsets[-1],
    )


def qsa_select_blocks(
    scores: Tensor,
    query_positions: Tensor,
    *,
    contract: QSABlockSelectContract,
    impl: str = "cuda",
    out: Tensor | None = None,
    max_position: int | None = None,
    check_width: bool | None = None,
) -> Tensor:
    """Select each query's top ``block_topk`` complete blocks, request-local layout.

    Row ``r`` of FP32 ``scores [N, W]`` holds the blocks of its own request
    (column ``b`` is block ``b``), and ``query_positions[r]`` is the query's
    position in that request, or ``-1`` for padding. Rows may come from prefill
    or decode, and several rows may share a request.

    ``W`` must cover ``(query_positions[r] + 1) // compress_ratio`` blocks for
    every row. By default (``max_position=None, check_width=None``), the width
    is checked against ``query_positions`` on both ``impl="cuda"`` and
    ``impl="golden"`` (free on CPU; one device-to-host scalar sync on CUDA).
    Pass a host ``max_position`` (e.g. ``max_seq_len - 1``) to validate ``W``
    on the host with no device sync (CUDA-graph capturable), ``check_width=True``
    to inspect ``query_positions`` even when ``max_position`` is given, or
    ``check_width=False`` to skip the per-row device check.

    Returns int32 ``[N, block_topk]`` block IDs in ``stable_topk`` order
    (descending ``(ordered_bits(score), block_id)``), padded with ``-1``.
    Downstream consumers must preserve the returned column order without
    assuming best-first order across all producers.
    """
    _check_scores(scores)
    _check_row_vector(query_positions, "query_positions", scores.shape[0])
    row_ends_i64 = torch.div(
        query_positions.long() + 1, contract.compress_ratio, rounding_mode="floor"
    )
    _check_request_local_width(
        scores,
        row_ends_i64,
        compress_ratio=contract.compress_ratio,
        max_position=max_position,
        check_width=check_width,
    )
    row_ends = row_ends_i64.clamp_(-1, _INT32_MAX).to(torch.int32)
    return _select_blocks(
        scores,
        torch.zeros_like(row_ends),
        row_ends,
        block_topk=contract.block_topk,
        impl=impl,
        out=out,
    )


def qsa_select_blocks_packed(
    scores: Tensor,
    ranges: PackedQSABlockRanges,
    *,
    impl: str = "cuda",
    out: Tensor | None = None,
) -> Tensor:
    """Select each packed query's top ``block_topk`` complete blocks.

    ``scores`` is FP32 ``[Q, W]`` in the packed layout of ``ranges``, with
    ``W >= ranges.total_blocks``. Returns int32 ``[Q, block_topk]``
    document-local block IDs in ``stable_topk`` order, padded with ``-1``. Never
    synchronizes with the host.
    """
    _check_scores(scores)
    rows = ranges.row_starts.numel()
    if scores.shape[0] != rows or scores.shape[1] < ranges.total_blocks:
        raise ValueError(
            f"scores shape {tuple(scores.shape)} does not cover {rows} queries x "
            f"{ranges.total_blocks} blocks"
        )
    return _select_blocks(
        scores,
        ranges.row_starts,
        ranges.row_ends,
        block_topk=ranges.contract.block_topk,
        impl=impl,
        out=out,
    )


def expand_qsa_selected_tokens(
    block_ids: Tensor,
    query_positions: Tensor,
    *,
    contract: QSABlockSelectContract,
    seq_starts: Tensor | None = None,
) -> Tensor:
    """Expand selected block IDs into the tokens each query attends to.

    Returns int32 ``[R, selection_width]``: the selected blocks' tokens in the
    exact column order given in ``block_ids`` (no best-first order assumed),
    then the tokens of the query's open block, then ``-1``, matching the entries
    vLLM's ``qsa_selected_tokens`` writes. ``seq_starts`` shifts document-local
    tokens to packed indices. Invalid input never yields a future or wrapped
    token: block IDs the query cannot see yet, and rows whose document would run
    past ``INT32_MAX``, become ``-1``.
    """
    if (
        not isinstance(block_ids, Tensor)
        or block_ids.dtype != torch.int32
        or block_ids.ndim != 2
        or block_ids.shape[1] != contract.block_topk
    ):
        raise ValueError(
            f"block_ids must be an int32 tensor of shape [rows, {contract.block_topk}]"
        )
    rows = block_ids.shape[0]
    _check_row_vector(query_positions, "query_positions", rows)
    if seq_starts is not None:
        _check_row_vector(seq_starts, "seq_starts", rows)

    ratio = contract.compress_ratio
    seq_len = (query_positions.long() + 1).clamp_min(0)
    base = torch.zeros_like(seq_len) if seq_starts is None else seq_starts.long()
    # Rows past INT32_MAX (only invalid input) select nothing, so no kept entry overflows int32.
    seq_len = seq_len.masked_fill((base < 0) | (base + seq_len > _INT32_MAX), 0)
    visible = torch.div(seq_len, ratio, rounding_mode="floor").to(torch.int32)[:, None]
    expanded_count = visible.clamp_max(contract.block_topk) * ratio
    tail_start = visible * ratio
    tail_count = seq_len.to(torch.int32)[:, None] - tail_start

    columns = torch.arange(contract.selection_width, dtype=torch.int32, device=block_ids.device)
    slot = torch.div(columns, ratio, rounding_mode="floor").clamp_max(contract.block_topk - 1)
    block = block_ids.index_select(1, slot)
    block_tokens = block * ratio + columns % ratio
    tail_offset = columns - expanded_count
    is_expanded = tail_offset < 0
    is_tail = ~is_expanded & (tail_offset < tail_count)
    # In place: tail_offset is not read again, and the rows can be long.
    tail_tokens = tail_offset.add_(tail_start)
    tokens = torch.where(is_expanded, block_tokens, tail_tokens)
    tokens += base.to(torch.int32)[:, None]
    valid = (is_expanded & (block >= 0) & (block < visible)) | is_tail
    return tokens.masked_fill_(~valid, -1)


__all__ = [
    "PackedQSABlockRanges",
    "expand_qsa_selected_tokens",
    "qsa_packed_causal_block_ranges",
    "qsa_select_blocks",
    "qsa_select_blocks_packed",
]
