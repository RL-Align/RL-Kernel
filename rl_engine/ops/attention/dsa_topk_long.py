# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Chunked strict DSA top-k for very long histories (RFC #924 item 61).

Splits the key axis into chunks, runs the strict ``stable_topk`` on each chunk's score tile and
merges the candidate lists with ``stable_topk_merge`` (CUDA) / its golden. The result is
byte-identical to one-shot ``dsa_topk_select`` over the full row, but the score matrix is only
ever materialized one ``[rows, chunk_keys]`` tile at a time, so 1M-key rows need bounded memory.
See docs/contracts/long_context_agentic_extensions.md.
"""

from __future__ import annotations

from typing import Callable, Union

import torch
from torch import Tensor

from rl_engine.contracts.operators.dsa_topk import DSATopKContract
from rl_engine.ops.attention.dsa_topk import dsa_topk_select

MAX_KEYS = 1 << 30  # candidate indices are packed as index + 1 in 32 bits
ScoreSource = Union[Tensor, Callable[[int, int], Tensor]]


def dsa_topk_select_chunked(
    scores: ScoreSource,
    num_keys: int,
    row_starts: Tensor,
    row_ends: Tensor,
    *,
    contract: DSATopKContract,
    chunk_keys: int,
    impl: str = "cuda",
    check_ranges: bool = True,
    max_end: int | None = None,
) -> Tensor:
    """Strict top-k over ``num_keys`` columns, one ``chunk_keys`` tile at a time.

    ``scores`` is either an FP32 ``[R, num_keys]`` tensor (sliced per chunk) or a callable
    ``scores(c0, c1) -> FP32 [R, c1 - c0]`` producing the tile of columns ``[c0, c1)`` on demand
    (the streaming form: e.g. the indexer logits of the chunk). Row ``r`` ranks the columns
    ``[row_starts[r], row_ends[r])`` and returns ``column - row_starts[r]``, exactly as
    ``dsa_topk_select``. Chunks entirely at or beyond the largest ``row_ends`` are not computed
    (``max_end`` avoids the host read of ``row_ends.max()``). ``impl`` picks the CUDA kernels or the
    PyTorch goldens; both return the one-shot bytes.
    """
    if impl not in ("cuda", "golden"):
        raise ValueError("impl must be 'cuda' or 'golden'")
    if not isinstance(chunk_keys, int) or isinstance(chunk_keys, bool) or chunk_keys < 1:
        raise ValueError("chunk_keys must be a positive integer")
    if not isinstance(num_keys, int) or not 0 < num_keys <= MAX_KEYS:
        raise ValueError(f"num_keys must be in (0, {MAX_KEYS}], got {num_keys!r}")
    for name, t in (("row_starts", row_starts), ("row_ends", row_ends)):
        if t.ndim != 1 or t.dtype != torch.int32:
            raise ValueError(f"{name} must be int32 [R]")
    if row_starts.shape != row_ends.shape or row_starts.device != row_ends.device:
        raise ValueError("row_starts and row_ends must have the same shape and device")
    rows, device = row_starts.numel(), row_starts.device
    top_k = contract.top_k
    if isinstance(scores, Tensor):
        if scores.ndim != 2 or scores.dtype != torch.float32 or scores.shape != (rows, num_keys):
            raise ValueError(f"scores must be FP32 [{rows}, {num_keys}]")
        if scores.device != device:
            raise ValueError("scores must be on the row ranges' device")
        source: Callable[[int, int], Tensor] = lambda a, b: scores[:, a:b]  # noqa: E731
    else:
        source = scores
    if rows == 0:
        return torch.empty((0, top_k), dtype=torch.int32, device=device)
    starts, ends = row_starts.long(), row_ends.long()
    if check_ranges:
        if bool((starts < 0).any() | (ends < starts).any() | (ends > num_keys).any()):
            raise ValueError(f"row ranges must satisfy 0 <= start <= end <= {num_keys}")
    if max_end is None:
        max_end = int(ends.max()) if check_ranges else num_keys
    max_end = min(max_end, num_keys)

    if max_end <= 0:
        return torch.full((rows, top_k), -1, dtype=torch.int32, device=device)
    chunks = [(c0, min(max_end, c0 + chunk_keys)) for c0 in range(0, max_end, chunk_keys)]
    c0s = torch.tensor([c for c, _ in chunks], dtype=torch.int64, device=device)[:, None]
    widths = torch.tensor([d - c for c, d in chunks], dtype=torch.int64, device=device)[:, None]
    # [N, R] chunk-relative ranges and the shift to row coordinates, all chunks in a few ops
    lo_all = torch.minimum((starts[None] - c0s).clamp(min=0), widths)
    hi_all = torch.minimum((ends[None] - c0s).clamp(min=0), widths)
    shift_all = (c0s + lo_all - starts[None]).int()
    lo_all, hi_all = lo_all.int().contiguous(), hi_all.int().contiguous()

    def tile_of(ci: int) -> Tensor:
        c0, c1 = chunks[ci]
        tile = source(c0, c1)
        if tile.shape != (rows, c1 - c0) or tile.dtype != torch.float32 or tile.device != device:
            raise ValueError(f"score tile must be FP32 [{rows}, {c1 - c0}] on {device}")
        return tile

    if impl == "cuda":
        from rl_engine.kernels.ops.cuda.topk.stable_topk_merge import _extension

        ext = _extension()  # the hot loop calls the kernels directly: two launches per chunk
        acc = torch.empty((rows, top_k), dtype=torch.int64, device=device)
        local = torch.empty((rows, top_k), dtype=torch.int32, device=device)
        result = torch.empty((rows, top_k), dtype=torch.int32, device=device)
        last_ci = len(chunks) - 1
        for ci in range(len(chunks)):
            tile = tile_of(ci)
            ext.stable_topk_per_row_out(tile, lo_all[ci], hi_all[ci], local, top_k, 0)
            ext.stable_topk_merge_step_out(
                tile, local, lo_all[ci], shift_all[ci], acc, result, top_k, ci == 0, ci == last_ci
            )
        return result

    from rl_engine.kernels.ops.pytorch.topk import stable_topk_merge

    lists_idx, lists_sc = [], []
    for ci in range(len(chunks)):
        tile = tile_of(ci)
        local = dsa_topk_select(
            tile, lo_all[ci], hi_all[ci], contract=contract, impl="golden", check_ranges=False
        )
        ok = local >= 0
        col = (local.long() + lo_all[ci].long()[:, None]).clamp(min=0)
        lists_idx.append(torch.where(ok, local + shift_all[ci][:, None], -1).int())
        lists_sc.append(torch.where(ok, tile.gather(1, col), 0.0))
    return stable_topk_merge(torch.stack(lists_sc, 1), torch.stack(lists_idx, 1), top_k)
