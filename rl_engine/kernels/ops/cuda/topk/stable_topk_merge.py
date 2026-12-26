# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA merge of per-chunk strict top-k candidate lists.

Thin wrapper around ``csrc/cuda/topk/stable_topk_merge.cu``, byte-equal to the golden
``rl_engine.kernels.ops.pytorch.topk.stable_topk_merge``. Fails closed when the compiled
extension lacks the symbol.
"""

from __future__ import annotations

import importlib

import torch
from torch import Tensor
from torch.version import hip as torch_hip

from rl_engine.kernels.ops.pytorch.topk.stable_topk_merge import check_candidates

_SYMBOL = "stable_topk_merge_out"


def _extension():
    if torch_hip is not None or not torch.cuda.is_available():
        raise RuntimeError("stable_topk_merge requires NVIDIA CUDA")
    try:
        ext = importlib.import_module("rl_engine._C")
    except ImportError as exc:
        raise RuntimeError("Build the CUDA extension first") from exc
    if not hasattr(ext, _SYMBOL):
        raise RuntimeError(f"rl_engine._C lacks {_SYMBOL}; rebuild the CUDA extension")
    return ext


def stable_topk_merge_cuda(
    cand_scores: Tensor, cand_idx: Tensor, top_k: int, *, out: Tensor | None = None
) -> Tensor:
    """``cand_scores [R, N, top_k]`` FP32 + ``cand_idx`` int32 -> int32 ``[R, top_k]``.

    Every list must be in ``stable_topk`` order (key descending, ``-1`` padding last), which is
    what ``stable_topk_per_row_cuda`` writes; the kernel does not re-sort lists.
    """
    check_candidates(cand_scores, cand_idx, top_k)
    if not cand_scores.is_cuda:
        raise ValueError("candidates must be CUDA tensors")
    if out is None:
        out = torch.empty(
            (cand_scores.shape[0], top_k), dtype=torch.int32, device=cand_scores.device
        )
    _extension().stable_topk_merge_out(cand_scores.contiguous(), cand_idx.contiguous(), out, top_k)
    return out


def stable_topk_merge_step_cuda(
    tile: Tensor,
    local: Tensor,
    lo: Tensor,
    shift: Tensor,
    acc: Tensor,
    top_k: int,
    *,
    first: bool,
    out: Tensor | None = None,
) -> Tensor | None:
    """Fold one chunk into the streaming accumulator ``acc`` (int64 ``[R, top_k]``, in place).

    ``tile`` FP32 ``[R, W]`` is the chunk's score tile, ``local`` its ``stable_topk`` output
    (ranges ``[lo, hi)``), ``shift[r] = chunk_start + lo[r] - row_start`` maps chunk-local indices
    to row coordinates. ``first=True`` starts a row set (``acc`` is overwritten); passing ``out``
    (int32 ``[R, top_k]``) finalizes and writes the indices instead of ``acc``.
    """
    if not isinstance(top_k, int) or isinstance(top_k, bool) or not 0 < top_k <= 2048:
        raise ValueError(f"top_k must be in (0, 2048], got {top_k!r}")
    if tile.ndim != 2 or tile.dtype != torch.float32 or not tile.is_cuda:
        raise ValueError("tile must be a 2-D FP32 CUDA tensor")
    rows = tile.shape[0]
    for name, t, dt, shape in (
        ("local", local, torch.int32, (rows, top_k)),
        ("lo", lo, torch.int32, (rows,)),
        ("shift", shift, torch.int32, (rows,)),
        ("acc", acc, torch.int64, (rows, top_k)),
    ):
        if t.dtype != dt or tuple(t.shape) != shape or t.device != tile.device:
            raise ValueError(f"{name} must be {dt} {shape} on {tile.device}")
    ext = _extension()
    ext.stable_topk_merge_step_out(
        tile,
        local.contiguous(),
        lo.contiguous(),
        shift.contiguous(),
        acc,
        acc if out is None else out,
        top_k,
        first,
        out is not None,
    )
    return out
