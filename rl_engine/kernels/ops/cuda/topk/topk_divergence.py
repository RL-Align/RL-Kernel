# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA first-divergence locator for top-k index tensors.

Thin wrapper around ``csrc/cuda/topk/topk_divergence.cu``; byte-equal to the golden
``rl_engine.kernels.ops.pytorch.topk.topk_divergence``. Fails closed when the compiled
extension lacks the symbol.
"""

from __future__ import annotations

import importlib

import torch
from torch import Tensor
from torch.version import hip as torch_hip

from rl_engine.kernels.ops.pytorch.topk.topk_divergence import Divergence, check_index_pair

_SYMBOL = "topk_divergence_out"
_INT_MAX = torch.iinfo(torch.int32).max
_init_cache: dict[int, Tensor] = {}


def _extension():
    if torch_hip is not None or not torch.cuda.is_available():
        raise RuntimeError("topk_divergence requires NVIDIA CUDA")
    try:
        ext = importlib.import_module("rl_engine._C")
    except ImportError as exc:
        raise RuntimeError("Build the CUDA extension first") from exc
    if not hasattr(ext, _SYMBOL):
        raise RuntimeError(f"rl_engine._C lacks {_SYMBOL}; rebuild the CUDA extension")
    return ext


def topk_divergence_cuda(
    a: Tensor, b: Tensor, *, max_key: int | None = None, check_max_key: bool = False
) -> Divergence:
    """Locate the first divergence of two int32 ``[R, K]`` index tensors (see the golden).

    ``max_key`` (optional) promises that every valid index is ``<= max_key``; the kernel then
    sorts only ``bit_length(max_key + 1)`` bits, which is faster. ``check_max_key=True`` verifies
    the promise (one device sync) and raises ``ValueError`` when it is broken.
    """
    check_index_pair(a, b)
    ext = _extension()
    if not a.is_cuda:
        raise ValueError("a and b must be CUDA tensors")
    dev = a.device.index if a.device.index is not None else torch.cuda.current_device()
    init = _init_cache.get(dev)
    if init is None:
        init = torch.tensor([_INT_MAX, _INT_MAX, 0, 0], dtype=torch.int32, device=a.device)
        _init_cache[dev] = init
    rows = a.shape[0]
    first = torch.empty(rows, dtype=torch.int32, device=a.device)
    a_only = torch.empty_like(first)
    b_only = torch.empty_like(first)
    summary = init.clone()
    key_bits = 32
    if max_key is not None:
        if not 0 <= max_key < _INT_MAX:
            raise ValueError(f"max_key must be in [0, {_INT_MAX}), got {max_key}")
        key_bits = (max_key + 1).bit_length()
        if check_max_key and rows and int(torch.maximum(a.max(), b.max())) > max_key:
            raise ValueError(f"an index exceeds max_key={max_key}")
    ext.topk_divergence_out(
        a.contiguous(), b.contiguous(), first, a_only, b_only, summary, key_bits
    )
    summary[:2] = torch.where(summary[:2] == _INT_MAX, -1, summary[:2])
    return Divergence(first, a_only, b_only, summary)
