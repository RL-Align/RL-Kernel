# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA Kimi-K3.1 MoE combine / fan-in (``csrc/cuda/moe/k31_moe_combine.cu``).

Byte-equal to the golden ``rl_engine.kernels.ops.pytorch.moe.k31_combine.k31_moe_combine``.
Fails closed when the compiled extension lacks the symbol.
"""

from __future__ import annotations

import importlib

import torch
from torch import Tensor
from torch.version import hip as torch_hip


def _extension():
    if torch_hip is not None or not torch.cuda.is_available():
        raise RuntimeError("k31_moe_combine requires NVIDIA CUDA")
    try:
        ext = importlib.import_module("rl_engine._C")
    except ImportError as exc:
        raise RuntimeError("Build the CUDA extension first") from exc
    if not hasattr(ext, "k31_moe_combine"):
        raise RuntimeError("rl_engine._C lacks k31_moe_combine; rebuild the CUDA extension")
    return ext


def k31_moe_combine_cuda(
    rows: Tensor, inv: Tensor, out_dtype: torch.dtype = torch.float32
) -> Tensor:
    """Fixed slot-order FP32 sum of ``rows[inv[t, s]]``: ``[T, H]`` in ``out_dtype``."""
    out = torch.empty(inv.shape[0], rows.shape[1], dtype=out_dtype, device=rows.device)
    _extension().k31_moe_combine(rows, inv.contiguous(), out)
    return out
