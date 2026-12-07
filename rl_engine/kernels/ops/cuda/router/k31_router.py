# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA Kimi-K3.1 MoE router: top-16 of 896 sigmoid scores and its dX backward.

Thin wrapper around the K3.1 instantiation of ``csrc/cuda/router/dsv4_router.cu``,
byte-equal to the golden ``rl_engine.kernels.ops.pytorch.router.k31_router``.
Fails closed when the compiled extension lacks the symbols.
"""

from __future__ import annotations

import importlib

import torch
from torch import Tensor
from torch.version import hip as torch_hip

_SYMBOLS = ("k31_router_topk", "k31_router_backward_dx")
TOP_K = 16


def _extension():
    if torch_hip is not None or not torch.cuda.is_available():
        raise RuntimeError("the Kimi-K3.1 router requires NVIDIA CUDA")
    try:
        ext = importlib.import_module("rl_engine._C")
    except ImportError as exc:
        raise RuntimeError("Build the CUDA extension first") from exc
    missing = [name for name in _SYMBOLS if not hasattr(ext, name)]
    if missing:
        raise RuntimeError(f"rl_engine._C lacks {missing}; rebuild the CUDA extension")
    return ext


def k31_route_topk_cuda(
    logits: Tensor, bias: Tensor, routed_scaling_factor: float
) -> tuple[Tensor, Tensor]:
    """``(weights FP32 [T, 16], ids int32 [T, 16])`` from FP32 logits ``[T, 896]``."""
    weights = torch.empty(logits.shape[0], TOP_K, dtype=torch.float32, device=logits.device)
    ids = torch.empty(logits.shape[0], TOP_K, dtype=torch.int32, device=logits.device)
    _extension().k31_router_topk(logits, bias, float(routed_scaling_factor), weights, ids)
    return weights, ids


def k31_route_backward_dx_cuda(
    logits: Tensor,
    ids: Tensor,
    d_weights: Tensor,
    gate_weight: Tensor,
    routed_scaling_factor: float,
    out_dtype: torch.dtype = torch.float32,
) -> Tensor:
    """``dL/dX`` ``[T, H]`` through the frozen FP32 or BF16 gate ``[896, H]``."""
    dx = torch.empty(logits.shape[0], gate_weight.shape[1], dtype=out_dtype, device=logits.device)
    _extension().k31_router_backward_dx(
        logits,
        ids,
        d_weights.to(torch.float32).contiguous(),
        gate_weight,
        float(routed_scaling_factor),
        dx,
    )
    return dx
