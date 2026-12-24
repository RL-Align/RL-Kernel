# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA MAGI-2 Preview per-head sigmoid MoE router (RFC #1114 row 14).

Thin wrappers around ``csrc/cuda/router/magi2_moe_router.cu`` and the shared
per-head ``moe_route_plan`` kernel. All symbols are optional-checked so a stale
extension fails closed instead of silently falling back.
"""

from __future__ import annotations

import importlib

import torch
from torch import Tensor
from torch.version import hip as torch_hip

from rl_engine.kernels.ops.cuda.moe.route_plan import build_plan_cuda
from rl_engine.kernels.ops.pytorch.router.magi2_moe_router import (
    DEFAULT_NORM_EPS,
    DEFAULT_ROUTE_SCALE,
    TOP_K,
    Magi2RoutePlan,
)

_TOP_K_SYMBOLS = ("magi2_moe_router_topk",)
_BACKWARD_SYMBOLS = ("magi2_moe_router_backward_logits",)
_PLAN_SYMBOLS = ("moe_route_plan",)


def _extension(symbols: tuple[str, ...]):
    if torch_hip is not None or not torch.cuda.is_available():
        raise RuntimeError("the MAGI-2 router requires NVIDIA CUDA")
    try:
        ext = importlib.import_module("rl_engine._C")
    except ImportError as exc:
        raise RuntimeError("Build the CUDA extension first") from exc
    missing = [name for name in symbols if not hasattr(ext, name)]
    if missing:
        raise RuntimeError(f"rl_engine._C lacks {missing}; rebuild the CUDA extension")
    return ext


def route_topk_cuda(
    logits: Tensor,
    bias: Tensor,
    *,
    route_scale: float = DEFAULT_ROUTE_SCALE,
    route_norm: bool = True,
    norm_eps: float = DEFAULT_NORM_EPS,
) -> tuple[Tensor, Tensor]:
    """``(weights FP32 [H, S, 6], ids int32 [H, S, 6])`` on CUDA."""
    if not isinstance(logits, Tensor) or not isinstance(bias, Tensor):
        raise TypeError("logits and bias must be torch.Tensor")
    if logits.dtype != torch.float32 or logits.dim() != 3:
        raise TypeError("logits must be float32 [H, S, E]")
    heads, seq_len, experts = logits.shape
    if bias.dtype != torch.float32 or bias.shape != (heads, experts):
        raise ValueError(f"bias must be float32 ({heads}, {experts})")
    if bias.device != logits.device:
        raise ValueError("bias and logits must be on the same device")
    if not isinstance(route_norm, bool):
        raise TypeError("route_norm must be a bool")
    logits_c = logits.contiguous()
    bias_c = bias.contiguous()
    weights = torch.empty((heads, seq_len, TOP_K), dtype=torch.float32, device=logits.device)
    ids = torch.empty((heads, seq_len, TOP_K), dtype=torch.int32, device=logits.device)
    ext = _extension(_TOP_K_SYMBOLS)
    ext.magi2_moe_router_topk(
        logits_c,
        bias_c,
        float(route_scale),
        float(norm_eps),
        route_norm,
        weights,
        ids,
    )
    return weights, ids


def route_backward_logits_cuda(
    logits: Tensor,
    ids: Tensor,
    d_weights: Tensor,
    *,
    route_scale: float = DEFAULT_ROUTE_SCALE,
    route_norm: bool = True,
    norm_eps: float = DEFAULT_NORM_EPS,
) -> Tensor:
    """``dL/dlogits`` FP32 ``[H, S, E]`` from ``dL/dweights`` ``[H, S, 6]`` on CUDA."""
    if not isinstance(logits, Tensor) or logits.dtype != torch.float32 or logits.dim() != 3:
        raise TypeError("logits must be float32 [H, S, E]")
    heads, seq_len, experts = logits.shape
    if not isinstance(ids, Tensor) or ids.dtype != torch.int32:
        raise TypeError("ids must be int32 [H, S, 6]")
    if ids.shape != (heads, seq_len, TOP_K):
        raise ValueError(f"ids must have shape ({heads}, {seq_len}, {TOP_K})")
    if ids.device != logits.device:
        raise ValueError("ids and logits must be on the same device")
    if not isinstance(d_weights, Tensor) or d_weights.dtype != torch.float32:
        raise TypeError("d_weights must be float32 [H, S, 6]")
    if d_weights.shape != (heads, seq_len, TOP_K):
        raise ValueError(f"d_weights must have shape ({heads}, {seq_len}, {TOP_K})")
    if d_weights.device != logits.device:
        raise ValueError("d_weights and logits must be on the same device")
    if not isinstance(route_norm, bool):
        raise TypeError("route_norm must be a bool")
    logits_c = logits.contiguous()
    ids_c = ids.contiguous()
    d_weights_c = d_weights.contiguous()
    d_logits = torch.empty_like(logits_c)
    ext = _extension(_BACKWARD_SYMBOLS)
    ext.magi2_moe_router_backward_logits(
        logits_c,
        ids_c,
        d_weights_c,
        float(route_scale),
        float(norm_eps),
        route_norm,
        d_logits,
    )
    return d_logits


def build_route_plan_cuda(ids: Tensor, weights: Tensor, num_experts: int) -> Magi2RoutePlan:
    """Stable global plan on CUDA using the shared per-head ``moe_route_plan``."""
    if not isinstance(ids, Tensor) or ids.dtype not in (torch.int16, torch.int32, torch.int64):
        raise TypeError("ids must be an integer tensor")
    if not isinstance(weights, Tensor) or weights.dtype != torch.float32:
        raise TypeError("weights must be float32")
    if ids.dim() != 3 or ids.shape[-1] != TOP_K:
        raise TypeError(f"ids must be [H, S, {TOP_K}]")
    heads, seq_len, _ = ids.shape
    if weights.shape != (heads, seq_len, TOP_K):
        raise ValueError(f"weights must have shape ({heads}, {seq_len}, {TOP_K})")
    if weights.device != ids.device:
        raise ValueError("weights and ids must be on the same device")
    if isinstance(num_experts, bool) or not isinstance(num_experts, int) or num_experts < TOP_K:
        raise ValueError(f"num_experts must be an integer >= {TOP_K}")
    if not ids.is_cuda:
        raise ValueError("build_route_plan_cuda requires CUDA tensors")

    _extension(_PLAN_SYMBOLS)
    device = ids.device
    flat = weights.contiguous().reshape(-1)
    perm_parts: list[Tensor] = []
    gather_parts: list[Tensor] = []
    offset_parts: list[Tensor] = []
    row_pairs = seq_len * TOP_K
    for h in range(heads):
        plan_h = build_plan_cuda(ids[h], num_experts)
        base = h * row_pairs
        perm_parts.append(plan_h.perm + base)
        gather_parts.append(plan_h.token.to(torch.int32))
        offset_parts.append(plan_h.expert_offsets[:num_experts].to(torch.int64) + base)
    perm = torch.cat(perm_parts) if perm_parts else torch.empty(0, dtype=torch.int64, device=device)
    gather_ids = (
        torch.cat(gather_parts)
        if gather_parts
        else torch.empty(0, dtype=torch.int32, device=device)
    )
    probs_sorted = (
        flat.index_select(0, perm)
        if perm.numel()
        else torch.empty(0, dtype=torch.float32, device=device)
    )
    total_rows = heads * row_pairs
    sentinel = torch.tensor([total_rows], dtype=torch.int64, device=device)
    offsets = torch.cat([*offset_parts, sentinel])
    inv = torch.empty(perm.numel(), dtype=torch.int64, device=device)
    if perm.numel():
        inv[perm] = torch.arange(perm.numel(), dtype=torch.int64, device=device)
    return Magi2RoutePlan(
        gather_ids=gather_ids.contiguous(),
        probs_sorted=probs_sorted.contiguous(),
        expert_offsets=offsets.contiguous(),
        perm=perm.contiguous(),
        inv=inv.contiguous(),
        num_heads=heads,
        seq_len=seq_len,
        num_experts=num_experts,
    )
