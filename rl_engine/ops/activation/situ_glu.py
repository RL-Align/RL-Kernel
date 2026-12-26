# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict SiTU-GLU activation operator (Kimi-K3.1-Pro, RFC #924 item 23 ``situ_glu_activation``).

``out[r, c] = beta * tanh(g / beta) * sigmoid(g) * up(u) * w[r]`` for ``x = [g | u]`` of shape
``[..., 2 * I]``; ``up(u) = linear_beta * tanh(u / linear_beta)`` or ``u`` when ``linear_beta``
is ``None``; ``w`` is an optional FP32 per-row routing weight (the MoE variant). Pinned
checkpoint config: ``activation_situ_beta = 4.0``, ``activation_situ_linear_beta = 25.0``,
``hidden_act = "situ"``.

Both profiles evaluate all math in FP32, strictly left to right with every rounding explicit,
and cast the result to ``x.dtype``; the backward is analytic, deterministic (no atomics) and
reduces ``dw`` over the intermediate dimension in a fixed order, so every row is bitwise
independent of the rest of the batch. The exact operation order is documented in
``csrc/cuda/activation/situ_glu.cu`` (``situ-glu-cuda-v1``) and
``rl_engine/backends/shared/triton/activation/situ_glu.py`` (``situ-glu-triton-v1``).
Unknown implementations are rejected; there is no silent fallback.
"""

from __future__ import annotations

import math
from typing import Any

import torch

__all__ = [
    "SITU_PROFILES",
    "kimi_k31_situ_params",
    "situ_glu",
    "situ_glu_reference",
]

SITU_PROFILES = {"cuda": "situ-glu-cuda-v1", "triton": "situ-glu-triton-v1"}

_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def kimi_k31_situ_params(text_config: Any) -> tuple[float, float | None]:
    """``(beta, linear_beta)`` from a Kimi-K3.1 text config (object or mapping)."""

    def get(name: str) -> Any:
        if isinstance(text_config, dict):
            return text_config.get(name)
        return getattr(text_config, name, None)

    act = get("hidden_act")
    if act is not None and act != "situ":
        raise ValueError(f"expected hidden_act='situ', got {act!r}")
    beta = get("activation_situ_beta")
    if beta is None:
        raise ValueError("text config has no activation_situ_beta")
    linear_beta = get("activation_situ_linear_beta")
    return float(beta), None if linear_beta is None else float(linear_beta)


def _check_params(beta: float, linear_beta: float | None) -> tuple[float, float | None]:
    beta = float(beta)
    if not (math.isfinite(beta) and beta > 0.0):
        raise ValueError(f"beta must be finite and positive, got {beta}")
    if linear_beta is not None:
        linear_beta = float(linear_beta)
        if not (math.isfinite(linear_beta) and linear_beta > 0.0):
            raise ValueError(f"linear_beta must be None or finite and positive, got {linear_beta}")
    return beta, linear_beta


def _check_inputs(x: torch.Tensor, routing_weights: torch.Tensor | None, impl: str) -> None:
    if impl not in SITU_PROFILES:
        raise ValueError(f"unknown situ_glu impl {impl!r}; expected one of {sorted(SITU_PROFILES)}")
    if x.dtype not in _DTYPES:
        raise ValueError(f"situ_glu supports bf16/fp16/fp32 inputs, got {x.dtype}")
    if x.dim() < 1 or x.shape[-1] == 0 or x.shape[-1] % 2 != 0:
        raise ValueError(f"last dim must be positive and even, got shape {tuple(x.shape)}")
    if x.stride(-1) != 1 or not x.is_contiguous():
        raise ValueError("situ_glu requires a contiguous input")
    if not x.is_cuda:
        raise ValueError("situ_glu requires a CUDA tensor")
    if torch.version.hip is not None:
        raise ValueError("situ_glu has no ROCm build")
    if routing_weights is not None:
        rows = x.numel() // x.shape[-1]
        if routing_weights.dtype != torch.float32:
            raise ValueError("routing_weights must be FP32")
        if routing_weights.device != x.device or routing_weights.numel() != rows:
            raise ValueError("routing_weights must be [rows] on the device of x")
        if not routing_weights.is_contiguous():
            raise ValueError("routing_weights must be contiguous")


def _forward(x, w, beta, linear_beta, impl):
    out = torch.empty(*x.shape[:-1], x.shape[-1] // 2, dtype=x.dtype, device=x.device)
    if impl == "cuda":
        from rl_engine.backends.cuda.activation.situ_glu import backend

        lb = float("nan") if linear_beta is None else linear_beta
        backend().situ_glu_fwd(x, w, beta, lb, out)
    else:
        from rl_engine.backends.shared.triton.activation.situ_glu import situ_glu_fwd_triton

        situ_glu_fwd_triton(x, w, beta, linear_beta, out)
    return out


def _backward(x, w, dout, beta, linear_beta, impl):
    dx = torch.empty_like(x)
    dw = None if w is None else torch.empty(w.numel(), dtype=torch.float32, device=x.device)
    if impl == "cuda":
        from rl_engine.backends.cuda.activation.situ_glu import backend

        lb = float("nan") if linear_beta is None else linear_beta
        backend().situ_glu_bwd(x, w, dout, beta, lb, dx, dw)
    else:
        from rl_engine.backends.shared.triton.activation.situ_glu import situ_glu_bwd_triton

        situ_glu_bwd_triton(x, w, dout, beta, linear_beta, dx, dw)
    return dx, dw


class _SituGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, beta, linear_beta, impl):
        ctx.beta, ctx.linear_beta, ctx.impl = beta, linear_beta, impl
        ctx.has_w = w is not None
        if w is None:
            ctx.save_for_backward(x)
        else:
            ctx.save_for_backward(x, w)
        return _forward(x, w, beta, linear_beta, impl)

    @staticmethod
    def backward(ctx, dout):
        saved = ctx.saved_tensors
        x = saved[0]
        w = saved[1] if ctx.has_w else None
        dout = dout.to(x.dtype).resolve_neg().contiguous()
        dx, dw = _backward(x, w, dout, ctx.beta, ctx.linear_beta, ctx.impl)
        if dw is not None:
            dw = dw.reshape(saved[1].shape)
        return dx, dw, None, None, None


def situ_glu(
    x: torch.Tensor,
    *,
    beta: float,
    linear_beta: float | None,
    routing_weights: torch.Tensor | None = None,
    impl: str = "cuda",
) -> torch.Tensor:
    """Strict SiTU-GLU of ``x = [g | u]`` (``[..., 2 * I]``) -> ``[..., I]`` in ``x.dtype``."""
    beta, linear_beta = _check_params(beta, linear_beta)
    _check_inputs(x, routing_weights, impl)
    return _SituGLU.apply(x, routing_weights, beta, linear_beta, impl)


def situ_glu_reference(
    x: torch.Tensor,
    beta: float,
    linear_beta: float | None,
    routing_weights: torch.Tensor | None = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Pure-torch SiTU-GLU evaluated in ``dtype`` (FP64 by default); returns ``dtype``."""
    inter = x.shape[-1] // 2
    g = x[..., :inter].to(dtype)
    u = x[..., inter:].to(dtype)
    p = (beta * torch.tanh(g / beta)) * torch.sigmoid(g)
    up = u if linear_beta is None else linear_beta * torch.tanh(u / linear_beta)
    out = p * up
    if routing_weights is not None:
        out = out * routing_weights.to(dtype).reshape(*x.shape[:-1], 1)
    return out
