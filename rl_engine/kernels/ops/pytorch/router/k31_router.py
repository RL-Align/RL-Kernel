# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 MoE router (golden): sigmoid scores, top-16 of 896, renormalised weights.

Profile ``k31-router-sigmoid-top16-v1``. The model math is NeMo AutoModel's
``KimiK3Gate`` (``moonshotai/Kimi-K3.1-Pro@80aff651``: ``sigmoid_with_bias``,
``noaux_tc``, ``n_group == 1`` so grouped routing is inactive)::

    logits = h.float() @ W.float().T          the batch-invariant det-GEMM, not cuBLAS
    scores = sigmoid(logits);  choice = scores + bias;  idx = choice.topk(16)
    w = scores.gather(idx);    w = w / (w.sum() + 1e-20);    out = w * route_scale

NeMo calls ``topk(sorted=False)`` and cuBLAS, so neither the order of the 16
slots nor the logit bits are specified. The strict arithmetic below fixes both,
per token, from FP32 logits ``x`` ``[T, 896]``::

    s_e   = 1 / (1 + expf(-x_e))  for x_e >= 0, else e / (1 + e), e = expf(x_e)
    key_e = s_e + bias_e,   NaN -> -1e30           (the bias only selects)
    ids   = the 16 largest keys, ties to the smallest expert id, in that order
    w_k   = s_{ids_k},   NaN -> 0
    S     = (((w_0 + w_1) + w_2) + ... ) + w_15      ascending slot, no FMA
    f     = c / (S + 1e-20)                         c = routed_scaling_factor (FP32)
    out_k = w_k * f

``+ 1e-20`` (NeMo's epsilon) is used instead of DSv4's ``S > 0`` guard; with all
selected scores NaN/zero the weights are 0 rather than NaN.

Backward (gate weight and bias frozen: only dX), ``d = dL/dout``::

    g      = (((d_0 * out_0) + d_1 * out_1) + ...)        ascending k, no FMA
    dw_k   = (c * d_k - g) / (S + 1e-20)
    e      = expf(-|x_k|);   dx_k = dw_k * (e / ((1 + e) * (1 + e)))     (0 if s_k is NaN)
    dX[t]  = ((dx_0 * W[ids_0]) + dx_1 * W[ids_1]) + ...    FP32, ascending k, no FMA

The selection path (arg-max rounds, key, tie rule) is the DSv4 router's; only
the score, the denominator and the derivative differ.
"""

from __future__ import annotations

import torch
from torch import Tensor

from rl_engine.kernels.ops.pytorch.router.dsv4_router import (
    NAN_KEY,
    _sigmoid,
    _sum_slots,
    gather_dgrad,
)

TOP_K = 16
NUM_EXPERTS = 896
EPS = 1e-20


def sigmoid_score(x: Tensor) -> Tensor:
    """Sigmoid in the fixed two-branch form; FP32 in, FP32 out."""
    if x.dtype != torch.float32:
        raise TypeError("router logits must be FP32")
    return _sigmoid(x)


def _denominator(total: Tensor) -> Tensor:
    return total + torch.full_like(total, EPS)


def route_topk(logits: Tensor, bias: Tensor, routed_scaling_factor: float) -> tuple[Tensor, Tensor]:
    """Return ``(weights FP32 [T, 16], ids int32 [T, 16])`` in slot order."""
    if logits.dtype != torch.float32 or logits.dim() != 2:
        raise TypeError("logits must be FP32 [T, E]")
    s = sigmoid_score(logits)
    key = s + bias.to(torch.float32)
    key = torch.where(torch.isnan(key), torch.full_like(key, NAN_KEY), key)
    # Stable descending sort keeps equal keys in ascending id order.
    ids = torch.sort(key, dim=-1, descending=True, stable=True).indices[:, :TOP_K]
    w = s.gather(1, ids)
    w = torch.where(torch.isnan(w), torch.zeros_like(w), w)
    total = _sum_slots(w)
    c = torch.tensor(routed_scaling_factor, dtype=torch.float32, device=logits.device)
    f = c / _denominator(total)
    return w * f[:, None], ids.to(torch.int32)


def route_backward_logits(
    logits: Tensor, ids: Tensor, d_weights: Tensor, routed_scaling_factor: float
) -> Tensor:
    """``dL/dx`` at the 16 selected logits, FP32 ``[T, 16]`` (slot order)."""
    x = logits.gather(1, ids.long())
    s = sigmoid_score(x)
    finite = ~torch.isnan(s)
    w = torch.where(finite, s, torch.zeros_like(s))
    den = _denominator(_sum_slots(w))
    c = torch.tensor(routed_scaling_factor, dtype=torch.float32, device=logits.device)
    out = w * (c / den)[:, None]
    d = d_weights.to(torch.float32)
    g = _sum_slots(d * out)
    dw = (c * d - g[:, None]) / den[:, None]
    e = torch.exp(-x.abs())
    one = torch.ones_like(e)
    deriv = e / ((one + e) * (one + e))
    return torch.where(finite, dw * deriv, torch.zeros_like(dw))


def route_backward_dx(
    logits: Tensor,
    ids: Tensor,
    d_weights: Tensor,
    gate_weight: Tensor,
    routed_scaling_factor: float,
    out_dtype: torch.dtype = torch.float32,
) -> Tensor:
    """``dL/dX`` through the frozen gate ``W`` ``[896, H]`` (FP32 or BF16): ``[T, H]``."""
    dsel = route_backward_logits(logits, ids, d_weights, routed_scaling_factor)
    return gather_dgrad(dsel, ids, gate_weight, out_dtype)
