# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi Delta Attention (KDA) reference recurrence.

A plain PyTorch transcription of the token-serial KDA recurrence used as
ground truth for the strict ``kda-recurrent-v1`` kernels. It runs on any
device and in any floating dtype; tests use FP64 so that every strict result
can be scored against an answer that is far more precise than either side.

The gate arithmetic follows fla ``kda_gate``/``fused_recurrent_kda`` (the
provider vendored by SGLang and vLLM for Kimi Linear / Kimi-K3.1):

* ``lower_bound_sigmoid``: ``gk = lower_bound * sigmoid(exp(A_log) * (g + dt_bias))``
* ``softplus``:            ``gk = -exp(A_log) * softplus(g + dt_bias)``

``q``/``k`` are L2-normalised as ``x / sqrt(sum(x * x) + 1e-6)`` (a division,
not ``rsqrt``), and ``scale`` multiplies ``q`` after the norm.

The function is differentiable, so ``torch.autograd`` on FP64 inputs also
gives the reference gradients for the strict backward.
"""

from __future__ import annotations

import torch

from rl_engine.contracts.operators.kda import KDAContract

__all__ = ["kda_gate_reference", "kda_sequence_reference", "kda_l2norm_reference"]


def kda_l2norm_reference(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """``x / sqrt(sum(x * x) + eps)`` over the last dim."""
    return x / torch.sqrt((x * x).sum(-1, keepdim=True) + eps)


def kda_gate_reference(
    g: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    contract: KDAContract,
) -> torch.Tensor:
    """Log-space per-channel decay ``gk`` of shape ``[T, HV, K]`` in ``g.dtype``."""
    HV, K = contract.num_v_heads, contract.head_k_dim
    x = g + dt_bias.to(g.dtype).view(HV, K)
    a = torch.exp(A_log.to(g.dtype)).view(HV, 1)
    if contract.gate_mode == "lower_bound_sigmoid":
        return contract.lower_bound * torch.sigmoid(a * x)
    return -a * torch.nn.functional.softplus(x)


def kda_sequence_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    cu_seqlens: torch.Tensor,
    contract: KDAContract,
    *,
    initial_state: torch.Tensor | None = None,
    compute_dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed KDA forward; returns ``(o [T, HV, V], final_state [N, HV, V, K])``.

    All inputs are cast to ``compute_dtype`` first (no rounding is modelled).
    Each sequence starts from ``initial_state[n]`` or zeros: state never leaks
    across packed sequence boundaries.
    """
    boundaries = contract.validate(q, k, v, g, beta, A_log, dt_bias, cu_seqlens, initial_state)
    HV, K, V = contract.num_v_heads, contract.head_k_dim, contract.head_v_dim
    group = contract.group
    cd = compute_dtype
    q, k, v, g, beta = (x.to(cd) for x in (q, k, v, g, beta))
    gk = kda_gate_reference(g, A_log.to(cd), dt_bias.to(cd), contract)
    b = torch.sigmoid(beta)
    if contract.use_qk_l2norm:
        q = kda_l2norm_reference(q, contract.l2norm_eps)
        k = kda_l2norm_reference(k, contract.l2norm_eps)
    q = q * contract.resolved_scale
    head_of = torch.arange(HV, device=q.device) // group
    q, k = q[:, head_of], k[:, head_of]  # [T, HV, K]

    outputs = []
    finals = []
    for n, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        if initial_state is None:
            S = q.new_zeros(HV, V, K)
        else:
            S = initial_state[n].to(cd)
        for t in range(start, end):
            S = S * torch.exp(gk[t]).unsqueeze(1)
            u = (S * k[t].unsqueeze(1)).sum(-1)  # [HV, V]
            w = b[t].unsqueeze(-1) * (v[t] - u)
            S = S + w.unsqueeze(-1) * k[t].unsqueeze(1)
            outputs.append((S * q[t].unsqueeze(1)).sum(-1))
        finals.append(S)
    o = torch.stack(outputs) if outputs else v.new_zeros(0, HV, V)
    return o, torch.stack(finals)
