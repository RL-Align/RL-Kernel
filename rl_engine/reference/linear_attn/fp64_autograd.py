# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Differentiable FP64 oracle for the canonical GDN recurrence (RFC #642 Task 25).

A plain per-token PyTorch evaluation of the ``vllm_decode_v1`` mathematics in
FP64, written for autograd to differentiate. It shares no code, no derivation
and no kernel with the Triton backward, so agreement of the two is evidence that
the hand-written vector-Jacobian product is right. It models neither FP32
rounding nor BF16 state rounding (those are the FP32 reference's job); it is the
exact-arithmetic target the FP32 kernels are compared with, up to accumulation
error.

Layout, packing and state-bank semantics follow
:class:`rl_engine.contracts.operators.gdn.GDNContract`: ``mixed_qkv`` is
``[T, q|k|v]``, ``state`` is ``[blocks, HV, V, K]``, and only the slots named by
``indices`` change in the returned bank.
"""

from __future__ import annotations

import torch

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.reference.linear_attn.gated_delta_rule import SOFTPLUS_THRESHOLD

__all__ = ["gated_delta_rule_fp64_autograd"]


def gated_delta_rule_fp64_autograd(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    contract: GDNContract,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP64 ``(out [T, HV, V], new bank)``; every floating input is widened exactly."""
    h, hv = contract.num_k_heads, contract.num_v_heads
    kd, vd = contract.key_dim, contract.value_dim
    qkv, a, b, A_log, dt_bias, state = (
        t.double() for t in (mixed_qkv, a, b, A_log, dt_bias, state)
    )
    head = torch.arange(hv, device=qkv.device) // (hv // h)
    slots = [int(s) for s in indices.tolist()]
    bounds = [int(v) for v in cu_seqlens.tolist()]
    bank = list(state.unbind(0))
    outs = []
    for seq, (lo, hi) in enumerate(zip(bounds, bounds[1:], strict=False)):
        S = bank[slots[seq]]
        for t in range(lo, hi):
            q = qkv[t, : h * kd].reshape(h, kd)
            k = qkv[t, h * kd : 2 * h * kd].reshape(h, kd)
            v = qkv[t, 2 * h * kd :].reshape(hv, vd)
            if contract.use_qk_l2norm:
                q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6)
                k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
            q, k = q[head] * contract.scale, k[head]
            x = a[t] + dt_bias
            # The unused branch must stay finite, or its gradient is 0 * inf = NaN.
            small = x <= SOFTPLUS_THRESHOLD
            safe = torch.where(small, x, torch.zeros_like(x))
            softplus = torch.where(small, torch.log1p(torch.exp(safe)), x)
            g = -torch.exp(A_log) * softplus
            beta = torch.sigmoid(b[t])
            S = S * torch.exp(g)[:, None, None]
            u = (v - (S * k[:, None, :]).sum(-1)) * beta[:, None]
            S = S + u[:, :, None] * k[:, None, :]
            outs.append((S * q[:, None, :]).sum(-1))
        bank[slots[seq]] = S
    out = torch.stack(outs) if outs else qkv.new_zeros((0, hv, vd))
    return out, torch.stack(bank) if bank else state
