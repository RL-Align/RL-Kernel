# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Deterministic backward of the Gated DeltaNet conv, gates and Q/K L2 norm, CUDA (RFC #954 row 21).

No atomics. ``dx``, ``dstate`` and the per-token gradients are sums with one fixed order;
``dweight``, ``dbias``, ``dA_log`` and ``ddt_bias`` are ascending-token FP32 left folds, so they are
bitwise reproducible run to run and follow the token order of the call (like every raw dW of this
roadmap). The gradient of every dtype rounding is the identity. See the headers of
``csrc/cuda/linear_attn/gdn_backward.cu`` for the formulas.
"""

from __future__ import annotations

import torch

from rl_engine.backends.cuda.linear_attn.causal_conv1d import (
    prepare_packed_arguments,
    validate_conv_bias,
)
from rl_engine.backends.cuda.linear_attn.gates_l2norm import validate_gates_l2norm_arguments
from rl_engine.backends.cuda.linear_attn.recurrence import (
    GdnCheckpoints,
    validate_checkpoints,
    validate_recurrence_arguments,
)
from rl_engine.backends.extension import _C, _EXT_AVAILABLE

BACKWARD_BACKEND_ID = "rlkernel.gdn_backward.cuda.v1"


def _require(*names: str) -> None:
    if not (_EXT_AVAILABLE and all(hasattr(_C, name) for name in names)):
        raise RuntimeError(f"CUDA extension without {names}; rebuild rl_engine._C")


def _fold_tokens(rows: torch.Tensor) -> torch.Tensor:
    """Ascending-token FP32 left fold over the first axis of ``[T, C]``."""
    if rows.shape[0] == 0:
        return torch.zeros(rows.shape[1:], dtype=torch.float32, device=rows.device)
    return _C.reduce_rows_fp32_left_fold(rows.contiguous())


def gdn_conv_backward_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    slots: torch.Tensor,
    dout: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    activation: str | None = "silu",
    dnew_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Return ``(dx, dweight, dbias | None, dstate)`` for ``causal_conv1d_packed_cuda``.

    ``dnew_state`` is the gradient of the returned state bank (None means zero); ``dstate`` is the
    gradient of the input bank (pass-through for slots the call did not touch).
    """
    _require("gdn_conv_backward")
    if not x.is_cuda:
        raise ValueError("x must be a CUDA tensor")
    if activation not in (None, "silu", "swish"):
        raise ValueError(f"activation must be None, 'silu' or 'swish', got {activation!r}")
    cu32, slots64 = prepare_packed_arguments(x, weight, state, cu_seqlens, slots)
    validate_conv_bias(bias, weight, x)
    if (
        dout.shape != x.shape
        or dout.dtype != x.dtype
        or dout.device != x.device
        or not dout.is_contiguous()
    ):
        raise ValueError("dout must be contiguous and match x")
    if dnew_state is not None and (
        dnew_state.shape != state.shape or dnew_state.device != state.device
    ):
        raise ValueError("dnew_state must match the state bank")
    dx, dstate, dweight, dbias = _C.gdn_conv_backward(
        x,
        weight,
        None if bias is None else bias.contiguous(),
        state,
        cu32,
        slots64,
        dout,
        dnew_state,
        activation is not None,
    )
    return (
        dx,
        dweight.to(weight.dtype),
        (dbias.to(weight.dtype) if bias is not None else None),
        dstate,
    )


def gdn_gates_l2norm_backward_cuda(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dg: torch.Tensor,
    dbeta: torch.Tensor,
    *,
    num_k_heads: int,
    head_dim: int,
    scale: float,
    use_qk_l2norm: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(dqkv, da, db, dA_log, ddt_bias)``; the v segment of ``dqkv`` stays zero."""
    _require("gdn_gates_l2norm_backward", "reduce_rows_fp32_left_fold")
    if not mixed_qkv.is_cuda:
        raise ValueError("mixed_qkv must be a CUDA tensor")
    validate_gates_l2norm_arguments(mixed_qkv, a, b, A_log, dt_bias, num_k_heads, head_dim)
    tokens, hv = a.shape
    for name, tensor, shape in (
        ("dq", dq, (tokens, num_k_heads, head_dim)),
        ("dk", dk, (tokens, num_k_heads, head_dim)),
        ("dg", dg, (tokens, hv)),
        ("dbeta", dbeta, (tokens, hv)),
    ):
        if (
            tensor.shape != shape
            or tensor.dtype != torch.float32
            or tensor.device != mixed_qkv.device
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"{name} must be contiguous FP32 {shape} on the input device")
    dqkv, da, db, dA_rows, ddt_rows = _C.gdn_gates_l2norm_backward(
        mixed_qkv,
        a,
        b,
        A_log.contiguous(),
        dt_bias.contiguous(),
        dq,
        dk,
        dg,
        dbeta,
        num_k_heads,
        head_dim,
        float(scale),
        bool(use_qk_l2norm),
    )
    return (
        dqkv,
        da,
        db,
        _fold_tokens(dA_rows).to(A_log.dtype),
        _fold_tokens(ddt_rows).to(dt_bias.dtype),
    )


def gdn_recurrence_backward_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    slots: torch.Tensor,
    ckpt: GdnCheckpoints,
    dout: torch.Tensor,
    *,
    dnew_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Return ``(dq, dk, dv, dg, dbeta, dstate)`` of ``gdn_recurrence_with_checkpoints_cuda``.

    ``ckpt`` comes from that forward and carries its interval. ``dnew_state`` is the gradient of the
    returned state bank (None means zero); ``dstate`` is the gradient of the input bank
    (pass-through for slots the call did not touch). The result does not depend on the interval.
    """
    _require("gdn_recurrence_backward")
    if not q.is_cuda:
        raise ValueError("q must be a CUDA tensor")
    cu32, slots64 = validate_recurrence_arguments(q, k, v, g, beta, state, cu_seqlens, slots)
    if dout.shape != v.shape or dout.device != v.device:
        raise ValueError("dout must match the output shape [T, HV, V]")
    if dnew_state is not None and (
        dnew_state.shape != state.shape or dnew_state.device != state.device
    ):
        raise ValueError("dnew_state must match the state bank")
    validate_checkpoints(ckpt, state, cu32)
    if dnew_state is None:
        dnew_state = torch.zeros(state.shape, dtype=torch.float32, device=state.device)
    heads, hv = q.shape[1], v.shape[1]
    dq_hv, dk_hv, dv, dg, dbeta, dstate = _C.gdn_recurrence_backward(
        q,
        k,
        v.float().contiguous(),
        g,
        beta,
        dout.float().contiguous(),
        ckpt.states,
        dnew_state,
        cu32,
        slots64,
        ckpt.interval,
    )

    def group_sum(x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.shape[0], heads, hv // heads, x.shape[-1])
        total = x[:, :, 0]
        for j in range(1, x.shape[2]):  # ascending value heads of one q/k head
            total = total + x[:, :, j]
        return total.contiguous()

    return (
        group_sum(dq_hv),
        group_sum(dk_hv),
        dv.to(v.dtype),
        dg,
        dbeta,
        dstate.to(state.dtype),
    )
