# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Gated DeltaNet operators (RFC #642 and #923).

Entry points:

* :func:`causal_conv1d_sequence`: width-W depthwise causal conv with boundary
  state in and out, forward and backward (Task 21);
* :func:`gdn_gates` / :func:`gdn_qk_l2norm`: decay/beta gates and Q/K L2 norm
  (Task 22);
* :func:`gated_delta_rule_recurrent`: the canonical fixed-order recurrence
  (Task 23), same signature and semantics as
  :func:`rl_engine.reference.linear_attn.gated_delta_rule_sequence`;
* :func:`gated_delta_rule_decode_`: one decode token per sequence with the
  state bank updated in place, bitwise equal to the recurrence (RFC #923
  QW4-17);
* :func:`qwen4_gdn_chunked_forward`: chunked training forward and prefill
  with a new state bank (RFC #923 QW4-16);
* :mod:`.layout`: flat / group-major projection channel permutations (Task 21)
  and the per-rank fused ``in_proj_qkvz`` / ``in_proj_ba`` rows (RFC #923 QW4-14).

``causal_conv1d_sequence`` and ``gated_delta_rule_recurrent`` take packed
variable-length sequences (``cu_seqlens`` on the CPU, as in the Task 20
contract) and an explicit state bank addressed by ``indices``; the gate, norm
and layout helpers take neither.

The implementations are Triton kernels under
``rl_engine/backends/shared/triton/linear_attn``. They are CUDA-qualified only;
QW4-16 also offers a PyTorch reference backend. Only
:func:`gated_delta_rule_decode_` modifies an input. Returned banks change
only the slots named by ``indices``. Slots are zero-based, unique and
nonnegative. There is no null sentinel (Task 20 rule).
"""

from __future__ import annotations

import torch

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.ops.linear_attn.layout import (
    GDNProjectionGeometry,
    ba_tp_index,
    flat_qkv_tp_index,
    flat_qkvz_tp_index,
    flat_to_group_major_index,
    group_major_to_flat_index,
    reorder_qkv_channels,
    split_flat_qkvz,
    split_group_major_qkvz,
)
from rl_engine.ops.linear_attn.qwen4_gdn_chunked_forward import qwen4_gdn_chunked_forward

__all__ = [
    "GDNProjectionGeometry",
    "ba_tp_index",
    "causal_conv1d_sequence",
    "flat_qkv_tp_index",
    "flat_qkvz_tp_index",
    "flat_to_group_major_index",
    "gated_delta_rule_decode_",
    "gated_delta_rule_recurrent",
    "gdn_gates",
    "gdn_qk_l2norm",
    "group_major_to_flat_index",
    "qwen4_gdn_chunked_forward",
    "reorder_qkv_channels",
    "split_flat_qkvz",
    "split_group_major_qkvz",
]

_FLOAT_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def _require_cuda(*tensors: torch.Tensor) -> None:
    device = tensors[0].device
    for tensor in tensors:
        if tensor.device.type != "cuda" or tensor.device != device:
            raise ValueError("GDN device operators need every tensor on one CUDA device")


def _dense_aligned(t: torch.Tensor) -> torch.Tensor:
    """``t`` as a dense, 16-byte aligned tensor (itself when it already is one).

    Triton specializes a kernel on the alignment of its pointers and strides,
    which moves the last bit of the recurrence. ``contiguous()`` alone is not
    enough: it keeps the padded stride of a tensor with one row.
    """
    t = t.contiguous()
    if t.numel() and (t.data_ptr() % 16 or t.stride(0) != t[0].numel()):
        t = t.clone(memory_format=torch.contiguous_format)
    return t


def _boundaries(cu_seqlens: torch.Tensor, tokens: int) -> tuple[int, ...]:
    if (
        not isinstance(cu_seqlens, torch.Tensor)
        or cu_seqlens.ndim != 1
        or cu_seqlens.numel() < 1
        or cu_seqlens.dtype not in (torch.int32, torch.int64)
        or cu_seqlens.device.type != "cpu"
    ):
        raise ValueError("cu_seqlens must be a nonempty CPU int32/int64 vector")
    boundaries = tuple(int(v) for v in cu_seqlens.tolist())
    if (
        boundaries[0] != 0
        or boundaries[-1] != tokens
        or any(hi < lo for lo, hi in zip(boundaries, boundaries[1:], strict=False))
    ):
        raise ValueError("cu_seqlens must be nondecreasing and span [0, T]")
    return boundaries


def _check_indices(indices: torch.Tensor, sequences: int, blocks: int, device) -> None:
    if (
        indices.shape != (sequences,)
        or indices.dtype not in (torch.int32, torch.int64)
        or indices.device != device
    ):
        raise ValueError("indices must be int32/int64 [B] on the input device")
    if sequences and (
        bool((indices < 0).any())
        or bool((indices >= blocks).any())
        or indices.unique().numel() != sequences
    ):
        raise ValueError("indices must name unique nonnegative in-range state slots")


def gdn_gates(a, b, A_log, dt_bias):
    """FP32 ``(g, beta)`` ``[T, HV]`` with the ``vllm_decode_v1`` gate formulas."""
    from rl_engine.backends.shared.triton.linear_attn.gdn_gates import gdn_gates as _gates

    return _gates(a, b, A_log, dt_bias)


def gdn_qk_l2norm(x):
    """FP32 ``x / sqrt(sum(x*x) + 1e-6)`` over the last axis (the in-kernel Q/K norm)."""
    from rl_engine.backends.shared.triton.linear_attn.gdn_gates import gdn_qk_l2norm as _norm

    return _norm(x)


def gated_delta_rule_recurrent(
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
    """Packed ``[T, HV, V]`` output and a new ``[blocks, HV, V, K]`` state bank.

    Arguments follow :class:`GDNContract.validate`, except that ``A_log`` and
    ``dt_bias`` may also be BF16 (the Qwen3.6 checkpoint dtype); they are
    widened to FP32 exactly before use. Forward only (Task 25 owns backward).
    ``contract.profile="train_fp32_v1"`` selects the arithmetic of the QW4-18
    training forward; it needs FP32 state.
    """
    if not isinstance(contract, GDNContract):
        raise ValueError("contract must be a GDNContract")
    _require_cuda(mixed_qkv, a, b, A_log, dt_bias, state, indices)
    params = []
    for name, param in (("A_log", A_log), ("dt_bias", dt_bias)):
        if param.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"{name} must be FP32 or BF16")
        params.append(param.float())
    A_log32, dt_bias32 = params
    boundaries = contract.validate(mixed_qkv, a, b, A_log32, dt_bias32, state, indices, cu_seqlens)
    if any(t.requires_grad for t in (mixed_qkv, a, b, A_log, dt_bias, state)) and (
        torch.is_grad_enabled()
    ):
        raise NotImplementedError("gated_delta_rule_recurrent is forward only (RFC #642 Task 25)")
    from rl_engine.backends.shared.triton.linear_attn.gated_delta_rule import (
        launch_gated_delta_rule_recurrent,
    )

    def last_dim_contiguous(t):
        return t if t.numel() == 0 or t.stride(-1) == 1 else t.contiguous()

    return launch_gated_delta_rule_recurrent(
        _dense_aligned(mixed_qkv),
        last_dim_contiguous(a),
        last_dim_contiguous(b),
        A_log32.contiguous(),
        dt_bias32.contiguous(),
        _dense_aligned(state),
        indices.contiguous(),  # the kernel reads slot i at ``indices + i``
        torch.tensor(boundaries, dtype=torch.int64).to(mixed_qkv.device),
        num_k_heads=contract.num_k_heads,
        scale=contract.scale,
        use_qk_l2norm=contract.use_qk_l2norm,
        profile=contract.profile,
    )


def gated_delta_rule_decode_(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    indices: torch.Tensor,
    *,
    contract: GDNContract,
    out: torch.Tensor | None = None,
    check_indices: bool = False,
) -> torch.Tensor:
    """One decode token per sequence; updates ``state`` in place, returns ``[B, HV, V]``.

    ``mixed_qkv`` is ``[B, 2*H*K + HV*V]`` (row ``i`` is sequence ``i``'s next
    token), ``a``/``b`` ``[B, HV]``, ``state`` a dense, 16-byte-aligned
    ``[blocks, HV, V, K]`` FP32 or BF16 bank and ``indices`` ``[B]`` its
    distinct slots, on the device. The output and the new slot contents are bitwise equal to
    :func:`gated_delta_rule_recurrent` with ``cu_seqlens = arange(B + 1)``
    (same kernel and per-token expression order, in either contract profile);
    other slots are not touched. ``out`` may be a preallocated contiguous ``[B, HV,
    V]`` (or ``[B, 1, HV, V]``) buffer in the input dtype.

    It launches the recurrence's own kernel (one binary for prefill and
    decode). Validation is host-only (shapes, dtypes, devices), so the call can
    be captured in a CUDA graph (call it once at this ``B`` before capturing).
    BF16 ``A_log``/``dt_bias`` are widened on every call, not cached, so weight
    updates are seen; pass FP32 to avoid that small copy. Slot range and
    distinctness are the caller's precondition, as in vLLM's decode;
    ``check_indices=True`` checks them at the cost of a device sync. Forward
    only.
    """
    if not isinstance(contract, GDNContract):
        raise ValueError("contract must be a GDNContract")
    _require_cuda(mixed_qkv, a, b, A_log, dt_bias, state, indices)
    h, hv, kd, vd = contract.num_k_heads, contract.num_v_heads, contract.key_dim, contract.value_dim
    if mixed_qkv.ndim != 2 or mixed_qkv.shape[1] != 2 * h * kd + hv * vd:
        raise ValueError("mixed_qkv must be [B, 2*H*K + HV*V]")
    if mixed_qkv.dtype not in _FLOAT_DTYPES:
        raise ValueError("mixed_qkv must be FP32, BF16 or FP16")
    sequences = mixed_qkv.shape[0]
    for name, t in (("a", a), ("b", b)):
        if t.shape != (sequences, hv) or t.dtype != mixed_qkv.dtype or t.stride(-1) != 1:
            raise ValueError(f"{name} must be [B, HV] in the mixed_qkv dtype, last dim contiguous")
    for name, t in (("A_log", A_log), ("dt_bias", dt_bias)):
        if t.shape != (hv,) or t.dtype not in (torch.float32, torch.bfloat16) or t.stride(0) != 1:
            raise ValueError(f"{name} must be a contiguous FP32 or BF16 [HV] vector")
    if (
        state.ndim != 4
        or state.shape[1:] != (hv, vd, kd)
        or state.dtype not in (torch.float32, torch.bfloat16)
        or not state.is_contiguous()
    ):
        raise ValueError("state must be a contiguous FP32/BF16 [blocks, HV, V, K] bank")
    contract.check_state_dtype(state.dtype)
    # Updated in place, so not copied to a layout that keeps the bits (see _dense_aligned).
    if state.numel() and (state.data_ptr() % 16 or state.stride(0) != hv * vd * kd):
        raise ValueError("state must be dense and 16-byte aligned: other layouts move the last bit")
    if indices.shape != (sequences,) or indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("indices must be int32/int64 [B] on the input device")
    if check_indices:
        _check_indices(indices, sequences, state.shape[0], mixed_qkv.device)
    if out is None:
        out = torch.empty((sequences, hv, vd), device=mixed_qkv.device, dtype=mixed_qkv.dtype)
    elif (
        out.dtype != mixed_qkv.dtype
        or out.device != mixed_qkv.device
        or out.shape not in ((sequences, hv, vd), (sequences, 1, hv, vd))
        or not out.is_contiguous()
    ):
        raise ValueError("out must be a contiguous [B, HV, V] or [B, 1, HV, V] buffer")
    if torch.is_grad_enabled() and any(
        t.requires_grad for t in (mixed_qkv, a, b, A_log, dt_bias, state)
    ):
        raise NotImplementedError("gated_delta_rule_decode_ is forward only")
    from rl_engine.backends.shared.triton.linear_attn.gated_delta_rule import (
        launch_gated_delta_rule_decode_,
    )

    # FP32 parameters, as the recurrence passes them: the same kernel specialization.
    launch_gated_delta_rule_decode_(
        _dense_aligned(mixed_qkv),
        a,
        b,
        A_log.float(),
        dt_bias.float(),
        state,
        indices,
        out,
        num_k_heads=h,
        scale=contract.scale,
        use_qk_l2norm=contract.use_qk_l2norm,
        profile=contract.profile,
    )
    return out.view(sequences, hv, vd)


def causal_conv1d_sequence(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    activation: str | None = "silu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Causal depthwise conv over packed sequences; returns ``(y [T, C], new bank)``.

    ``x`` is ``[T, C]``; ``weight`` ``[C, W]`` (``[C, 1, W]`` is accepted);
    ``conv_state`` ``[blocks, C, W-1]`` holds each sequence's previous ``W-1``
    inputs, oldest first (zeros for a fresh sequence). The returned bank holds
    the last ``W-1`` window values per sequence, ready for the next call.
    Differentiable in ``x``, ``weight``, ``bias`` and ``conv_state``.
    """
    if activation not in (None, "silu", "swish"):
        raise ValueError("activation must be None, 'silu' or 'swish'")
    if weight.ndim == 3 and weight.shape[1] == 1:
        weight = weight[:, 0]
    if x.ndim != 2 or weight.ndim != 2 or conv_state.ndim != 3:
        raise ValueError("expected x [T, C], weight [C, W], conv_state [blocks, C, W-1]")
    tensors = [x, weight, conv_state, indices] + ([bias] if bias is not None else [])
    _require_cuda(*tensors)
    channels, width = weight.shape
    if x.shape[1] != channels or conv_state.shape[1:] != (channels, width - 1) or width < 1:
        raise ValueError("x, weight and conv_state disagree on channels or width")
    for name, tensor in (("x", x), ("weight", weight), ("conv_state", conv_state)):
        if tensor.dtype not in _FLOAT_DTYPES:
            raise ValueError(f"{name} must be FP32, BF16 or FP16")
    if bias is not None and (bias.shape != (channels,) or bias.dtype not in _FLOAT_DTYPES):
        raise ValueError("bias must be a floating [C] vector")
    boundaries = _boundaries(cu_seqlens, x.shape[0])
    _check_indices(indices, len(boundaries) - 1, conv_state.shape[0], x.device)
    from rl_engine.backends.shared.triton.linear_attn.causal_conv1d import (
        CausalConv1dSequenceFunction,
        build_tiles,
    )

    return CausalConv1dSequenceFunction.apply(
        x.contiguous(),
        weight.contiguous(),
        None if bias is None else bias.contiguous(),
        conv_state.contiguous(),
        # The kernels read slot ``i`` at ``indices + i``: a strided view (for
        # example a column of a scheduler's slot table) would name wrong slots.
        indices.contiguous(),
        torch.tensor(boundaries, dtype=torch.int64).to(x.device),
        build_tiles(boundaries, x.device),
        activation is not None,
    )
