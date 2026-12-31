# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Packed causal depthwise conv1d with a boundary-state bank, CUDA (RFC #954 row 18).

The arithmetic is the one of ``rl_engine.reference.linear_attn.causal_conv1d``
applied token by token (see the header of ``csrc/cuda/linear_attn/causal_conv1d.cu``):
the incoming token is rounded to the cache dtype, products are rounded to the
promoted cache / weight dtype, the FP32 accumulation starts at ``0 + bias`` and adds
the taps in order, then ``silu(a) = a / (1 + exp(-a))`` and a cast to the input dtype.
A token's output reads only the W - 1 previous tokens of its sequence (or the cached
state), so the output and the new state do not depend on the packing or on where a
sequence is split.

Qwen3.8-27B: ``C = 10240`` channels (q|k|v), ``W = 4``, state ``[slots, 10240, 3]``.
"""

from __future__ import annotations

import torch

from rl_engine.backends.extension import _C, _EXT_AVAILABLE

CAUSAL_CONV1D_BACKEND_ID = "rlkernel.gdn_causal_conv1d.cuda.v1"


def prepare_packed_arguments(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    slots: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate the packed call and return ``(cu_seqlens int32, slots int64)`` on ``x.device``."""
    if x.ndim != 2 or weight.ndim != 2 or state.ndim != 3:
        raise ValueError("expected x [T, C], weight [C, W] and state [slots, C, W-1]")
    channels, width = weight.shape
    if (
        x.shape[1] != channels
        or state.shape[1:] != (channels, width - 1)
        or width < 2
        or not channels
    ):
        raise ValueError("x, weight and state disagree on channels or width")
    for name, tensor in (("x", x), ("weight", weight), ("state", state)):
        if tensor.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            raise ValueError(f"{name} must be FP32, BF16 or FP16")  # the kernel computes in FP32
        if tensor.device != x.device:
            raise ValueError(f"{name} must be on the input device")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if (
        cu_seqlens.ndim != 1
        or cu_seqlens.numel() < 1
        or cu_seqlens.dtype
        not in (
            torch.int32,
            torch.int64,
        )
    ):
        raise ValueError("cu_seqlens must be a nonempty int32/int64 vector")
    bounds = cu_seqlens.cpu().tolist()
    if bounds[0] != 0 or bounds[-1] != x.shape[0] or any(b < a for a, b in zip(bounds, bounds[1:])):
        raise ValueError("cu_seqlens must be nondecreasing and span [0, T]")
    if slots.shape != (len(bounds) - 1,) or slots.dtype not in (torch.int32, torch.int64):
        raise ValueError("slots must be an int vector with one entry per sequence")
    slot_list = slots.cpu().tolist()
    if any(s < 0 or s >= state.shape[0] for s in slot_list) or len(set(slot_list)) != len(
        slot_list
    ):
        raise ValueError("slots must be unique, nonnegative and inside the state bank")
    return (
        torch.as_tensor(bounds, dtype=torch.int32, device=x.device),
        torch.as_tensor(slot_list, dtype=torch.int64, device=x.device),
    )


def validate_conv_bias(bias: torch.Tensor | None, weight: torch.Tensor, x: torch.Tensor) -> None:
    """A given ``bias`` must be ``[C]`` in the weight dtype on ``x.device``."""
    if bias is None:
        return
    if bias.shape != (weight.shape[0],) or bias.dtype != weight.dtype or bias.device != x.device:
        raise ValueError("bias must be [C] with the weight dtype on the input device")


def causal_conv1d_packed_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    slots: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    activation: str | None = "silu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(out [T, C] in x.dtype, new_state)``; ``state`` is not modified."""
    if not (_EXT_AVAILABLE and hasattr(_C, "causal_conv1d_packed_forward")):
        raise RuntimeError("causal_conv1d CUDA extension is unavailable; rebuild rl_engine._C")
    if activation not in (None, "silu", "swish"):
        raise ValueError(f"activation must be None, 'silu' or 'swish', got {activation!r}")
    if not x.is_cuda:
        raise ValueError("x must be a CUDA tensor")
    cu32, slots64 = prepare_packed_arguments(x, weight, state, cu_seqlens, slots)
    validate_conv_bias(bias, weight, x)
    out, new_state = _C.causal_conv1d_packed_forward(
        x,
        weight,
        None if bias is None else bias.contiguous(),
        state,
        cu32,
        slots64,
        activation is not None,
    )
    return out, new_state
