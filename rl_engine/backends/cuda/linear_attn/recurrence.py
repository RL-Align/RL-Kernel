# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Gated DeltaNet FP32 token-serial canonical recurrence, CUDA (RFC #954 row 20).

One arithmetic for prefill, decode, cached continuation and the training forward (the
header of ``csrc/cuda/linear_attn/gdn_recurrence.cu`` pins it): per token, per value head and
value row, ``D = S * exp(g)``, ``delta = (v - R(D * k)) * beta``, ``U = D + delta * k``,
``out = R(U * q)`` and ``S = U`` rounded to the state dtype after every token, with ``R`` the
lane-strided FP32 fold plus xor butterfly of the row 19 L2 norm. All operations are explicit
IEEE round-to-nearest intrinsics. The state of a token depends only on earlier tokens of its
sequence, so output and state are invariant to chunk boundaries, packing, batch composition
and the state slot. The state bank is returned out of place.

Qwen3.8-27B: 16 q/k heads, 48 value heads, K = V = 128, state ``[slots, 48, 128, 128]`` V-major.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from rl_engine.backends.extension import _C, _EXT_AVAILABLE

RECURRENCE_BACKEND_ID = "rlkernel.gdn_recurrence_token_serial.cuda.v1"


class GdnCheckpoints(NamedTuple):
    """States saved by a checkpointing forward, together with the interval they were taken at.

    ``states[n, j]`` is the state of sequence ``n`` before its token ``j * interval``.
    """

    states: torch.Tensor  # [N, ceil(max_len / interval), HV, V, K] in the state dtype
    interval: int


def validate_checkpoints(ckpt: GdnCheckpoints, state: torch.Tensor, cu32: torch.Tensor) -> None:
    """Fail closed unless ``ckpt`` has the shape, dtype and device of this packed call."""
    if not isinstance(ckpt, GdnCheckpoints) or ckpt.interval <= 0:
        raise ValueError("ckpt must be the GdnCheckpoints returned by the forward")
    lengths = (cu32[1:] - cu32[:-1]).tolist()
    nchunks = (max(lengths, default=0) + ckpt.interval - 1) // ckpt.interval
    shape = (len(lengths), nchunks, *state.shape[1:])
    states = ckpt.states
    if states.shape != shape:
        raise ValueError(f"ckpt.states must be {shape}, got {tuple(states.shape)}")
    if states.dtype != state.dtype or states.device != state.device or not states.is_contiguous():
        raise ValueError("ckpt.states must be contiguous in the dtype and on the device of state")


def validate_recurrence_arguments(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    slots: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate a packed call; return ``(cu_seqlens int32, slots int64)`` on the input device."""
    if q.ndim != 3 or q.shape != k.shape or q.dtype != torch.float32 or k.dtype != torch.float32:
        raise ValueError("q and k must be FP32 [T, H, K]")
    tokens, heads, dim = q.shape
    if heads <= 0 or dim <= 0:
        raise ValueError("H and K must be positive")
    if v.ndim != 3 or v.shape[0] != tokens or v.shape[2] != dim or v.shape[1] % heads:
        raise ValueError("v must be [T, HV, V] with V == K and HV a multiple of H")
    if not v.shape[1]:
        raise ValueError("HV must be positive")
    hv = v.shape[1]
    if v.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError("v must be FP32, BF16 or FP16")
    for name, tensor in (("g", g), ("beta", beta)):
        if tensor.shape != (tokens, hv) or tensor.dtype != torch.float32:
            raise ValueError(f"{name} must be FP32 [T, HV]")
    if state.ndim != 4 or state.shape[1:] != (hv, dim, dim):
        raise ValueError("state must be [slots, HV, V, K]")
    if state.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("state must be FP32 or BF16")
    for name, tensor in (("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta), ("state", state)):
        if tensor.device != q.device or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous on the device of q")
    if cu_seqlens.ndim != 1 or cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError("cu_seqlens must be an int32/int64 vector")
    bounds = cu_seqlens.cpu().tolist()
    if not bounds or bounds[0] != 0 or bounds[-1] != tokens:
        raise ValueError("cu_seqlens must start at 0 and end at T")
    if any(b < a for a, b in zip(bounds, bounds[1:])):
        raise ValueError("cu_seqlens must be nondecreasing")
    if slots.shape != (len(bounds) - 1,) or slots.dtype not in (torch.int32, torch.int64):
        raise ValueError("slots must be an int vector with one entry per sequence")
    slot_list = slots.cpu().tolist()
    if any(s < 0 or s >= state.shape[0] for s in slot_list) or len(set(slot_list)) != len(
        slot_list
    ):
        raise ValueError("slots must be unique, nonnegative and inside the state bank")
    return (
        torch.as_tensor(bounds, dtype=torch.int32, device=q.device),
        torch.as_tensor(slot_list, dtype=torch.int64, device=q.device),
    )


def gdn_recurrence_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    slots: torch.Tensor,
    *,
    out_fp32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(out [T, HV, V], new_state)``; ``out`` is FP32 or the dtype of ``v``."""
    if not (_EXT_AVAILABLE and hasattr(_C, "gdn_recurrence_token_serial")):
        raise RuntimeError("gdn recurrence CUDA extension is unavailable; rebuild rl_engine._C")
    if not q.is_cuda:
        raise ValueError("q must be a CUDA tensor")
    cu32, slots64 = validate_recurrence_arguments(q, k, v, g, beta, state, cu_seqlens, slots)
    out, new_state, _ = _C.gdn_recurrence_token_serial(
        q, k, v, g, beta, state, cu32, slots64, out_fp32, 0
    )
    return out, new_state


def gdn_recurrence_with_checkpoints_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    slots: torch.Tensor,
    *,
    interval: int,
    out_fp32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, GdnCheckpoints]:
    """Like ``gdn_recurrence_cuda``; also return the ``GdnCheckpoints`` for the backward.

    The saved bits are those of the forward state, so the backward replay does not depend on
    ``interval``.
    """
    if not (_EXT_AVAILABLE and hasattr(_C, "gdn_recurrence_token_serial")):
        raise RuntimeError("gdn recurrence CUDA extension is unavailable; rebuild rl_engine._C")
    if interval <= 0:
        raise ValueError("interval must be positive")
    cu32, slots64 = validate_recurrence_arguments(q, k, v, g, beta, state, cu_seqlens, slots)
    out, new_state, states = _C.gdn_recurrence_token_serial(
        q, k, v, g, beta, state, cu32, slots64, out_fp32, int(interval)
    )
    return out, new_state, GdnCheckpoints(states, int(interval))
