# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict Kimi-K3.1 KDA q/k/v short convolution (``k31-kda-short-conv-v1``, RFC #924 item 27).

``csrc/cuda/linear_attn/k31_kda_short_conv.cu``: depthwise causal conv1d (kernel size 2..8,
Kimi-K3.1: 4, no bias) + SiLU with a frozen FP32 order, in three entry points that share one
device arithmetic:

* :func:`kda_short_conv` -- packed varlen prefill / training forward (autograd), returns
  ``(y, final_state)``;
* :func:`kda_short_conv_fused` -- the same over the concatenated ``[q | k | v]`` channels with
  three weight sets (one launch);
* :func:`kda_short_conv_decode_` -- one token per sequence, in-place state-pool update.

Chunked prefill + decode equals one-shot prefill bit for bit, and a sequence's bytes never depend
on the other sequences of the pack. The torch golden with the identical order is
:mod:`rl_engine.reference.linear_attn.k31_short_conv`. ``initial_state`` / ``final_state`` are
conv-cache tensors and carry no gradient.
"""

from __future__ import annotations

import torch

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.reference.linear_attn.k31_short_conv import BWD_TILE

__all__ = [
    "K31_SHORT_CONV_PROFILE",
    "conv_weight_from_checkpoint",
    "kda_short_conv",
    "kda_short_conv_decode_",
    "kda_short_conv_fused",
]

K31_SHORT_CONV_PROFILE = "k31-kda-short-conv-v1"
_SYMBOLS = ("k31_kda_short_conv_fwd", "k31_kda_short_conv_decode", "k31_kda_short_conv_bwd")
_MAX_K = 8


def _ext():
    if not (_EXT_AVAILABLE and _C is not None and all(hasattr(_C, s) for s in _SYMBOLS)):
        raise RuntimeError(
            "kda_short_conv needs the compiled rl_engine._C extension with the "
            "k31_kda_short_conv kernels (CUDA build); there is no silent fallback"
        )
    return _C


def conv_weight_from_checkpoint(weight: torch.Tensor) -> torch.Tensor:
    """``[C, 1, K]`` depthwise Conv1d weight of the checkpoint -> contiguous ``[C, K]``."""
    if weight.ndim != 3 or weight.shape[1] != 1:
        raise ValueError(f"checkpoint conv weight must be [C, 1, K], got {tuple(weight.shape)}")
    return weight[:, 0, :].contiguous()


def _check_weight(x: torch.Tensor, weight: torch.Tensor) -> int:
    if weight.ndim != 2 or weight.shape[0] != x.shape[1]:
        raise ValueError(f"weight must be [C={x.shape[1]}, K], got {tuple(weight.shape)}")
    if weight.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"weight must be BF16 or FP32, got {weight.dtype}")
    if weight.device != x.device or not weight.is_contiguous():
        raise ValueError("weight must be contiguous and on the input device")
    K = weight.shape[1]
    if not 2 <= K <= _MAX_K:
        raise ValueError(f"kernel size must be in [2, {_MAX_K}] (Kimi-K3.1: 4), got {K}")
    return K


def _check_x(x: torch.Tensor, name: str = "x") -> None:
    if not x.is_cuda or torch.version.hip is not None:
        raise ValueError(f"{name} must be a CUDA tensor (the kernel is CUDA-only)")
    if x.dtype != torch.bfloat16:
        raise ValueError(f"{name} must be BF16, got {x.dtype}")
    if x.ndim != 2:
        raise ValueError(f"{name} must be 2-D [rows, C], got {tuple(x.shape)}")
    if not x.is_contiguous() or x.data_ptr() % 16:
        raise ValueError(f"{name} must be contiguous and 16-byte aligned")
    if x.shape[1] % 8 or x.shape[1] == 0:
        raise ValueError(f"{name} channel count must be a positive multiple of 8")


def _check_state(state: torch.Tensor, name: str, x, K: int, rows: int | None) -> None:
    ok = (
        state.ndim == 3
        and state.shape[1] == x.shape[1]
        and state.shape[2] == K - 1
        and (rows is None or state.shape[0] == rows)
        and state.dtype == torch.bfloat16
        and state.device == x.device
        and state.is_contiguous()
        and state.data_ptr() % 16 == 0
    )
    if not ok:
        raise ValueError(
            f"{name} must be contiguous BF16 [{'N' if rows is None else rows}, "
            f"{x.shape[1]}, {K - 1}] on {x.device}"
        )


def _cu_device(cu_seqlens: torch.Tensor, T: int, device) -> tuple[torch.Tensor, int]:
    if not torch.is_tensor(cu_seqlens) or cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
        raise ValueError("cu_seqlens must be a 1-D tensor [N + 1]")
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError("cu_seqlens must be int32 or int64")
    bounds = cu_seqlens.tolist()
    if bounds[0] != 0 or bounds[-1] != T or any(
        b < a for a, b in zip(bounds, bounds[1:], strict=False)
    ):
        raise ValueError(f"cu_seqlens must be non-decreasing, start at 0 and end at T={T}")
    if cu_seqlens.device == device and cu_seqlens.dtype == torch.int32:
        return cu_seqlens.contiguous(), len(bounds) - 1
    return torch.tensor(bounds, dtype=torch.int32, device=device), len(bounds) - 1


class _ShortConvFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, cu_dev, initial_state):
        N = cu_dev.numel() - 1
        K = weight.shape[1]
        y = torch.empty_like(x)
        fin = torch.empty((N, x.shape[1], K - 1), dtype=x.dtype, device=x.device)
        _ext().k31_kda_short_conv_fwd(x, weight, cu_dev, initial_state, y, fin)
        ctx.save_for_backward(x, weight, cu_dev, initial_state)
        ctx.mark_non_differentiable(fin)
        return y, fin

    @staticmethod
    def backward(ctx, dy, _dfin):
        x, weight, cu_dev, initial_state = ctx.saved_tensors
        need_dx, need_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        dy = dy.to(torch.bfloat16).contiguous()
        dx, dw = _ext().k31_kda_short_conv_bwd(
            x, weight, cu_dev, initial_state, dy, bool(need_dx), bool(need_dw)
        )
        return (dx if need_dx else None), (dw if need_dw else None), None, None


def kda_short_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed prefill: ``y = SiLU(causal_conv(x))`` and the final conv state.

    ``x`` BF16 ``[T, C]`` (``C % 8 == 0``), ``weight`` ``[C, K]`` BF16 or FP32 (``K`` in 2..8),
    ``cu_seqlens`` ``[N + 1]`` (host or device), ``initial_state`` optional BF16 ``[N, C, K-1]``
    (zero if absent; ``state[:, :, -1]`` is the most recent raw input). Returns ``y`` ``[T, C]``
    BF16 and ``final_state`` ``[N, C, K-1]`` (the last K-1 raw inputs of each sequence, crossing
    chunk boundaries). Differentiable w.r.t. ``x`` and ``weight`` (deterministic backward).
    """
    _check_x(x)
    K = _check_weight(x, weight)
    cu_dev, N = _cu_device(cu_seqlens, x.shape[0], x.device)
    if initial_state is not None:
        _check_state(initial_state, "initial_state", x, K, N)
    return _ShortConvFn.apply(x, weight, cu_dev, initial_state)


def kda_short_conv_fused(
    x: torch.Tensor,
    weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    cu_seqlens: torch.Tensor,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One launch over the concatenated ``[q | k | v]`` channels with three weight sets.

    ``x`` is ``[T, Cq + Ck + Cv]``; the result is bitwise the concatenation of three separate
    :func:`kda_short_conv` calls (the conv is depthwise).
    """
    if len(weights) != 3:
        raise ValueError("weights must be the (q, k, v) conv weights")
    if any(w.ndim != 2 for w in weights) or len({w.shape[1] for w in weights}) != 1:
        raise ValueError("q/k/v conv weights must be [C_i, K] with one common K")
    if len({w.dtype for w in weights}) != 1:
        raise ValueError("q/k/v conv weights must share one dtype")
    if any(w.device != x.device for w in weights):
        raise ValueError("q/k/v conv weights must be on the input device")
    if any(w.shape[0] == 0 or w.shape[0] % 8 for w in weights):
        raise ValueError("each q/k/v channel count must be a positive multiple of 8")
    if sum(w.shape[0] for w in weights) != x.shape[-1]:
        raise ValueError("x channel count must equal Cq + Ck + Cv")
    return kda_short_conv(x, torch.cat(list(weights), dim=0), cu_seqlens, initial_state)


@torch.no_grad()
def kda_short_conv_decode_(
    x: torch.Tensor,
    weight: torch.Tensor,
    state_pool: torch.Tensor,
    slots: torch.Tensor,
    *,
    check_slots: bool = True,
) -> torch.Tensor:
    """Decode step: one token per sequence, state shifted in place for ``slots``.

    ``x`` BF16 ``[N, C]``, ``state_pool`` BF16 ``[S, C, K-1]``, ``slots`` int64 ``[N]`` (unique).
    ``check_slots=False`` skips the range/uniqueness check (a device-to-host sync) for callers
    that own the slot allocator or capture CUDA graphs. Returns ``y`` ``[N, C]``.
    """
    _check_x(x)
    K = _check_weight(x, weight)
    _check_state(state_pool, "state_pool", x, K, None)
    if (
        not torch.is_tensor(slots)
        or slots.shape != (x.shape[0],)
        or slots.dtype != torch.int64
        or slots.device != x.device
        or not slots.is_contiguous()
    ):
        raise ValueError("slots must be contiguous int64 [N] on the input device")
    if check_slots and slots.numel():
        if bool((slots < 0).any()) or bool((slots >= state_pool.shape[0]).any()):
            raise ValueError("slots must be in range [0, S)")
        if slots.unique().numel() != slots.numel():
            raise ValueError("slots must be unique")
    y = torch.empty_like(x)
    _ext().k31_kda_short_conv_decode(x, weight, state_pool, slots, y)
    return y


assert BWD_TILE == 256  # kBwdTile in k31_kda_short_conv.cu
