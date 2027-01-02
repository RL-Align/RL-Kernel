# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Hy4.1-flash 512-token SWA Gated MLA + FP32 Sink (RFC #1408 item 14).

Implements causal 512-token sliding-window attention (``[t - 511, t] ∩ sample_bounds``)
with FP32 ``learnable_sink_param`` (softmax denominator ONLY) and elementwise
``sigmoid(linear_gate)`` across:
1. Full prefill (batched ``[B, H, S, D]`` or packed varlen ``[T, H, D]`` + ``cu_seqlens``),
2. Arbitrary chunked prefill,
3. Evicting 512-slot ring-buffer cached decode (:class:`Hy41SwaKvCache`),
4. Exact atomic-free backward (``dQ``, ``dK``, ``dV``, ``d_sink``, ``d_gate``).

All four forward execution modes share the exact same sample-local ``BLOCK_N = 32``
key-tile reduction order, yielding **0-bit parity** across prefill, chunked
prefill, packed multi-sample sequences, and ring-buffer cached decode.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from rl_engine.backends.shared.triton.hy41_flash.swa_mla import (
    _MAX_CUDA_GRID_Y,
    SWA_BWD_DKV_KERNEL_ID,
    SWA_BWD_DQ_KERNEL_ID,
    SWA_BWD_DSINK_KERNEL_ID,
    SWA_GATE_BWD_KERNEL_ID,
    swa_packed_backward_triton,
    swa_packed_forward_triton,
    swa_sigmoid_gate_backward_triton,
    swa_sigmoid_gate_forward_triton,
)
from rl_engine.ops.autograd.backward_runtime import record_backward

CONTRACT = "hy41-swa-512-mla-v1"
HY41_SWA_WINDOW = 512
HY41_SWA_NUM_HEADS = 64
HY41_SWA_QK_HEAD_DIM = 256
HY41_SWA_V_HEAD_DIM = 256


_INTEGER_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def _resolve_scale(scale: float | None, d_qk: int) -> float:
    if scale is None:
        return float(d_qk ** (-0.5))
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise TypeError(f"scale must be a real number, got {type(scale).__name__} ({scale!r})")
    resolved = float(scale)
    if not math.isfinite(resolved):
        raise ValueError(f"scale must be finite, got {scale!r}")
    return resolved


def _check_pow2_head_dim(dim: int, label: str) -> None:
    if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0 or (dim & (dim - 1)) != 0:
        raise ValueError(f"{label} must be a positive power of two, got {dim!r}")


def _validate_cu_seqlens(cu_seqlens: Sequence[int] | Tensor, total_tokens: int) -> list[int]:
    if isinstance(cu_seqlens, Tensor):
        if cu_seqlens.dtype not in _INTEGER_DTYPES:
            raise TypeError(f"cu_seqlens must have an integer dtype, got {cu_seqlens.dtype}")
        if cu_seqlens.ndim != 1:
            raise ValueError(f"cu_seqlens tensor must be 1-D, got {tuple(cu_seqlens.shape)}")
        vals = [int(v) for v in cu_seqlens.detach().cpu().tolist()]
    else:
        vals = []
        for v in cu_seqlens:
            if isinstance(v, bool) or not isinstance(v, int):
                raise TypeError(f"cu_seqlens elements must be ints, got {type(v).__name__}")
            vals.append(int(v))
    if len(vals) < 2 or vals[0] != 0 or vals[-1] != total_tokens:
        raise ValueError(f"cu_seqlens must start at 0 and end at {total_tokens}, got {vals}")
    for i in range(len(vals) - 1):
        if vals[i + 1] < vals[i]:
            raise ValueError(f"cu_seqlens must be non-decreasing, got {vals}")
    return vals


def _build_packed_metadata(
    cu_seqlens: list[int],
    *,
    device: torch.device,
    q_offsets: Sequence[int] | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Build ``(seq_ids, logical_pos, seq_starts, seq_lens, seq_offsets)`` int32 tensors."""
    num_seqs = len(cu_seqlens) - 1
    offsets = [0] * num_seqs if q_offsets is None else [int(v) for v in q_offsets]
    if len(offsets) != num_seqs:
        raise ValueError(f"q_offsets length ({len(offsets)}) != num_seqs ({num_seqs})")
    starts = cu_seqlens[:-1]
    lens = [cu_seqlens[i + 1] - cu_seqlens[i] for i in range(num_seqs)]
    seq_ids_list: list[int] = []
    pos_list: list[int] = []
    for r, (length, off) in enumerate(zip(lens, offsets, strict=True)):
        if off < 0:
            raise ValueError(f"q_offsets[{r}] must be >= 0, got {off}")
        seq_ids_list.extend([r] * length)
        pos_list.extend(range(off, off + length))
    return (
        torch.tensor(seq_ids_list, device=device, dtype=torch.int32),
        torch.tensor(pos_list, device=device, dtype=torch.int32),
        torch.tensor(starts, device=device, dtype=torch.int32),
        torch.tensor(lens, device=device, dtype=torch.int32),
        torch.tensor(offsets, device=device, dtype=torch.int32),
    )


class _Hy41SwaPackedFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        sinks: Tensor,
        q_seq_ids: Tensor,
        q_logical_pos: Tensor,
        k_seq_ids: Tensor,
        k_logical_pos: Tensor,
        q_seq_starts: Tensor,
        q_seq_lens: Tensor,
        q_seq_offsets: Tensor,
        k_seq_starts: Tensor,
        k_seq_lens: Tensor,
        scale: float,
        window_size: int,
    ) -> tuple[Tensor, Tensor]:
        out, lse = swa_packed_forward_triton(
            q,
            k,
            v,
            sinks,
            q_seq_ids=q_seq_ids,
            q_logical_pos=q_logical_pos,
            k_seq_starts=k_seq_starts,
            k_seq_lens=k_seq_lens,
            scale=scale,
            window_size=window_size,
            ring_capacity=0,
        )
        ctx.save_for_backward(
            q,
            k,
            v,
            sinks,
            out,
            lse,
            q_seq_ids,
            q_logical_pos,
            k_seq_ids,
            k_logical_pos,
            q_seq_starts,
            q_seq_lens,
            q_seq_offsets,
            k_seq_starts,
            k_seq_lens,
        )
        ctx.scale = float(scale)
        ctx.window_size = int(window_size)
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    def backward(ctx, grad_out: Tensor | None, _grad_lse):
        (
            q,
            k,
            v,
            sinks,
            out,
            lse,
            q_seq_ids,
            q_logical_pos,
            k_seq_ids,
            k_logical_pos,
            q_seq_starts,
            q_seq_lens,
            q_seq_offsets,
            k_seq_starts,
            k_seq_lens,
        ) = ctx.saved_tensors
        need_dq = ctx.needs_input_grad[0]
        need_dk = ctx.needs_input_grad[1]
        need_dv = ctx.needs_input_grad[2]
        need_dsink = ctx.needs_input_grad[3]
        if grad_out is None or not (need_dq or need_dk or need_dv or need_dsink):
            return (None,) * 15
        dq, dk, dv, dsink = swa_packed_backward_triton(
            q,
            k,
            v,
            sinks,
            out,
            lse,
            grad_out,
            q_seq_ids=q_seq_ids,
            q_logical_pos=q_logical_pos,
            k_seq_ids=k_seq_ids,
            k_logical_pos=k_logical_pos,
            q_seq_starts=q_seq_starts,
            q_seq_lens=q_seq_lens,
            q_seq_offsets=q_seq_offsets,
            k_seq_starts=k_seq_starts,
            k_seq_lens=k_seq_lens,
            scale=ctx.scale,
            window_size=ctx.window_size,
            need_dq=need_dq,
            need_dkv=(need_dk or need_dv),
            need_dsink=need_dsink,
        )
        t_q, h_size = q.shape[:2]
        t_k = k.shape[0]
        launched = []
        if need_dq and t_q > 0 and h_size > 0:
            launched.append(SWA_BWD_DQ_KERNEL_ID)
        if (need_dk or need_dv) and t_k > 0 and t_q > 0 and h_size > 0:
            launched.append(SWA_BWD_DKV_KERNEL_ID)
        if need_dsink and t_q > 0 and h_size > 0:
            launched.append(SWA_BWD_DSINK_KERNEL_ID)
        if launched:
            record_backward(
                "hy41_swa_512_mla",
                kernel_id="+".join(launched),
                impl="exact_hy41_swa_512_atomic_free_bwd",
                family="triton",
            )
        return (
            dq,
            dk if need_dk else None,
            dv if need_dv else None,
            dsink,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _Hy41SwaGateMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, gate: Tensor) -> Tensor:
        ctx.save_for_backward(x, gate)
        return swa_sigmoid_gate_forward_triton(x, gate)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x, gate = ctx.saved_tensors
        need_x = ctx.needs_input_grad[0]
        need_g = ctx.needs_input_grad[1]
        dx, dg = swa_sigmoid_gate_backward_triton(x, gate, grad_out, need_x=need_x, need_g=need_g)
        if x.numel() > 0 and (need_x or need_g):
            record_backward(
                "hy41_swa_gate_mul",
                kernel_id=SWA_GATE_BWD_KERNEL_ID,
                impl="exact_hy41_swa_gate_mul_bwd",
                family="triton",
            )
        return dx, dg


def hy41_swa_512_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    sinks: Tensor,
    *,
    cu_seqlens_q: Sequence[int] | Tensor | None = None,
    cu_seqlens_k: Sequence[int] | Tensor | None = None,
    q_offsets: Sequence[int] | None = None,
    gate: Tensor | None = None,
    scale: float | None = None,
    window_size: int = HY41_SWA_WINDOW,
    return_lse: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Deterministic causal SWA-512 Gated MLA + FP32 Sink attention.

    Supports both packed varlen ``[T, H, D]`` (with ``cu_seqlens_q`` / ``cu_seqlens_k``)
    and batched ``[B, H, S, D]`` inputs. Optional elementwise ``gate`` applies
    ``out * sigmoid(gate)`` deterministically.
    """
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")
    if not (q.is_cuda and k.is_cuda and v.is_cuda and sinks.is_cuda):
        raise ValueError("q, k, v, and sinks must be on CUDA")
    if k.device != q.device or v.device != q.device or sinks.device != q.device:
        raise ValueError(
            f"q, k, v, and sinks must be on the same CUDA device, got "
            f"{q.device}/{k.device}/{v.device}/{sinks.device}"
        )
    if sinks.dtype != torch.float32 or sinks.ndim != 1:
        raise TypeError(
            f"learnable_sink_param must be 1-D float32, got {sinks.dtype} {sinks.shape}"
        )
    if q.dtype not in (torch.bfloat16, torch.float32) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise TypeError(
            f"q, k, v must share bfloat16/float32 dtype, got {q.dtype}/{k.dtype}/{v.dtype}"
        )

    batched = q.ndim == 4
    if batched:
        if k.ndim != 4 or v.ndim != 4:
            raise ValueError("batched q requires 4-D [B, H, S, D] k and v")
        if cu_seqlens_q is not None or cu_seqlens_k is not None:
            raise ValueError("cu_seqlens is only valid for 3-D packed [T, H, D] inputs")
        b_size, h_size, s_q, d_qk = q.shape
        _, _, s_k, d_v = v.shape
        if k.shape[:2] != (b_size, h_size) or k.shape[:3] != v.shape[:3]:
            raise ValueError(
                f"incompatible shapes q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
            )
        q_3d = q.transpose(1, 2).reshape(b_size * s_q, h_size, d_qk)
        k_3d = k.transpose(1, 2).reshape(b_size * s_k, h_size, d_qk)
        v_3d = v.transpose(1, 2).reshape(b_size * s_k, h_size, d_v)
        cu_q = [i * s_q for i in range(b_size + 1)]
        cu_k = [i * s_k for i in range(b_size + 1)]
        expected_out_shape: tuple[int, ...] = (b_size, h_size, s_q, d_v)
    elif q.ndim == 3:
        if k.ndim != 3 or v.ndim != 3:
            raise ValueError("packed q requires 3-D [T, H, D] k and v")
        if k.shape[0] != v.shape[0]:
            raise ValueError(
                f"packed k and v token lengths must match, got k={k.shape[0]} vs v={v.shape[0]}"
            )
        q_3d, k_3d, v_3d = q, k, v
        t_q, h_size, d_qk = q_3d.shape
        t_k, _, d_v = v_3d.shape
        cu_q = [0, t_q] if cu_seqlens_q is None else _validate_cu_seqlens(cu_seqlens_q, t_q)
        cu_k = [0, t_k] if cu_seqlens_k is None else _validate_cu_seqlens(cu_seqlens_k, t_k)
        if len(cu_q) != len(cu_k):
            raise ValueError(
                f"cu_seqlens_q ({len(cu_q) - 1} seqs) != cu_seqlens_k ({len(cu_k) - 1} seqs)"
            )
        expected_out_shape = (t_q, h_size, d_v)
    else:
        raise ValueError(f"q must be 3-D [T, H, D] or 4-D [B, H, S, D], got {tuple(q.shape)}")

    if sinks.shape[0] != h_size:
        raise ValueError(f"sinks length ({sinks.shape[0]}) != num_heads ({h_size})")
    if k_3d.shape[1] != h_size or v_3d.shape[1] != h_size or k_3d.shape[2] != d_qk:
        raise ValueError(
            f"incompatible shapes q={tuple(q_3d.shape)}, k={tuple(k_3d.shape)}, "
            f"v={tuple(v_3d.shape)}"
        )
    if gate is not None:
        if gate.device != q.device:
            raise ValueError(f"gate must be on {q.device}, got {gate.device}")
        if tuple(gate.shape) != expected_out_shape or gate.dtype != q.dtype:
            raise ValueError(
                f"gate shape/dtype ({tuple(gate.shape)}, {gate.dtype}) != "
                f"expected ({expected_out_shape}, {q.dtype})"
            )

    _check_pow2_head_dim(d_qk, "d_qk")
    _check_pow2_head_dim(d_v, "d_v")
    resolved_scale = _resolve_scale(scale, d_qk)
    q_seq_ids, q_pos, q_starts, q_lens, q_offs = _build_packed_metadata(
        cu_q, device=q.device, q_offsets=q_offsets
    )
    k_seq_ids, k_pos, k_starts, k_lens, _ = _build_packed_metadata(cu_k, device=q.device)

    out_3d, lse_2d = _Hy41SwaPackedFn.apply(
        q_3d,
        k_3d,
        v_3d,
        sinks,
        q_seq_ids,
        q_pos,
        k_seq_ids,
        k_pos,
        q_starts,
        q_lens,
        q_offs,
        k_starts,
        k_lens,
        resolved_scale,
        int(window_size),
    )

    if batched:
        out = out_3d.reshape(b_size, s_q, h_size, d_v).transpose(1, 2).contiguous()
        lse = lse_2d.reshape(b_size, s_q, h_size).transpose(1, 2).contiguous()
    else:
        out = out_3d
        lse = lse_2d

    if gate is not None:
        out = _Hy41SwaGateMulFn.apply(out, gate)

    return (out, lse) if return_lse else out


class Hy41SwaKvCache:
    """Inference-only evicting ring-buffer KV cache for Hy4.1-flash 512-token SWA.

    Stores only the latest ``capacity`` (default ``512``) KV tokens per sample in
    slot ``logical_pos % capacity``, while preserving the exact sample-local
    ``BLOCK_N = 32`` logical reduction order so cached decode and chunked prefill
    match full unevicted prefill bit-for-bit.

    Because evicted KV tokens cannot participate in autograd backward,
    :meth:`append_and_attend` is strictly inference-only and rejects gradient-bearing
    inputs when ``torch.is_grad_enabled()`` is True.
    """

    def __init__(
        self,
        *,
        num_seqs: int,
        num_heads: int,
        d_qk: int = HY41_SWA_QK_HEAD_DIM,
        d_v: int = HY41_SWA_V_HEAD_DIM,
        window_size: int = HY41_SWA_WINDOW,
        capacity: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
    ) -> None:
        if num_seqs < 1 or num_heads < 1 or window_size < 1:
            raise ValueError("num_seqs, num_heads, and window_size must be >= 1")
        if num_heads > _MAX_CUDA_GRID_Y:
            raise ValueError(
                f"num_heads={num_heads} exceeds CUDA gridDim.y limit ({_MAX_CUDA_GRID_Y})"
            )
        _check_pow2_head_dim(d_qk, "d_qk")
        _check_pow2_head_dim(d_v, "d_v")
        if dtype not in (torch.bfloat16, torch.float32):
            raise TypeError(f"cache dtype must be bfloat16/float32, got {dtype}")
        cap = window_size if capacity is None else int(capacity)
        if cap < window_size:
            raise ValueError(f"ring capacity ({cap}) must be >= window_size ({window_size})")
        self.num_seqs = int(num_seqs)
        self.num_heads = int(num_heads)
        self.d_qk = int(d_qk)
        self.d_v = int(d_v)
        self.window_size = int(window_size)
        self.capacity = cap
        self.dtype = dtype
        self.device = torch.device(device)

        self.k_buf = torch.zeros(
            (self.num_seqs * self.capacity, self.num_heads, self.d_qk),
            dtype=dtype,
            device=self.device,
        )
        self.device = self.k_buf.device
        self.v_buf = torch.zeros(
            (self.num_seqs * self.capacity, self.num_heads, self.d_v),
            dtype=dtype,
            device=self.device,
        )
        self.seq_lens = [0] * self.num_seqs
        self.k_seq_starts = torch.tensor(
            [r * self.capacity for r in range(self.num_seqs)],
            device=self.device,
            dtype=torch.int32,
        )

    def append_and_attend(
        self,
        q: Tensor,
        k_new: Tensor,
        v_new: Tensor,
        sinks: Tensor,
        *,
        cu_seqlens_q: Sequence[int] | Tensor | None = None,
        gate: Tensor | None = None,
        scale: float | None = None,
        return_lse: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Append chunk/decode KV into the ring buffer and run inference-only SWA-512 attention."""
        # 1. Fail-closed input, dimension, scale, and inference-only validation before ANY mutation.
        _check_pow2_head_dim(self.d_qk, "d_qk")
        _check_pow2_head_dim(self.d_v, "d_v")
        if self.num_heads > _MAX_CUDA_GRID_Y:
            raise ValueError(
                f"num_heads={self.num_heads} exceeds CUDA gridDim.y limit ({_MAX_CUDA_GRID_Y})"
            )
        resolved_scale = _resolve_scale(scale, self.d_qk)
        if torch.is_grad_enabled():
            grad_inputs = [
                name
                for name, tensor in (
                    ("q", q),
                    ("k_new", k_new),
                    ("v_new", v_new),
                    ("sinks", sinks),
                    ("gate", gate),
                )
                if tensor is not None and tensor.requires_grad
            ]
            if grad_inputs:
                raise ValueError(
                    "Hy41SwaKvCache.append_and_attend is inference-only and does not support "
                    f"autograd backward; detach inputs or run under torch.no_grad() "
                    f"(got requires_grad=True on {', '.join(grad_inputs)})"
                )
        if q.ndim != 3 or k_new.ndim != 3 or v_new.ndim != 3:
            raise ValueError("q, k_new, and v_new must be packed 3-D [T, H, D]")
        t_q = q.shape[0]
        if k_new.shape[0] != t_q or v_new.shape[0] != t_q:
            raise ValueError("q, k_new, and v_new must have equal token counts")
        if (
            q.shape[1:] != (self.num_heads, self.d_qk)
            or k_new.shape[1:] != (self.num_heads, self.d_qk)
            or v_new.shape[1:] != (self.num_heads, self.d_v)
        ):
            raise ValueError(
                f"incompatible shapes q={tuple(q.shape)}, k_new={tuple(k_new.shape)}, "
                f"v_new={tuple(v_new.shape)}; expected H={self.num_heads}, "
                f"d_qk={self.d_qk}, d_v={self.d_v}"
            )
        if q.dtype != self.dtype or k_new.dtype != self.dtype or v_new.dtype != self.dtype:
            raise TypeError(
                f"q, k_new, v_new must match cache dtype {self.dtype}, "
                f"got {q.dtype}/{k_new.dtype}/{v_new.dtype}"
            )
        if self.dtype not in (torch.bfloat16, torch.float32):
            raise TypeError(f"cache dtype must be bfloat16/float32, got {self.dtype}")
        if sinks.dtype != torch.float32 or sinks.ndim != 1:
            raise TypeError(
                f"learnable_sink_param must be 1-D float32, got {sinks.dtype} {sinks.shape}"
            )
        if sinks.shape[0] != self.num_heads:
            raise ValueError(f"sinks length ({sinks.shape[0]}) != num_heads ({self.num_heads})")
        if (
            q.device != self.device
            or k_new.device != self.device
            or v_new.device != self.device
            or sinks.device != self.device
        ):
            raise ValueError(f"q, k_new, v_new, and sinks must all be on {self.device}")
        if gate is not None:
            if gate.device != self.device:
                raise ValueError(f"gate must be on {self.device}, got {gate.device}")
            expected_gate = (t_q, self.num_heads, self.d_v)
            if gate.dtype != self.dtype:
                raise TypeError(f"gate dtype ({gate.dtype}) != cache dtype ({self.dtype})")
            if tuple(gate.shape) != expected_gate:
                raise ValueError(f"gate shape ({tuple(gate.shape)}) != expected ({expected_gate})")

        if cu_seqlens_q is None:
            if self.num_seqs != 1:
                raise ValueError("cu_seqlens_q is required when num_seqs > 1")
            cu_q = [0, t_q]
        else:
            cu_q = _validate_cu_seqlens(cu_seqlens_q, t_q)
            if len(cu_q) - 1 != self.num_seqs:
                raise ValueError(
                    f"cu_seqlens_q has {len(cu_q) - 1} seqs, cache expects {self.num_seqs}"
                )

        # 2. Preflight capacity across ALL sequences before mutating any ring-buffer state.
        pending_updates: list[tuple[int, int, int, int]] = []
        for r in range(self.num_seqs):
            s0, s1 = cu_q[r], cu_q[r + 1]
            count = s1 - s0
            if count == 0:
                continue
            start_pos = self.seq_lens[r]
            earliest_needed = max(0, start_pos - (self.window_size - 1))
            live_span = (start_pos + count) - earliest_needed
            if live_span > self.capacity:
                raise ValueError(
                    f"chunk of {count} tokens at pos {start_pos} (seq {r}) requires {live_span} "
                    f"simultaneously live KV slots, exceeding ring capacity {self.capacity}"
                )
            pending_updates.append((r, s0, s1, start_pos))

        if self.device.type != "cuda":
            raise ValueError(f"Hy41SwaKvCache.append_and_attend requires CUDA, got {self.device}")

        # 3. Commit ring-buffer updates atomically after all checks pass.
        q_offsets = list(self.seq_lens)
        for r, s0, s1, start_pos in pending_updates:
            count = s1 - s0
            slots = (
                torch.arange(start_pos, start_pos + count, device=self.device, dtype=torch.long)
                % self.capacity
            ) + r * self.capacity
            self.k_buf.index_copy_(0, slots, k_new[s0:s1].detach())
            self.v_buf.index_copy_(0, slots, v_new[s0:s1].detach())
            self.seq_lens[r] = start_pos + count

        q_seq_ids, q_pos, _, _, _ = _build_packed_metadata(
            cu_q, device=self.device, q_offsets=q_offsets
        )
        k_lens = torch.tensor(self.seq_lens, device=self.device, dtype=torch.int32)

        with torch.no_grad():
            out, lse = swa_packed_forward_triton(
                q,
                self.k_buf,
                self.v_buf,
                sinks,
                q_seq_ids=q_seq_ids,
                q_logical_pos=q_pos,
                k_seq_starts=self.k_seq_starts,
                k_seq_lens=k_lens,
                scale=resolved_scale,
                window_size=self.window_size,
                ring_capacity=self.capacity,
            )
            if gate is not None:
                out = swa_sigmoid_gate_forward_triton(out, gate)
        return (out, lse) if return_lse else out


def hy41_swa_512_attention_reference_fp64(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    sinks: Tensor,
    *,
    cu_seqlens_q: Sequence[int] | Tensor | None = None,
    cu_seqlens_k: Sequence[int] | Tensor | None = None,
    q_offsets: Sequence[int] | None = None,
    gate: Tensor | None = None,
    scale: float | None = None,
    window_size: int = HY41_SWA_WINDOW,
    buggy_retain_t_minus_w: bool = False,
) -> tuple[Tensor, Tensor]:
    """Independent FP64 masked oracle for packed SWA-512 + FP32 sink attention.

    Setting ``buggy_retain_t_minus_w=True`` (window ``[t - W, t]`` instead of
    ``[t - W + 1, t]``) is ONLY for negative-control testing.
    """
    t_q, h_size, d_qk = q.shape
    t_k, _, d_v = v.shape
    cu_q = [0, t_q] if cu_seqlens_q is None else _validate_cu_seqlens(cu_seqlens_q, t_q)
    cu_k = [0, t_k] if cu_seqlens_k is None else _validate_cu_seqlens(cu_seqlens_k, t_k)
    if len(cu_q) != len(cu_k):
        raise ValueError(
            f"cu_seqlens_q ({len(cu_q) - 1} seqs) != cu_seqlens_k ({len(cu_k) - 1} seqs)"
        )
    num_seqs = len(cu_q) - 1
    offs = [0] * num_seqs if q_offsets is None else [int(x) for x in q_offsets]
    resolved_scale = d_qk ** (-0.5) if scale is None else float(scale)

    outs = []
    lses = []
    for r in range(num_seqs):
        qs, qe = cu_q[r], cu_q[r + 1]
        ks, ke = cu_k[r], cu_k[r + 1]
        sq = qe - qs
        sk = ke - ks
        if sq == 0:
            continue
        qd = q[qs:qe].double().transpose(0, 1)  # [H, sq, d_qk]
        kd = k[ks:ke].double().transpose(0, 1)  # [H, sk, d_qk]
        vd = v[ks:ke].double().transpose(0, 1)  # [H, sk, d_v]
        sd = sinks.double().reshape(h_size, 1, 1).expand(h_size, sq, 1)

        scores = torch.matmul(qd, kd.transpose(-1, -2)) * resolved_scale
        q_pos = torch.arange(sq, device=q.device) + offs[r]
        k_pos = torch.arange(sk, device=q.device)
        lo_offset = window_size if buggy_retain_t_minus_w else (window_size - 1)
        valid = (k_pos[None, :] <= q_pos[:, None]) & (
            k_pos[None, :] >= (q_pos[:, None] - lo_offset)
        )
        scores = scores.masked_fill(~valid[None, :, :], float("-inf"))

        logits = torch.cat([scores, sd], dim=-1)
        lse_r = torch.logsumexp(logits, dim=-1).transpose(0, 1)  # [sq, H]
        probs = torch.softmax(logits, dim=-1)[..., :-1]
        out_r = torch.matmul(probs, vd).transpose(0, 1)  # [sq, H, d_v]
        outs.append(out_r)
        lses.append(lse_r)

    out_all = (
        torch.cat(outs, dim=0)
        if outs
        else torch.empty((0, h_size, d_v), dtype=torch.float64, device=q.device)
    )
    lse_all = (
        torch.cat(lses, dim=0)
        if lses
        else torch.empty((0, h_size), dtype=torch.float64, device=q.device)
    )
    if gate is not None:
        out_all = out_all * torch.sigmoid(gate.double())
    return out_all, lse_all


__all__ = [
    "CONTRACT",
    "HY41_SWA_NUM_HEADS",
    "HY41_SWA_QK_HEAD_DIM",
    "HY41_SWA_V_HEAD_DIM",
    "HY41_SWA_WINDOW",
    "Hy41SwaKvCache",
    "hy41_swa_512_attention",
    "hy41_swa_512_attention_reference_fp64",
]
