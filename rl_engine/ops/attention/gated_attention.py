# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Muse Glimmer global gated attention (RFC #501 F4): explicit dispatch, strict validation and
first-order autograd.

Contract ``rlkernel.museglimmer.gated_attention.v1`` in
``docs/contracts/global-gated-attention.md``. The CUDA and Triton backends implement the same
arithmetic and are selected explicitly; there is no automatic fallback between them or to a
native path, and every unsupported request raises.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from rl_engine.contracts.operators.gated_attention import (
    CHUNK_KV,
    CONTRACT_ID,
    GQA_GROUP,
    HEAD_DIM,
    LOG2E,
    MAX_CONTEXT,
    NUM_KV_HEADS,
    NUM_Q_HEADS,
    PAGE_SIZE,
    SCALE_LOG2,
    SCHEDULES,
    SM_SCALE,
)

GROUP = GQA_GROUP
SPLIT_BLOCK_M = SCHEDULES["fwd_split"]["BLOCK_M"]
# One partial holds (max, mass, 128 accumulators) in FP32 for every Q head.
# 16K partials per launch bound split scratch to 260 MiB on this model.
_MAX_SPLIT_PARTIALS = 16384
_BACKENDS = ("cuda", "triton")


class GatedAttentionForward(NamedTuple):
    """``y [T, 4096]`` BF16; with ``save_aux`` also ``O_b [T, 4096]`` BF16 and FP32
    ``lse2 [32, T]`` (base-2 log-sum-exp of the scaled scores)."""

    y: Tensor
    ob: Tensor | None
    lse2: Tensor | None


def _check_strict_request(window, softcap, scale, rope, layer_kind) -> None:
    if layer_kind != "full_attention":
        raise ValueError(
            f"global gated attention serves full_attention layers only, got {layer_kind!r}; "
            "sliding layers use local_gated_attention"
        )
    if window is not None:
        raise ValueError("global gated attention has no sliding window")
    if softcap is not None:
        raise ValueError("global gated attention has no softcap")
    if rope:
        raise ValueError("global layers have no positional encoding; RoPE is not allowed")
    if scale is not None and float(scale) != HEAD_DIM**-0.5:
        raise ValueError("the strict softmax scale is head_dim**-0.5")


def _check_device(t: Tensor) -> None:
    if t.device.type != "cuda":
        raise ValueError("strict gated attention requires a GPU; there is no CPU path")
    if torch.version.hip is None and torch.cuda.get_device_capability(t.device)[0] < 8:
        raise ValueError("strict gated attention requires SM80 or newer on NVIDIA")


def _check_bf16(name: str, t: Tensor, shape: tuple[int, ...], device) -> None:
    if t.dtype != torch.bfloat16:
        raise ValueError(f"{name} must be BF16")
    if tuple(t.shape) != shape:
        raise ValueError(f"{name} must have shape {list(shape)}, got {list(t.shape)}")
    if t.device != device or not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous on the Q device")


def _check_index(name: str, t: Tensor, ndim: int, device) -> None:
    if t.dtype != torch.int32 or t.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}-D int32 tensor")
    if t.device != device or not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous on the Q device")


def _check_lengths(host: list[int], total: int, max_seqlen: int) -> list[int]:
    if len(host) < 2 or host[0] != 0 or host[-1] != total:
        raise ValueError("cu_seqlens must start at 0 and end at the token count")
    if len(host) - 1 > 65535:
        raise ValueError("batch size exceeds the grid.z limit of 65535 sequences")
    lengths = [b - a for a, b in zip(host, host[1:], strict=False)]
    if min(lengths) < 0:
        raise ValueError("cu_seqlens must be non-decreasing")
    if max(lengths) > max_seqlen:
        raise ValueError("max_seqlen is smaller than the longest sequence")
    if max_seqlen > MAX_CONTEXT:
        raise ValueError(f"sequence length exceeds the pinned context {MAX_CONTEXT}")
    return lengths


def _check_cu_seqlens(cu: Tensor, total: int, max_seqlen: int) -> list[int]:
    _check_index("cu_seqlens", cu, 1, cu.device)
    return _check_lengths([int(x) for x in cu.cpu().tolist()], total, max_seqlen)


def _validate_qkvg(q, k, v, gate) -> None:
    if q.ndim != 3:
        raise ValueError("q must be [T, 32, 128]")
    total = q.shape[0]
    _check_bf16("q", q, (total, NUM_Q_HEADS, HEAD_DIM), q.device)
    _check_bf16("k", k, (total, NUM_KV_HEADS, HEAD_DIM), q.device)
    _check_bf16("v", v, (total, NUM_KV_HEADS, HEAD_DIM), q.device)
    _check_bf16("gate", gate, (total, NUM_Q_HEADS * HEAD_DIM), q.device)


def _validate_training(q, k, v, gate, cu_seqlens, max_seqlen) -> None:
    _validate_qkvg(q, k, v, gate)
    if cu_seqlens.device != q.device:
        raise ValueError("cu_seqlens must be on the Q device")
    _check_cu_seqlens(cu_seqlens, q.shape[0], int(max_seqlen))
    _check_device(q)


def _validate_paged(
    q, gate, k_cache, v_cache, cu_seqlens_q, block_table, seq_lens, max_seqlen_q, backend
) -> tuple[list[int], list[int]]:
    """Return the validated host query offsets and KV lengths."""
    if q.ndim != 3:
        raise ValueError("q must be [T, 32, 128]")
    total = q.shape[0]
    _check_bf16("q", q, (total, NUM_Q_HEADS, HEAD_DIM), q.device)
    _check_bf16("gate", gate, (total, NUM_Q_HEADS * HEAD_DIM), q.device)
    if k_cache.ndim != 4:
        raise ValueError("k_cache must be [pages, 16, 2, 128]")
    pages = k_cache.shape[0]
    if k_cache.shape[1] != PAGE_SIZE:
        raise ValueError(f"page size must be {PAGE_SIZE}")
    _check_bf16("k_cache", k_cache, (pages, PAGE_SIZE, NUM_KV_HEADS, HEAD_DIM), q.device)
    _check_bf16("v_cache", v_cache, (pages, PAGE_SIZE, NUM_KV_HEADS, HEAD_DIM), q.device)
    if cu_seqlens_q.device != q.device:
        raise ValueError("cu_seqlens_q must be on the Q device")
    _check_index("cu_seqlens_q", cu_seqlens_q, 1, q.device)
    _check_index("block_table", block_table, 2, q.device)
    _check_index("seq_lens", seq_lens, 1, q.device)
    batch = cu_seqlens_q.numel() - 1
    if block_table.shape[0] != batch or seq_lens.shape[0] != batch:
        raise ValueError("block_table and seq_lens need one row per sequence")
    if not 1 <= batch <= 65535:
        raise ValueError("paged attention requires 1 to 65535 sequences")
    if q.is_cuda:
        _check_device(q)
        # Both validation kernels guard the device of cu_seqlens_q.
        # One launch and one host read, including the error flags. No trust in padded IDs.
        packed = (
            _triton().check_pages(cu_seqlens_q, seq_lens, block_table, pages)
            if backend == "triton"
            else _cuda().gated_attention_check_pages(cu_seqlens_q, seq_lens, block_table, pages)
        )
        host = packed.cpu().tolist()
        outside = any(host[2 * batch + 1 :])
    else:
        # Preserve metadata diagnostics for invalid CPU requests before _check_device.
        host = cu_seqlens_q.tolist() + seq_lens.tolist()
        outside = any(
            page < 0 or page >= pages
            for row, n in zip(block_table, seq_lens.tolist(), strict=True)
            for page in row[: (max(n, 0) + PAGE_SIZE - 1) // PAGE_SIZE].tolist()
        )
    q_lens = _check_lengths(host[: batch + 1], total, int(max_seqlen_q))
    kv = host[batch + 1 : 2 * batch + 1]
    width = block_table.shape[1] * PAGE_SIZE
    for q_len, kv_len in zip(q_lens, kv, strict=True):
        if kv_len < q_len or kv_len > width or kv_len > MAX_CONTEXT:
            raise ValueError("each seq_len must cover its new tokens and fit the block table")
    if outside:
        raise ValueError("block_table references a page outside the cache")
    if not q.is_cuda:
        _check_device(q)
    return host[: batch + 1], kv


def _triton():
    from rl_engine.backends.shared.triton.attention import gated_attention as impl

    if not impl._TRITON_AVAILABLE:
        raise RuntimeError("Triton is unavailable; select another strict backend explicitly")
    return impl


def _cuda():
    if torch.version.hip is not None:
        raise RuntimeError("the CUDA gated attention is NVIDIA-only; select Triton on ROCm")
    from rl_engine.backends.extension import _C

    needed = (
        "gated_attention_forward",
        "gated_attention_backward",
        "gated_attention_check_pages",
        "gated_attention_write_kv_cache",
    )
    if _C is None or not all(hasattr(_C, name) for name in needed):
        raise RuntimeError(
            "the CUDA gated attention extension is unavailable; rebuild rl_engine._C"
        )
    return _C


def _seq_of_token(cu_seqlens: Tensor, total: int) -> Tensor:
    tokens = torch.arange(total, dtype=torch.int32, device=cu_seqlens.device)
    return torch.searchsorted(cu_seqlens[1:], tokens, right=True).to(torch.int32)


def _resolve_schedule(schedule: str, max_seqlen_q: int) -> str:
    if schedule == "auto":
        return "split" if max_seqlen_q * GROUP <= SPLIT_BLOCK_M else "monolithic"
    if schedule not in ("monolithic", "split"):
        raise ValueError("schedule must be 'auto', 'monolithic' or 'split'")
    if schedule == "split" and max_seqlen_q * GROUP > SPLIT_BLOCK_M:
        raise ValueError("the split schedule serves single-token decode rows only")
    return schedule


def _dispatch_forward(
    q,
    k,
    v,
    gate,
    *,
    cu_seqlens_q,
    seqlen_k,
    max_seqlen_q,
    kv_start,
    block_table,
    schedule,
    save_aux,
    backend,
    max_seqlen_k,
    local=False,
):
    schedule = _resolve_schedule(schedule, int(max_seqlen_q))
    seq_of_token = None
    if schedule == "split":
        # Lengths are validated to be zero or one. With total == batch all are one.
        if max_seqlen_q == 1 and q.shape[0] == cu_seqlens_q.numel() - 1:
            seq_of_token = cu_seqlens_q[:-1]
        else:
            seq_of_token = _seq_of_token(cu_seqlens_q, q.shape[0])
    if backend == "triton":
        with torch.cuda.device(q.device):
            y, ob, lse = _triton().forward(
                q,
                k,
                v,
                gate,
                cu_seqlens_q=cu_seqlens_q,
                seqlen_k=seqlen_k,
                max_seqlen_q=int(max_seqlen_q),
                kv_start=kv_start,
                block_table=block_table,
                schedule=schedule,
                save_aux=save_aux,
                seq_of_token=seq_of_token,
                max_seqlen_k=int(max_seqlen_k),
                local=local,
            )
    else:
        y, ob, lse = _cuda().gated_attention_forward(
            q,
            k,
            v,
            gate,
            cu_seqlens_q,
            seqlen_k,
            kv_start,
            block_table,
            seq_of_token,
            int(max_seqlen_q),
            int(max_seqlen_k),
            schedule == "split",
            bool(save_aux),
            SCALE_LOG2,
            LOG2E,
            local,
        )
        if not save_aux:
            ob = lse = None
    return GatedAttentionForward(y, ob, lse)


def _check_backend(backend: str) -> None:
    if backend not in _BACKENDS:
        raise ValueError("backend must be 'cuda' or 'triton'")


def global_gated_attention_forward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    gate: Tensor,
    cu_seqlens: Tensor,
    max_seqlen: int,
    *,
    backend: str,
    save_aux: bool = False,
    window: int | None = None,
    softcap: float | None = None,
    scale: float | None = None,
    rope: bool = False,
    layer_kind: str = "full_attention",
) -> GatedAttentionForward:
    """Training-layout forward over packed sequences; K/V are the same tokens as Q.

    Use :func:`global_gated_attention` for autograd.
    """

    _check_backend(backend)
    _check_strict_request(window, softcap, scale, rope, layer_kind)
    _validate_training(q, k, v, gate, cu_seqlens, max_seqlen)
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v, gate)):
        raise RuntimeError("the raw forward has no backward; use global_gated_attention")
    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.int32)
    return _dispatch_forward(
        q,
        k,
        v,
        gate,
        cu_seqlens_q=cu_seqlens,
        seqlen_k=lengths,
        max_seqlen_q=max_seqlen,
        kv_start=cu_seqlens[:-1].contiguous(),
        block_table=None,
        schedule="monolithic",
        save_aux=save_aux,
        backend=backend,
        max_seqlen_k=max_seqlen,
    )


def _split_ranges(offsets: list[int], lengths: list[int]):
    """Group whole sequences. Keep the chunk positions within each row unchanged."""
    start = longest = 0
    for row, length in enumerate(lengths):
        if offsets[row] == offsets[row + 1]:
            continue
        maximum = max(longest, length)
        chunks = (maximum + CHUNK_KV - 1) // CHUNK_KV
        if (offsets[row + 1] - offsets[start]) * chunks > _MAX_SPLIT_PARTIALS:
            yield start, row, longest
            start, longest = row, length
        else:
            longest = maximum
    yield start, len(lengths), longest


def global_gated_attention_paged(
    q: Tensor,
    gate: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    *,
    cu_seqlens_q: Tensor,
    block_table: Tensor,
    seq_lens: Tensor,
    max_seqlen_q: int,
    backend: str,
    schedule: str = "auto",
    window: int | None = None,
    softcap: float | None = None,
    scale: float | None = None,
    rope: bool = False,
    layer_kind: str = "full_attention",
) -> Tensor:
    """Prefill, chunked prefill and decode over a paged KV cache (no autograd).

    The new tokens' K/V must already be in the cache (:func:`write_kv_cache`). Query ``i`` of
    a sequence with ``q_len`` new tokens sits at position ``seq_len - q_len + i``.
    """

    _check_backend(backend)
    _check_strict_request(window, softcap, scale, rope, layer_kind)
    _check_inference(q, gate, k_cache, v_cache)
    offsets, lengths = _validate_paged(
        q, gate, k_cache, v_cache, cu_seqlens_q, block_table, seq_lens, max_seqlen_q, backend
    )
    max_kv = max(lengths)
    chunks = (max_kv + CHUNK_KV - 1) // CHUNK_KV
    if (
        q.shape[0] * chunks > _MAX_SPLIT_PARTIALS
        and _resolve_schedule(schedule, int(max_seqlen_q)) == "split"
    ):
        outputs = []
        for a, b, longest in _split_ranges(offsets, lengths):
            start, end = offsets[a], offsets[b]
            cu = cu_seqlens_q[a : b + 1]
            result = _dispatch_forward(
                q[start:end],
                k_cache,
                v_cache,
                gate[start:end],
                cu_seqlens_q=cu - start if start else cu,
                seqlen_k=seq_lens[a:b],
                max_seqlen_q=max_seqlen_q,
                kv_start=None,
                block_table=block_table[a:b],
                schedule="split",
                save_aux=False,
                backend=backend,
                max_seqlen_k=longest,
            )
            outputs.append(result.y)
        return torch.cat(outputs) if len(outputs) > 1 else outputs[0]
    return _dispatch_forward(
        q,
        k_cache,
        v_cache,
        gate,
        cu_seqlens_q=cu_seqlens_q,
        seqlen_k=seq_lens,
        max_seqlen_q=max_seqlen_q,
        kv_start=None,
        block_table=block_table,
        schedule=schedule,
        save_aux=False,
        backend=backend,
        max_seqlen_k=max_kv,
    ).y


def _check_inference(*tensors: Tensor) -> None:
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        raise RuntimeError("paged attention and KV cache writes do not support autograd")


def _overlap(a: Tensor, b: Tensor) -> bool:
    # All buffers have already been checked for contiguity and device equality.
    if not a.numel() or not b.numel():
        return False
    return a.data_ptr() < b.data_ptr() + b.nbytes and b.data_ptr() < a.data_ptr() + a.nbytes


def _check_slots(slots: Tensor, capacity: int) -> None:
    if slots.numel() == 0:
        return
    # Check both predicates before the first write, with a single host transfer.
    ordered = slots.sort().values if slots.numel() > 1 else slots
    duplicate = ((ordered[1:] == ordered[:-1]) & (ordered[1:] >= 0)).any()
    outside, repeated = torch.stack((ordered[-1] >= capacity, duplicate)).tolist()
    if outside:
        raise ValueError("slot_mapping references a slot outside the cache")
    if repeated:
        raise ValueError("slot_mapping contains duplicate nonnegative slots")


def write_kv_cache(
    k: Tensor, v: Tensor, k_cache: Tensor, v_cache: Tensor, slot_mapping: Tensor, *, backend: str
) -> None:
    """Copy ``k/v [T, 2, 128]`` rows to cache slots (``page * 16 + row``); negative slots skip."""

    _check_backend(backend)
    total = k.shape[0]
    _check_device(k)
    _check_bf16("k", k, (total, NUM_KV_HEADS, HEAD_DIM), k.device)
    _check_bf16("v", v, (total, NUM_KV_HEADS, HEAD_DIM), k.device)
    if k_cache.ndim != 4 or k_cache.shape[1:] != (PAGE_SIZE, NUM_KV_HEADS, HEAD_DIM):
        raise ValueError("caches must be [pages, 16, 2, 128]")
    _check_bf16("k_cache", k_cache, tuple(k_cache.shape), k.device)
    _check_bf16("v_cache", v_cache, tuple(k_cache.shape), k.device)
    if slot_mapping.dtype != torch.int64 or slot_mapping.shape != (total,):
        raise ValueError("slot_mapping must be int64 [T]")
    if slot_mapping.device != k.device or not slot_mapping.is_contiguous():
        raise ValueError("slot_mapping must be contiguous on the K device")
    _check_inference(k, v, k_cache, v_cache)
    if _overlap(k_cache, v_cache) or any(
        _overlap(dst, src) for dst in (k_cache, v_cache) for src in (k, v, slot_mapping)
    ):
        raise ValueError("KV cache destinations must not overlap each other or the inputs")
    _check_slots(slot_mapping, k_cache.shape[0] * PAGE_SIZE)
    if backend == "triton":
        with torch.cuda.device(k.device):
            _triton().write_kv_cache(k, v, k_cache, v_cache, slot_mapping)
    else:
        _cuda().gated_attention_write_kv_cache(k, v, k_cache, v_cache, slot_mapping)


class _GlobalGatedAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, gate, cu_seqlens, max_seqlen, backend, local):
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.int32)
        result = _dispatch_forward(
            q,
            k,
            v,
            gate,
            cu_seqlens_q=cu_seqlens,
            seqlen_k=lengths,
            max_seqlen_q=max_seqlen,
            kv_start=cu_seqlens[:-1].contiguous(),
            block_table=None,
            schedule="monolithic",
            save_aux=True,
            backend=backend,
            max_seqlen_k=max_seqlen,
            local=local,
        )
        ctx.save_for_backward(q, k, v, gate, result.ob, result.lse2, cu_seqlens)
        ctx.max_seqlen = int(max_seqlen)
        ctx.backend = backend
        ctx.local = local
        ctx.set_materialize_grads(False)
        return result.y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        q, k, v, gate, ob, lse, cu_seqlens = ctx.saved_tensors
        if dy is None:
            return (None,) * 8
        dy = dy.contiguous()
        if ctx.backend == "triton":
            with torch.cuda.device(q.device):
                dq, dk, dv, dgate = _triton().backward(
                    dy,
                    q,
                    k,
                    v,
                    gate,
                    ob,
                    lse,
                    cu_seqlens=cu_seqlens,
                    max_seqlen=ctx.max_seqlen,
                    local=ctx.local,
                )
        else:
            dq, dk, dv, dgate = _cuda().gated_attention_backward(
                dy,
                q,
                k,
                v,
                gate,
                ob,
                lse,
                cu_seqlens,
                ctx.max_seqlen,
                SCALE_LOG2,
                SM_SCALE,
                LOG2E,
                ctx.local,
            )
        needs = ctx.needs_input_grad
        return (
            dq if needs[0] else None,
            dk if needs[1] else None,
            dv if needs[2] else None,
            dgate if needs[3] else None,
            None,
            None,
            None,
            None,
        )


def global_gated_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    gate: Tensor,
    cu_seqlens: Tensor,
    max_seqlen: int,
    *,
    backend: str,
    window: int | None = None,
    softcap: float | None = None,
    scale: float | None = None,
    rope: bool = False,
    layer_kind: str = "full_attention",
) -> Tensor:
    """Differentiable training forward ``y = B(B(attention) * sigmoid(gate))``.

    Saves ``q, k, v, gate``, the BF16 attention output and FP32 ``lse2``; the backward is the
    deterministic contract backward (section 5) of the selected backend.
    """

    _check_backend(backend)
    _check_strict_request(window, softcap, scale, rope, layer_kind)
    _validate_training(q, k, v, gate, cu_seqlens, max_seqlen)
    return _GlobalGatedAttention.apply(q, k, v, gate, cu_seqlens, int(max_seqlen), backend, False)


__all__ = [
    "CONTRACT_ID",
    "GatedAttentionForward",
    "global_gated_attention",
    "global_gated_attention_forward",
    "global_gated_attention_paged",
    "write_kv_cache",
]
