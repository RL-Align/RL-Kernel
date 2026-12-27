# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Muse Glimmer global gated attention (RFC #501 F4): explicit dispatch, strict validation and
first-order autograd.

Contract ``rlkernel.museglimmer.gated_attention.v1`` in
``docs/contracts/global-gated-attention.md``. The CUDA and Triton backends implement the same
arithmetic and are selected explicitly; there is no automatic fallback between them or to a
native path, and every unsupported request raises. ``backend="reference"`` (never automatic)
selects the layout-invariant CPU-capable reference in
``rl_engine.reference.attention.blocked_gated_attention``; it does not reproduce kernel bits.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from itertools import accumulate
from typing import Any, NamedTuple

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from rl_engine.contracts.operators.gated_attention import (
    CHUNK_KV,
    CONTRACT_ID,
    GQA_GROUP,
    HEAD_DIM,
    LOCAL_WINDOW,
    LOG2E,
    MAX_CONTEXT,
    NUM_KV_HEADS,
    NUM_Q_HEADS,
    PAGE_SIZE,
    SCALE_LOG2,
    SCHEDULES,
    SM_SCALE,
)
from rl_engine.ops import muse_overlay as _muse_overlay

GROUP = GQA_GROUP
SPLIT_BLOCK_M = SCHEDULES["fwd_split"]["BLOCK_M"]
# One partial holds (max, mass, 128 accumulators) in FP32 for every Q head.
# 16K partials per launch bound split scratch to 260 MiB on this model.
_MAX_SPLIT_PARTIALS = 16384
_BACKENDS = ("cuda", "triton")
REFERENCE = "reference"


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


def _check_lengths(host: list[int], total: int | None, max_seqlen: int) -> list[int]:
    if len(host) < 2 or host[0] != 0 or (total is not None and host[-1] != total):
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


def _heads(layout):
    if layout is None:
        return NUM_Q_HEADS, NUM_KV_HEADS
    from rl_engine.distributed.algorithms.kv_head_layout import KVHeadLayout

    if not isinstance(layout, KVHeadLayout):
        raise TypeError("expected a Muse KVHeadLayout")
    return layout.q_heads, layout.kv_heads


def _validate_qkvg(q, k, v, gate, layout=None) -> None:
    hq, hk = _heads(layout)
    if not all(isinstance(t, Tensor) for t in (q, k, v, gate)):
        raise ValueError("expected q, k, v and gate tensors")
    if q.ndim != 3:
        raise ValueError(f"q must be [T, {hq}, 128]")
    total = q.shape[0]
    _check_bf16("q", q, (total, hq, HEAD_DIM), q.device)
    _check_bf16("k", k, (total, hk, HEAD_DIM), q.device)
    _check_bf16("v", v, (total, hk, HEAD_DIM), q.device)
    _check_bf16("gate", gate, (total, hq * HEAD_DIM), q.device)


def _validate_training(q, k, v, gate, cu_seqlens, max_seqlen, layout=None) -> list[int] | None:
    _validate_qkvg(q, k, v, gate, layout)
    if not isinstance(cu_seqlens, Tensor):
        raise ValueError("expected cu_seqlens tensor")
    if cu_seqlens.device != q.device:
        raise ValueError("cu_seqlens must be on the Q device")
    _check_index("cu_seqlens", cu_seqlens, 1, q.device)
    if layout is not None and layout.tp > 1 and cu_seqlens.numel() == 2:
        # The sole legal sequence is [0, T]. Check the bound locally, and
        # validate both actual offsets in the mandatory TP exchange below.
        if not q.shape[0] <= int(max_seqlen) <= MAX_CONTEXT:
            raise ValueError("invalid max_seqlen for a single sequence")
        _check_device(q)
        return None
    host = _host_offsets(cu_seqlens)
    _check_lengths(host, q.shape[0], int(max_seqlen))
    _check_device(q)
    return host


# The host copy of the last cu_seqlens read: every layer of a packed forward passes the same tensor,
# so its device->host read (a stream sync) runs once per forward instead of once per layer. Keyed by
# the tensor object, its storage and its version counter (an in-place update re-reads).
_HOST_CU: tuple | None = None


def _host_offsets(cu_seqlens: Tensor) -> list[int]:
    global _HOST_CU
    hit = _HOST_CU
    key = (cu_seqlens.data_ptr(), cu_seqlens._version, cu_seqlens.numel())
    if hit is not None and hit[0]() is cu_seqlens and hit[1] == key:
        return list(hit[2])
    host = cu_seqlens.cpu().tolist()
    _HOST_CU = (weakref.ref(cu_seqlens), key, tuple(host))
    return host


def _check_alignment(q, k, v, gate, backend):
    if backend == "cuda" and (any(t.data_ptr() % 16 for t in (q, k, v)) or gate.data_ptr() % 4):
        raise ValueError("CUDA packed Q/K/V require 16-byte alignment and gate requires 4 bytes")


def _check_packed_tp(
    q,
    k,
    v,
    gate,
    cu_seqlens,
    max_seqlen,
    backend,
    layout,
    *,
    local,
    layer_kind,
    window=None,
    softcap=None,
    scale=None,
    rope=False,
):
    error = host = None
    try:
        _check_backend(backend)
        # A rank with an invalid request must still send the same TP header.
        if local:
            if layer_kind != "sliding_attention":
                raise ValueError("local gated attention serves sliding_attention layers only")
        else:
            _check_strict_request(window, softcap, scale, rope, layer_kind)
        host = _validate_training(q, k, v, gate, cu_seqlens, max_seqlen, layout)
        if layout is not None and layout.tp > 1:
            _check_alignment(q, k, v, gate, backend)
    except (ValueError, TypeError, OverflowError) as exc:
        error = exc
    if layout is not None:
        _heads(layout)
        layout.check_training(
            error,
            op=2 + int(local),
            backend=backend,
            tokens=q.numel() if error is None else 0,
            tensors=(q, k, v, gate),
            offsets=cu_seqlens,
            host=host,
        )
    elif error is not None:
        raise error


def _check_local_origin(origin: int, end: int, q_len: int) -> None:
    """The earliest new query needs its own key and up to 2047 predecessors."""
    if origin < 0 or origin % CHUNK_KV:
        raise ValueError(f"kv_origin must be a nonnegative multiple of {CHUNK_KV}")
    if origin > max(end - q_len - (LOCAL_WINDOW - 1), 0):
        raise ValueError("kv_origin drops keys visible to the earliest new query")
    if end > MAX_CONTEXT:
        raise ValueError("absolute seq_lens exceed the pinned context")


class _PagedInputs(NamedTuple):
    cu: Tensor
    table: Tensor
    lengths: Tensor
    max_q: int
    offsets: list[int]
    host_lengths: list[int]
    max_kv: int
    pages: int
    backend: str
    cropped: bool


def _start_paged_metadata(
    cu_seqlens_q,
    block_table,
    seq_lens,
    max_seqlen_q,
    pages,
    backend,
    *,
    snapshot=False,
    kv_origin: Tensor | None = None,
) -> tuple[Tensor | None, Callable[[list[int]], _PagedInputs]]:
    """Start the checks of one page layout: the int32 results to read back (``None``: CPU metadata,
    nothing to read) and the function that judges their host values."""
    device = cu_seqlens_q.device
    max_seqlen_q = int(max_seqlen_q)
    _check_index("cu_seqlens_q", cu_seqlens_q, 1, device)
    _check_index("block_table", block_table, 2, device)
    _check_index("seq_lens", seq_lens, 1, device)
    batch = cu_seqlens_q.numel() - 1
    if block_table.shape[0] != batch or seq_lens.shape[0] != batch:
        raise ValueError("block_table and seq_lens need one row per sequence")
    if not 1 <= batch <= 65535:
        raise ValueError("paged attention requires 1 to 65535 sequences")
    if snapshot:
        # Own the exact buffers we validate, even for inference tensors with no version counter.
        cu_seqlens_q = cu_seqlens_q.clone()
        block_table = block_table.clone()
        seq_lens = seq_lens.clone()
    if kv_origin is not None:
        _check_index("kv_origin", kv_origin, 1, device)
        if kv_origin.shape != seq_lens.shape:
            raise ValueError("kv_origin needs one value per sequence")
        if snapshot:
            kv_origin = kv_origin.clone()
        # Preserve invalid lengths as out-of-range sentinels even at int32 extremes.
        seq_lens = (seq_lens.long() - kv_origin).clamp(-1, MAX_CONTEXT + 1).int()
    packed = None
    if cu_seqlens_q.is_cuda:
        _check_device(cu_seqlens_q)
        # Both validation kernels guard the device of cu_seqlens_q.
        # Check only pages used by the rebased lengths. Keep a single host read.
        packed = (
            _triton().check_pages(cu_seqlens_q, seq_lens, block_table, pages)
            if backend == "triton"
            else _cuda().gated_attention_check_pages(cu_seqlens_q, seq_lens, block_table, pages)
        )
        if kv_origin is not None:
            packed = torch.cat((packed, kv_origin))

    def finish(host: list[int]) -> _PagedInputs:
        if packed is not None:
            outside = any(host[2 * batch + 1 : 3 * batch + 1])
            origins = host[3 * batch + 1 :]
        else:
            # Preserve metadata diagnostics for invalid CPU requests before _check_device.
            host = cu_seqlens_q.tolist() + seq_lens.tolist()
            origins = [] if kv_origin is None else kv_origin.tolist()
            outside = any(
                page < 0 or page >= pages
                for row, n in zip(block_table, seq_lens.tolist(), strict=True)
                for page in row[: (max(n, 0) + PAGE_SIZE - 1) // PAGE_SIZE].tolist()
            )
        offsets = host[: batch + 1]
        kv = host[batch + 1 : 2 * batch + 1]
        width = block_table.shape[1] * PAGE_SIZE
        _check_paged_lengths(
            offsets, kv, max_seqlen_q, width, origins if kv_origin is not None else None
        )
        if outside:
            raise ValueError("block_table references a page outside the cache")
        if not cu_seqlens_q.is_cuda:
            _check_device(cu_seqlens_q)
        return _PagedInputs(
            cu_seqlens_q,
            block_table,
            seq_lens,
            max_seqlen_q,
            offsets,
            kv,
            max(kv),
            pages,
            backend,
            kv_origin is not None,
        )

    return packed, finish


def _check_paged_lengths(
    offsets: list[int], kv: list[int], max_seqlen_q: int, width: int, origins: list[int] | None
) -> None:
    """The host values of one page layout: ``kv`` keys per row, counted from ``origins`` if given,
    in block-table rows of ``width`` keys."""
    # Each layer checks the final offset against its own query tensor.
    q_lens = _check_lengths(offsets, None, max_seqlen_q)
    for q_len, kv_len in zip(q_lens, kv, strict=True):
        if kv_len < q_len or kv_len > width or kv_len > MAX_CONTEXT:
            raise ValueError("each seq_len must cover its new tokens and fit the block table")
    if origins is not None:
        for origin, length, q_len in zip(origins, kv, q_lens, strict=True):
            _check_local_origin(origin, origin + length, q_len)


def _validate_paged_metadata(*args, **kwargs) -> _PagedInputs:
    packed, finish = _start_paged_metadata(*args, **kwargs)
    return finish([] if packed is None else packed.cpu().tolist())


class _PagedStep:
    def __init__(self, inputs: _PagedInputs):
        self._inputs: _PagedInputs | None = inputs


def device_checked_step(
    *,
    cu_seqlens_q: Tensor,
    block_table: Tensor,
    lengths: Tensor,
    offsets: list[int],
    host_lengths: list[int],
    max_seqlen_q: int,
    num_pages: int,
    origins: list[int] | None = None,
) -> _PagedStep:
    """``metadata`` of a step whose caller knows the lengths on the host and keeps the page check as
    a device error flag, read before the step's results are used (the SGLang rollout; see
    :func:`graph_safe_slots` for the write slots). ``lengths`` int32 ``[B]`` holds
    ``host_lengths``, the keys per row from its origin. ``block_table`` must not name a page outside
    the cache: the kernels would read there before anyone looks at the flag."""
    _check_device(cu_seqlens_q)
    width = block_table.shape[1] * PAGE_SIZE
    _check_paged_lengths(offsets, host_lengths, max_seqlen_q, width, origins)
    return _PagedStep(
        _PagedInputs(
            cu_seqlens_q,
            block_table,
            lengths,
            max_seqlen_q,
            offsets,
            host_lengths,
            max(host_lengths),
            num_pages,
            "cuda",
            origins is not None,
        )
    )


@contextmanager
def paged_attention_step(
    *,
    cu_seqlens_q: Tensor,
    block_table: Tensor,
    seq_lens: Tensor,
    max_seqlen_q: int,
    num_pages: int,
    backend: str,
    kv_origin: Tensor | None = None,
) -> Iterator[_PagedStep]:
    """Validate a private snapshot once for layers sharing a page layout in one step.

    Pass the yielded handle as ``metadata`` instead of the four raw metadata arguments.
    Use a fresh scope after any change to lengths, page assignments or cache capacity.
    The snapshot owns no KV data. The caller must keep the mapped pages live.
    """
    if backend == REFERENCE:
        if not isinstance(num_pages, int) or not 0 <= num_pages <= 2**31 - 1:
            raise ValueError("invalid num_pages")
        ref = _reference().ReferencePagedStep(
            cu_seqlens_q, block_table, seq_lens, max_seqlen_q, num_pages, kv_origin
        )
        try:
            yield ref
        finally:
            ref.close()
        return
    _check_backend(backend)
    if not isinstance(num_pages, int) or not 0 <= num_pages <= 2**31 - 1:
        raise ValueError("invalid num_pages")
    step = _PagedStep(
        _validate_paged_metadata(
            cu_seqlens_q,
            block_table,
            seq_lens,
            max_seqlen_q,
            num_pages,
            backend,
            snapshot=True,
            kv_origin=kv_origin,
        )
    )
    try:
        yield step
    finally:
        step._inputs = None


@contextmanager
def paged_attention_steps(
    requests: Sequence[Mapping[str, Any]], slots: Sequence[tuple[Tensor, int]] = ()
) -> Iterator[list[_PagedStep]]:
    """:func:`paged_attention_step` for each of ``requests`` (its keyword arguments, on one GPU),
    plus the check of each ``(slots, capacity)``, with a single host read for all of them. Inside
    the scope ``write_kv_cache`` accepts that storage for caches of at least ``capacity`` slots
    without another host read: the caller must not write to ``slots``."""
    unchecked = [] if _GRAPH_SAFE["depth"] else [s for s in _merge_slots(slots) if s[0].numel()]
    parts = [_slot_errors(*s) for s in unchecked]
    judges = []
    for request in requests:
        raw = dict(request)
        _check_backend(raw["backend"])
        pages = raw.pop("num_pages")
        if not isinstance(pages, int) or not 0 <= pages <= 2**31 - 1:
            raise ValueError("invalid num_pages")
        packed, judge = _start_paged_metadata(pages=pages, snapshot=True, **raw)
        parts.append(packed)
        judges.append(judge)
    host = torch.cat(parts).tolist() if parts else []
    ends = list(accumulate(p.numel() for p in parts))
    results = [host[a:b] for a, b in zip([0, *ends], ends)]
    for errors in results[: len(unchecked)]:
        _raise_slot_errors(*errors)
    steps = [_PagedStep(j(h)) for j, h in zip(judges, results[len(unchecked) :], strict=True)]
    marks = [(s.data_ptr(), s.numel(), capacity) for s, capacity in unchecked]
    _CHECKED_SLOTS.extend(marks)
    try:
        yield steps
    finally:
        del _CHECKED_SLOTS[len(_CHECKED_SLOTS) - len(marks) :]
        for step in steps:
            step._inputs = None


def _validate_paged(
    q,
    gate,
    k_cache,
    v_cache,
    cu_seqlens_q,
    block_table,
    seq_lens,
    max_seqlen_q,
    backend,
    *,
    layout=None,
    metadata=None,
    kv_origin=None,
    local=False,
) -> _PagedInputs:
    hq, hk = _heads(layout)
    if q.ndim != 3:
        raise ValueError(f"q must be [T, {hq}, 128]")
    total = q.shape[0]
    _check_bf16("q", q, (total, hq, HEAD_DIM), q.device)
    _check_bf16("gate", gate, (total, hq * HEAD_DIM), q.device)
    if k_cache.ndim != 4:
        raise ValueError(f"k_cache must be [pages, 16, {hk}, 128]")
    pages = k_cache.shape[0]
    if k_cache.shape[1] != PAGE_SIZE:
        raise ValueError(f"page size must be {PAGE_SIZE}")
    _check_bf16("k_cache", k_cache, (pages, PAGE_SIZE, hk, HEAD_DIM), q.device)
    _check_bf16("v_cache", v_cache, (pages, PAGE_SIZE, hk, HEAD_DIM), q.device)
    raw = (cu_seqlens_q, block_table, seq_lens, max_seqlen_q)
    if metadata is None:
        if any(x is None for x in raw):
            raise ValueError("all paged metadata arguments are required")
        if cu_seqlens_q.device != q.device:
            raise ValueError("cu_seqlens_q must be on the Q device")
        inputs = _validate_paged_metadata(
            *raw,
            pages,
            backend,
            kv_origin=kv_origin,
        )
    else:
        if any(x is not None for x in raw) or kv_origin is not None:
            raise ValueError("cannot mix raw arguments with prepared metadata")
        if not isinstance(metadata, _PagedStep) or metadata._inputs is None:
            raise ValueError("expected active paged_attention_step metadata")
        inputs = metadata._inputs
        if inputs.backend != backend or inputs.cu.device != q.device or inputs.pages != pages:
            raise ValueError("metadata does not match backend, device or cache capacity")
        if inputs.cropped and not local:
            raise ValueError("kv_origin metadata is for local attention only")
    if inputs.offsets[-1] != total:
        raise ValueError("cu_seqlens must end at the token count")
    return inputs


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


def _cuda_entry(entry: str, path: str):
    """``_C.gated_attention_<entry>``, or the Muse overlay op ``gated_attn`` on ``path`` when
    ``RL_KERNEL_MUSE_OVERLAY`` selects it (same bytes; see ``rl_engine.ops.muse_overlay``)."""
    ext = _cuda()
    if _muse_overlay.active("gated_attn", path):
        _muse_overlay.require("gated_attn", ext)
        _muse_overlay.note_ran("gated_attn", path)
        return getattr(ext, f"gated_attention_ov_attn_{entry}")
    return getattr(ext, f"gated_attention_{entry}")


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
        path = "decode" if schedule == "split" else "train" if block_table is None else "prefill"
        y, ob, lse = _cuda_entry("forward", path)(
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


def _reference():
    from rl_engine.reference.attention import blocked_gated_attention

    return blocked_gated_attention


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
    cu_seqlens_q: Tensor | None = None,
    block_table: Tensor | None = None,
    seq_lens: Tensor | None = None,
    max_seqlen_q: int | None = None,
    backend: str,
    schedule: str = "auto",
    window: int | None = None,
    softcap: float | None = None,
    scale: float | None = None,
    rope: bool = False,
    layer_kind: str = "full_attention",
    metadata: _PagedStep | None = None,
    layout=None,
) -> Tensor:
    """Prefill, chunked prefill and decode over a paged KV cache (no autograd).

    The new tokens' K/V must already be in the cache (:func:`write_kv_cache`). Query ``i`` of
    a sequence with ``q_len`` new tokens sits at position ``seq_len - q_len + i``.
    Supply raw metadata or an active handle from :func:`paged_attention_step`.
    """

    if backend == REFERENCE:
        _check_strict_request(window, softcap, scale, rope, layer_kind)
        _check_inference(q, gate, k_cache, v_cache)
        return _reference().paged_forward(
            q,
            gate,
            k_cache,
            v_cache,
            local=False,
            metadata=metadata,
            layout=layout,
            cu_seqlens_q=cu_seqlens_q,
            block_table=block_table,
            seq_lens=seq_lens,
            max_seqlen_q=max_seqlen_q,
        )
    _check_backend(backend)
    _check_strict_request(window, softcap, scale, rope, layer_kind)
    _check_inference(q, gate, k_cache, v_cache)
    inputs = _validate_paged(
        q,
        gate,
        k_cache,
        v_cache,
        cu_seqlens_q,
        block_table,
        seq_lens,
        max_seqlen_q,
        backend,
        metadata=metadata,
        layout=layout,
    )
    offsets = inputs.offsets
    max_kv = inputs.max_kv
    chunks = (max_kv + CHUNK_KV - 1) // CHUNK_KV
    if (
        q.shape[0] * chunks > _MAX_SPLIT_PARTIALS
        and _resolve_schedule(schedule, inputs.max_q) == "split"
    ):
        outputs = []
        for a, b, longest in _split_ranges(offsets, inputs.host_lengths):
            start, end = offsets[a], offsets[b]
            cu = inputs.cu[a : b + 1]
            result = _dispatch_forward(
                q[start:end],
                k_cache,
                v_cache,
                gate[start:end],
                cu_seqlens_q=cu - start if start else cu,
                seqlen_k=inputs.lengths[a:b],
                max_seqlen_q=inputs.max_q,
                kv_start=None,
                block_table=inputs.table[a:b],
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
        cu_seqlens_q=inputs.cu,
        seqlen_k=inputs.lengths,
        max_seqlen_q=inputs.max_q,
        kv_start=None,
        block_table=inputs.table,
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


_GRAPH_SAFE = {"depth": 0}


@contextmanager
def graph_safe_slots():
    """Strict decode-graph scope (plan item 25): ``write_kv_cache`` skips its host slot read.

    Only for a caller that checks the same predicates itself as device error flags read after
    the step (the SGLang strict rollout, ``paged_kv``). Outside the scope, and under any other
    capture, the host check runs (and a capture fails on its host read).
    """
    _GRAPH_SAFE["depth"] += 1
    try:
        yield
    finally:
        _GRAPH_SAFE["depth"] -= 1


_CHECKED_SLOTS: list[tuple[int, int, int]] = []  # (address, count, capacity) of the open scopes


def _check_slots(slots: Tensor, capacity: int) -> None:
    if slots.numel() == 0:
        return
    if _GRAPH_SAFE["depth"]:
        return
    if any((slots.data_ptr(), slots.numel()) == s[:2] and s[2] <= capacity for s in _CHECKED_SLOTS):
        return
    # Check both predicates before the first write, with a single host transfer.
    _raise_slot_errors(*_slot_errors(slots, capacity).tolist())


def _merge_slots(slots: Sequence[tuple[Tensor, int]]) -> list[tuple[Tensor, int]]:
    """One entry per slot storage, with the smallest capacity it is used for."""
    merged: dict[tuple[int, int], tuple[Tensor, int]] = {}
    for t, capacity in slots:
        key = (t.data_ptr(), t.numel())
        merged[key] = (t, min(capacity, merged[key][1]) if key in merged else capacity)
    return list(merged.values())


def _slot_errors(slots: Tensor, capacity: int) -> Tensor:
    """int32 ``[2]``: a slot is outside the cache; a nonnegative slot repeats."""
    ordered = slots.sort().values if slots.numel() > 1 else slots
    duplicate = ((ordered[1:] == ordered[:-1]) & (ordered[1:] >= 0)).any()
    return torch.stack((ordered[-1] >= capacity, duplicate)).int()


def _raise_slot_errors(outside: int, repeated: int) -> None:
    if outside:
        raise ValueError("slot_mapping references a slot outside the cache")
    if repeated:
        raise ValueError("slot_mapping contains duplicate nonnegative slots")


def write_kv_cache(
    k: Tensor,
    v: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    slot_mapping: Tensor,
    *,
    backend: str,
    layout=None,
) -> None:
    """Copy ``[T, local KV heads, 128]`` rows to cache slots. Skip negative slots."""

    if backend == REFERENCE:
        _check_inference(k, v, k_cache, v_cache)
        return _reference().write_kv_cache(k, v, k_cache, v_cache, slot_mapping, layout=layout)
    _check_backend(backend)
    _, hk = _heads(layout)
    total = k.shape[0]
    _check_device(k)
    _check_bf16("k", k, (total, hk, HEAD_DIM), k.device)
    _check_bf16("v", v, (total, hk, HEAD_DIM), k.device)
    if k_cache.ndim != 4 or k_cache.shape[1:] != (PAGE_SIZE, hk, HEAD_DIM):
        raise ValueError(f"caches must be [pages, 16, {hk}, 128]")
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


class _StackState:
    ready = False

    def __init__(self, cu):
        self.lengths = cu[1:] if cu.numel() == 2 else cu[1:] - cu[:-1]


@contextmanager
def packed_attention_stack(cu_seqlens: Tensor, max_seqlen: int, *, layout, backend: str):
    """Bind one packed microbatch to consecutive local/global training calls.

    All TP ranks must enter and exit together. Use the yielded callable as
    attend(q, k, v, gate, local=True/False). Only local work is allowed inside
    the scope. Consume results outside the stack or in later local layers.
    Exit checks every layer's mask and kind before permitting backward.
    """
    if layout is None:
        raise ValueError("a stack requires a Muse KVHeadLayout")
    _heads(layout)
    error: Exception | None = None
    host = None
    cu = cu_seqlens
    limit = 0
    try:
        _check_backend(backend)
        if not isinstance(cu, Tensor):
            raise ValueError("expected cu_seqlens tensor")
        _check_device(cu)
        _check_index("cu_seqlens", cu, 1, cu.device)
        if not 2 <= cu.numel() <= 65536:
            raise ValueError("invalid number of packed boundaries")
        limit = int(max_seqlen)
        cu = cu.clone()
        host = cu.cpu().tolist()
        _check_lengths(host, host[-1], limit)
    except (ValueError, TypeError, OverflowError) as exc:
        error = exc
    layout.check_training(
        error,
        op=4,
        backend=backend,
        tokens=limit if error is None else 0,
        tensors=(cu,),
        offsets=cu,
        host=host,
    )
    assert host is not None
    state = _StackState(cu)
    flags: list[int] = []
    active = True

    def attend(q, k, v, gate, *, local: bool):
        if not active:
            raise RuntimeError("attention stack has closed")
        _validate_qkvg(q, k, v, gate, layout)
        _check_alignment(q, k, v, gate, backend)
        if q.device != cu.device or q.shape[0] != host[-1] or type(local) is not bool:
            raise ValueError("inconsistent attention layer or packed token count")
        mask = sum(int(t.requires_grad) << i for i, t in enumerate((q, k, v, gate)))
        flags.append(mask | (int(local) << 4) | (int(torch.is_grad_enabled()) << 5))
        return _GlobalGatedAttention.apply(q, k, v, gate, cu, limit, backend, local, layout, state)

    try:
        yield attend
    except Exception as exc:
        error = exc
        raise
    finally:
        active = False
        layout.check_training(
            error, op=5, backend=backend, tokens=len(flags), tensors=(), layers=flags
        )
    state.ready = True


class _GlobalGatedAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, gate, cu_seqlens, max_seqlen, backend, local, layout, stack=None):
        ctx.layout = layout
        ctx.stack = stack
        if stack is not None:
            lengths = stack.lengths
        else:
            lengths = (
                cu_seqlens[1:] if cu_seqlens.numel() == 2 else cu_seqlens[1:] - cu_seqlens[:-1]
            )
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
        if ctx.stack is not None and not ctx.stack.ready:
            raise RuntimeError("close the attention stack successfully before backward")
        q, k, v, gate, ob, lse, cu_seqlens = ctx.saved_tensors
        if dy is None:
            return (None,) * len(ctx.needs_input_grad)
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
            dq, dk, dv, dgate = _cuda_entry("backward", "train")(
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
        # All ranks checked the requires_grad mask in the forward handshake.
        if ctx.layout is not None and (needs[1] or needs[2]):
            dk, dv = ctx.layout.finish_dkv(dk, dv)
        return (
            dq if needs[0] else None,
            dk if needs[1] else None,
            dv if needs[2] else None,
            dgate if needs[3] else None,
            *((None,) * (len(needs) - 4)),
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
    layout=None,
) -> Tensor:
    """Differentiable training forward ``y = B(B(attention) * sigmoid(gate))``.

    Saves ``q, k, v, gate``, the BF16 attention output and FP32 ``lse2``; the backward is the
    deterministic contract backward (section 5) of the selected backend. The reference backend
    differentiates its PyTorch forward instead.
    """

    if backend == REFERENCE:
        _check_strict_request(window, softcap, scale, rope, layer_kind)
        return _reference().packed_forward(
            q, k, v, gate, cu_seqlens, max_seqlen, local=False, layout=layout
        )
    _check_packed_tp(
        q,
        k,
        v,
        gate,
        cu_seqlens,
        max_seqlen,
        backend,
        layout,
        local=False,
        layer_kind=layer_kind,
        window=window,
        softcap=softcap,
        scale=scale,
        rope=rope,
    )
    return _GlobalGatedAttention.apply(
        q, k, v, gate, cu_seqlens, int(max_seqlen), backend, False, layout
    )


__all__ = [
    "CONTRACT_ID",
    "GatedAttentionForward",
    "global_gated_attention",
    "global_gated_attention_forward",
    "global_gated_attention_paged",
    "paged_attention_step",
    "paged_attention_steps",
    "write_kv_cache",
]
