# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""References for Muse Glimmer gated attention (RFC #501 F4, ``global_gated_attention``).

Three references, each with a different job:

* :func:`gated_attention_fp64` is the independent correctness reference: exact causal
  softmax and sigmoid in FP64 on the candidate's own BF16 inputs, with no intermediate
  rounding. Accuracy is judged against it (contract section 9).
* :func:`gated_attention_fp32` is the WS1 golden ``forward_fp32`` path: a hand-written FP32
  softmax with TF32 and autocast disabled. It does not reproduce the strict kernels' bits.
* :func:`gated_attention_eager_bf16` reproduces the pinned eager model
  (``transformers==5.17.0``, ``modeling_muse_glimmer.py`` ``eager_attention_forward`` and
  ``MuseGlimmerTextAttention.forward``) and calibrates the normalized-error threshold.

Layouts follow the strict operator: packed ``q [T, Hq, D]``, ``k/v [T, Hk, D]``,
``gate [T, Hq * D]``, ``cu_seqlens [B + 1]``. The paged helpers model the vLLM KV cache
``[pages, page_size, Hk, D]`` with a block table.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from rl_engine.contracts.operators.gated_attention import FLOOR_FRACTION, LOCAL_WINDOW, TAU_FLOORED

HEAD_DIM = 128
NUM_Q_HEADS = 32
NUM_KV_HEADS = 2
SOFTMAX_SCALE = HEAD_DIM**-0.5


@contextmanager
def _strict_fp32():
    matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        with (
            torch.autocast(device_type="cuda", enabled=False),
            torch.autocast(device_type="cpu", enabled=False),
        ):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
        torch.backends.cudnn.allow_tf32 = cudnn_tf32


def _bounds(cu_seqlens: torch.Tensor) -> list[tuple[int, int]]:
    cu = [int(x) for x in cu_seqlens.tolist()]
    return [(cu[i], cu[i + 1]) for i in range(len(cu) - 1)]


def _sequence_attention(q, k, v, positions_q, scale, *, softmax_dtype, window=None):
    """Causal attention for one sequence. ``q [Lq, Hq, D]``, ``k/v [Lk, Hk, D]``.

    Query row ``i`` sits at key position ``positions_q[i]`` and sees keys ``0 ..= pos``.
    Returns ``[Lq, Hq, D]`` in the dtype of ``q``.
    """

    lq, hq, _ = q.shape
    lk, hk, _ = k.shape
    group = hq // hk
    key_pos = torch.arange(lk, device=q.device)
    visible = key_pos[None, :] <= positions_q[:, None]  # [Lq, Lk]
    if window is not None:
        visible &= key_pos[None, :] > positions_q[:, None] - window
    outs = []
    # One head at a time keeps the [Lq, Lk] FP64 score matrix small at long lengths.
    for h in range(hq):
        scores = (q[:, h] @ k[:, h // group].transpose(0, 1)) * scale
        scores = scores.masked_fill(~visible, float("-inf"))
        probs = torch.softmax(scores.to(softmax_dtype), dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0)  # rows without a visible key
        outs.append(probs.to(q.dtype) @ v[:, h // group])
    return torch.stack(outs, dim=1)


def gated_attention_fp64(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    scale: float = SOFTMAX_SCALE,
    window: int | None = None,
) -> torch.Tensor:
    """FP64 ``sigmoid(gate) * attention(q, k, v)`` for packed causal sequences.

    Differentiable: pass leaves created with ``.double().requires_grad_()`` (or BF16 leaves,
    which are upcast exactly) to obtain FP64 reference gradients.
    """

    q64, k64, v64, g64 = (t.to(torch.float64) for t in (q, k, v, gate))
    outs = []
    for start, end in _bounds(cu_seqlens):
        length = end - start
        pos = torch.arange(length, device=q.device)
        outs.append(
            _sequence_attention(
                q64[start:end],
                k64[start:end],
                v64[start:end],
                pos,
                scale,
                softmax_dtype=torch.float64,
                window=window,
            )
        )
    attn = torch.cat(outs, 0) if outs else q64.new_zeros(q64.shape)
    attn = attn.flatten(1)
    return attn * torch.sigmoid(g64)


def gated_attention_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    scale: float = SOFTMAX_SCALE,
    window: int | None = None,
) -> torch.Tensor:
    """WS1 golden FP32 path: hand-written softmax, FP32 throughout, TF32/autocast off."""

    with _strict_fp32():
        q32, k32, v32, g32 = (t.float() for t in (q, k, v, gate))
        outs = []
        for start, end in _bounds(cu_seqlens):
            length = end - start
            if length == 0:
                continue
            qs, ks, vs = q32[start:end], k32[start:end], v32[start:end]
            group = qs.shape[1] // ks.shape[1]
            kk = ks.repeat_interleave(group, dim=1)
            vv = vs.repeat_interleave(group, dim=1)
            scores = torch.einsum("qhd,khd->hqk", qs, kk) * scale
            causal = torch.ones(length, length, dtype=torch.bool, device=q.device).tril()
            if window is not None:
                causal = causal.triu(1 - window)
            scores = scores.masked_fill(~causal[None], float("-inf"))
            row_max = scores.amax(dim=-1, keepdim=True)
            weights = torch.exp(scores - row_max)
            probs = weights / weights.sum(dim=-1, keepdim=True)
            outs.append(torch.einsum("hqk,khd->qhd", probs, vv))
        attn = torch.cat(outs, 0) if outs else q32 + (k32.sum() + v32.sum()) * 0
        attn = attn.flatten(1)
        return attn * torch.sigmoid(g32)


def gated_attention_eager_bf16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    scale: float = SOFTMAX_SCALE,
    window: int | None = None,
) -> torch.Tensor:
    """The pinned eager model path in BF16, per sequence.

    ``matmul(q, kᵀ) * scaling`` in BF16, FP32 softmax cast back to BF16, BF16 ``P·V``,
    then ``attn_output * torch.sigmoid(gate)`` with both factors in BF16.
    """

    outs = []
    for start, end in _bounds(cu_seqlens):
        length = end - start
        if length == 0:
            continue
        qs = q[start:end].transpose(0, 1).unsqueeze(0)  # [1, Hq, L, D]
        ks = k[start:end].transpose(0, 1).unsqueeze(0)
        vs = v[start:end].transpose(0, 1).unsqueeze(0)
        group = qs.shape[1] // ks.shape[1]
        ks = ks.repeat_interleave(group, dim=1)
        vs = vs.repeat_interleave(group, dim=1)
        weights = torch.matmul(qs, ks.transpose(2, 3)) * scale
        mask = torch.full((length, length), float("-inf"), device=q.device).triu(1)
        if window is not None:
            mask = mask + torch.full_like(mask, float("-inf")).tril(-window)
        weights = weights + mask.to(weights.dtype)
        weights = torch.softmax(weights, dim=-1, dtype=torch.float32).to(qs.dtype)
        out = torch.matmul(weights, vs).transpose(1, 2).contiguous()  # [1, L, Hq, D]
        outs.append(out.reshape(length, -1))
    attn = torch.cat(outs, 0) if outs else q.flatten(1) + (k.sum() + v.sum()) * 0
    return attn * torch.sigmoid(gate[: attn.shape[0]])


# --------------------------------------------------------------------------- paged KV cache


def write_kv_cache_reference(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Write token ``i`` of ``k/v [T, Hk, D]`` to slot ``slot_mapping[i]`` (negative: skip).

    Slot ``s`` is page ``s // page_size``, row ``s % page_size``.
    """

    page_size = k_cache.shape[1]
    slots = slot_mapping.tolist()
    active = [s for s in slots if s >= 0]
    if len(active) != len(set(active)):
        raise ValueError("slot_mapping contains duplicate nonnegative slots")
    for i, slot in enumerate(slots):
        if slot < 0:
            continue
        k_cache[slot // page_size, slot % page_size] = k[i]
        v_cache[slot // page_size, slot % page_size] = v[i]


def gather_paged_kv(
    cache: torch.Tensor, block_table: torch.Tensor, seq: int, length: int
) -> torch.Tensor:
    """The first ``length`` cached rows of sequence ``seq`` as ``[length, Hk, D]``."""

    page_size = cache.shape[1]
    pages = (length + page_size - 1) // page_size
    ids = block_table[seq, :pages].long()
    return cache[ids].reshape(pages * page_size, *cache.shape[2:])[:length]


def paged_gated_attention_fp64(
    q: torch.Tensor,
    gate: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float = SOFTMAX_SCALE,
) -> torch.Tensor:
    """FP64 reference for the paged roles: query ``i`` of ``q_len`` new tokens sits at
    position ``seq_len - q_len + i``."""

    q64, g64 = q.to(torch.float64), gate.to(torch.float64)
    outs = []
    for seq, (start, end) in enumerate(_bounds(cu_seqlens_q)):
        q_len = end - start
        kv_len = int(seq_lens[seq])
        ks = gather_paged_kv(k_cache, block_table, seq, kv_len).to(torch.float64)
        vs = gather_paged_kv(v_cache, block_table, seq, kv_len).to(torch.float64)
        pos = kv_len - q_len + torch.arange(q_len, device=q.device)
        outs.append(
            _sequence_attention(q64[start:end], ks, vs, pos, scale, softmax_dtype=torch.float64)
        )
    attn = torch.cat(outs, 0) if outs else q64.new_zeros(q64.shape)
    return attn.flatten(1) * torch.sigmoid(g64)


# --------------------------------------------------------------------------- judgment


ATTENTION_BF16_ATOL = 5e-2
ATTENTION_BF16_RTOL = 2e-2


@dataclass(frozen=True)
class TensorVerdict:
    name: str
    elementwise_ok: bool
    normalized_ok: bool
    structural_zero_ok: bool
    finite_ok: bool
    max_abs_err: float
    worst_slice: tuple[int, int] | None
    worst_normalized_err: float
    worst_floored_dq_err: float | None = None

    @property
    def ok(self) -> bool:
        return (
            self.elementwise_ok
            and self.normalized_ok
            and (
                self.worst_floored_dq_err is None or self.worst_floored_dq_err <= TAU_FLOORED["dq"]
            )
            and self.structural_zero_ok
            and self.finite_ok
        )


ZERO_REFERENCE_RELATIVE_NORM = 1e-8
AUXILIARY_FLOOR_FRACTION = FLOOR_FRACTION


def normalized_errors(
    candidate: torch.Tensor,
    reference: torch.Tensor,
    cu_seqlens: torch.Tensor,
    heads: int,
    *,
    floor_fraction: float = 0.0,
) -> list[tuple[int, int, float | None]]:
    """``‖c - r‖₂ / ‖r‖₂`` per (sequence, head) for a token-major ``[T, heads * D]`` or
    ``[T, heads, D]`` tensor (the formal contract section 9 metric, ``floor_fraction=0``).

    ``floor_fraction > 0`` gives the second metric ``‖c - r‖₂ / max(‖r‖₂, f · rms)``,
    ``rms`` the root mean square of this tensor's reference slice norms. For dq both ratios must
    pass. Where the exact gradient is orders of magnitude
    below a typical slice (a saturated softmax makes ``dq`` tiny and the flash-form
    ``D = rowsum(dO * O)`` error then dominates) the formal ratio explodes for any BF16
    kernel, but a floor could also hide an error in a genuinely low-norm head.

    ``None`` marks a zero reference slice: ``‖r‖₂ <= 1e-8 * max(‖R‖₂, ‖C‖₂)`` with ``R`` and
    ``C`` the whole reference and candidate tensors. Such slices are zero in exact arithmetic
    (e.g. ``dq`` of a one-token sequence, whose only key makes the softmax constant) and the
    FP64 value is rounding noise; contract section 9 judges them elementwise only, which also
    catches a candidate that is large where the reference is not.
    """

    if candidate.shape[0] == reference.shape[0] == 0:
        return []
    c = candidate.to(torch.float64).reshape(candidate.shape[0], heads, -1)
    r = reference.to(torch.float64).reshape(reference.shape[0], heads, -1)
    scale = max(float(r.pow(2).sum().sqrt()), float(c.pow(2).sum().sqrt()))
    zero = ZERO_REFERENCE_RELATIVE_NORM * scale
    slices: list[tuple[int, int, float, float]] = []
    for seq, (start, end) in enumerate(_bounds(cu_seqlens)):
        if end == start:
            continue
        diff = (c[start:end] - r[start:end]).pow(2).sum(dim=(0, 2)).sqrt()
        norm = r[start:end].pow(2).sum(dim=(0, 2)).sqrt()
        slices.extend((seq, h, float(diff[h]), float(norm[h])) for h in range(heads))
    if not slices:
        return []
    rms = (sum(n * n for *_, n in slices) / len(slices)) ** 0.5
    floor = floor_fraction * rms
    return [(seq, h, None if n <= zero else d / max(n, floor)) for seq, h, d, n in slices]


def judge_tensor(
    name: str,
    candidate: torch.Tensor,
    reference: torch.Tensor,
    cu_seqlens: torch.Tensor,
    heads: int,
    tau: float,
    *,
    structural_zero_rows: torch.Tensor | None = None,
) -> TensorVerdict:
    """Contract section 9 for one tensor: elementwise WS1 attention BF16 bound, per
    (sequence, head) normalized error ``<= tau``, exact zeros on structurally empty rows,
    no NaN or infinity."""

    c = candidate.to(torch.float64)
    r = reference.to(torch.float64)
    finite_ok = bool(torch.isfinite(c).all())
    err = (c - r).abs()
    elementwise_ok = bool((err <= ATTENTION_BF16_ATOL + ATTENTION_BF16_RTOL * r.abs()).all())
    structural_zero_ok = True
    if structural_zero_rows is not None and bool(structural_zero_rows.any()):
        structural_zero_ok = bool((candidate[structural_zero_rows] == 0).all())
    worst = None
    worst_err = 0.0
    for seq, head, value in normalized_errors(candidate, reference, cu_seqlens, heads):
        if value is not None and value > worst_err:
            worst, worst_err = (seq, head), value
    worst_floored = None
    if name == "dq":
        values = normalized_errors(
            candidate, reference, cu_seqlens, heads, floor_fraction=FLOOR_FRACTION
        )
        worst_floored = max((v for _, _, v in values if v is not None), default=0.0)
    return TensorVerdict(
        name=name,
        elementwise_ok=elementwise_ok,
        normalized_ok=worst_err <= tau,
        structural_zero_ok=structural_zero_ok,
        finite_ok=finite_ok,
        max_abs_err=float(err.max()) if err.numel() else 0.0,
        worst_slice=worst,
        worst_normalized_err=worst_err,
        worst_floored_dq_err=worst_floored,
    )


def max_normalized_error(
    candidate: torch.Tensor, reference: torch.Tensor, cu_seqlens: torch.Tensor, heads: int
) -> float:
    values = [v for _, _, v in normalized_errors(candidate, reference, cu_seqlens, heads) if v]
    return max(values) if values else 0.0


def softmax_scale_constants() -> dict[str, str]:
    """The contract constants as FP32 hex bit patterns (contract section 3)."""

    def hexbits(value: float) -> str:
        return "0x%08X" % torch.tensor(value, dtype=torch.float32).view(torch.int32).item()

    return {
        "C": hexbits(SOFTMAX_SCALE * math.log2(math.e)),
        "SM_SCALE": hexbits(SOFTMAX_SCALE),
        "LOG2E": hexbits(math.log2(math.e)),
    }


def canonical_query_chunks(length: int, chunks: int = 8) -> Sequence[tuple[int, int]]:
    """Contract section 6: ``chunk_len = ceil(L / 8)``; trailing chunks may be empty."""

    chunk_len = -(-length // chunks) if length else 0
    return [(min(c * chunk_len, length), min((c + 1) * chunk_len, length)) for c in range(chunks)]


__all__ = [
    "NativeGlobalGatedAttentionOp",
    "NativeLocalGatedAttentionOp",
    "ATTENTION_BF16_ATOL",
    "ATTENTION_BF16_RTOL",
    "HEAD_DIM",
    "NUM_KV_HEADS",
    "NUM_Q_HEADS",
    "SOFTMAX_SCALE",
    "TensorVerdict",
    "AUXILIARY_FLOOR_FRACTION",
    "ZERO_REFERENCE_RELATIVE_NORM",
    "canonical_query_chunks",
    "gated_attention_eager_bf16",
    "gated_attention_fp32",
    "gated_attention_fp64",
    "gather_paged_kv",
    "judge_tensor",
    "max_normalized_error",
    "normalized_errors",
    "paged_gated_attention_fp64",
    "softmax_scale_constants",
    "write_kv_cache_reference",
]


class NativeGlobalGatedAttentionOp:
    """WS1 harness entry for ``global_gated_attention``.

    ``forward`` is the pinned eager BF16 model path; ``forward_fp32`` is the FP32 golden. Neither
    is a strict backend: the strict kernels are the CUDA and Triton candidates.
    """

    def __call__(self, q, k, v, gate, cu_seqlens, max_seqlen):
        return self.forward(q, k, v, gate, cu_seqlens, max_seqlen)

    def forward(self, q, k, v, gate, cu_seqlens, max_seqlen):
        del max_seqlen
        return gated_attention_eager_bf16(q, k, v, gate, cu_seqlens)

    def forward_fp32(self, q, k, v, gate, cu_seqlens, max_seqlen):
        del max_seqlen
        return gated_attention_fp32(q, k, v, gate, cu_seqlens)


class NativeLocalGatedAttentionOp:
    backend = "pytorch"

    def __call__(self, q, k, v, gate, cu_seqlens, max_seqlen):
        return self.forward(q, k, v, gate, cu_seqlens, max_seqlen)

    def forward(self, q, k, v, gate, cu_seqlens, max_seqlen):
        return gated_attention_eager_bf16(q, k, v, gate, cu_seqlens, window=LOCAL_WINDOW)

    def forward_fp32(self, q, k, v, gate, cu_seqlens, max_seqlen):
        return gated_attention_fp32(q, k, v, gate, cu_seqlens, window=LOCAL_WINDOW)
