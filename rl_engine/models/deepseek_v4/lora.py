# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""LoRA adapters on frozen DSv4 FP8 linears, numeric profile ``dsv4-lora-v1``.

Unmerged (user decision 2026-11-11): the rollout must run the same forward, so the FP8
base weights are never touched. With ``A`` BF16 ``[r, in]``, ``B`` BF16 ``[out, r]`` and
``scale = alpha / r``::

    h = BF16(x @ A^T)                     DeepGEMM bf16_gemm_nt, FP32 accumulate, one round
    d = h @ B^T                           DeepGEMM bf16_gemm_nt, FP32
    y = BF16(FP32(y_base) + scale * d)    two correctly rounded FP32 steps, one BF16 round

The rank is padded with zeros to a multiple of 64 for DeepGEMM: the zero rows of ``A`` and
columns of ``B`` add exact zeros, so the padding changes no byte. Each row depends only
on its own input, so the forward is batch-invariant
(``tests/models/test_dsv4_lora.py``). Off SM90 the same two FP32-accumulate projections use
the batch-invariant deterministic Triton GEMM instead of DeepGEMM (same math, different
low-bit rounding order). With ``RLK_LORA_FUSED_EPILOGUE=1`` on SM12x the dense forward uses the
opt-in ``dsv4-lora-v2`` profile: the same formula computed by the fused epilogue with separately
rounded FP32 multiply/add (deterministic and row/batch-invariant, but not byte-identical to
``dsv4-lora-v1``).

Backward (``g = dL/dy``; the base weight is frozen), in FP32::

    dd = scale * g
    dB = dd^T h        dh = dd B        dA = dh^T x        dx = dh A

``dA`` / ``dB`` reduce over tokens with ``torch.mm``. That is deterministic run to run
for fixed shapes, not batch-invariant (as for any weight gradient).

DSv4 attention targets (user decision): ``wq_a``, ``wkv``, ``wq_b`` and ``wo_b``.

MoE (:class:`MoeLora`, Megatron-Bridge's default ``share_expert_adapters=True``): one
``fc1`` / ``fc2`` adapter pair shared by all routed experts, and one pair for the shared
expert. Routed ``fc1``: ``z = FP32 z_base + lora_delta(x)`` before the clamp-SwiGLU (the
delta depends only on the token, so it is computed once per token and gathered to its 6
rows); routed ``fc2``: ``y = BF16(FP32(y_base) + lora_delta(h))`` with ``h`` the BF16
SwiGLU output (``p_s`` already applied).

Expert parallelism: as in Megatron-Bridge (the routed adapter is broadcast from EP rank 0
and its gradients are all-reduced over the EP group), the routed adapter is one global
adapter. The token's rank computes ``u1 = BF16(x A1^T)`` and sends it with the MXFP8 row;
the expert's rank applies ``B1``. That gives the EP = 1 bytes (the GEMMs are row-invariant).
The routed adapters' gradients are summed over the EP group inside the backward; the
shared-expert adapter is an ordinary data-parallel parameter.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from rl_engine.utils.logger import logger

PROFILE = "dsv4-lora-v1"
FUSED_PROFILE = "dsv4-lora-v2"
TARGETS = ("wq_a", "wkv", "wq_b", "wo_b")
_RANK_ALIGN = 64


@dataclass
class LoraAdapter:
    a: Tensor  # BF16 [r, in], trainable
    b: Tensor  # BF16 [out, r], trainable
    alpha: float

    def __post_init__(self) -> None:
        if self.a.dtype != torch.bfloat16 or self.b.dtype != torch.bfloat16:
            raise TypeError("LoRA A and B must be BF16")
        if self.a.dim() != 2 or self.b.dim() != 2 or self.b.shape[1] != self.a.shape[0]:
            raise ValueError(f"A {tuple(self.a.shape)} and B {tuple(self.b.shape)} do not match")

    @property
    def rank(self) -> int:
        return int(self.a.shape[0])

    @property
    def scale(self) -> float:
        return float(self.alpha) / self.rank

    @property
    def in_features(self) -> int:
        return int(self.a.shape[1])

    @property
    def out_features(self) -> int:
        return int(self.b.shape[0])

    @classmethod
    def init(cls, in_features, out_features, rank, alpha, device="cuda", seed=0, zero_b=True):
        """Kaiming-style ``A``, zero ``B`` (the usual start: the adapter adds nothing)."""
        g = torch.Generator(device=device).manual_seed(seed)
        f32 = torch.float32  # explicit: callers may run under another default dtype (vLLM)
        a = torch.randn(rank, in_features, generator=g, device=device, dtype=f32)
        a = (a / in_features**0.5).to(torch.bfloat16)
        if zero_b:
            b = torch.zeros(out_features, rank, dtype=torch.bfloat16, device=device)
        else:
            b = torch.randn(out_features, rank, generator=g, device=device, dtype=f32)
            b = (b / rank**0.5).to(torch.bfloat16)
        return cls(a, b, alpha)


class _RolloutAdapter(LoraAdapter):
    """Logical A/B views into the captured GEMM weights. Only for reserved rollout slots."""

    joint_a: Tensor
    joint_index: int

    def __init__(self, ad: LoraAdapter):
        self.storage = _padded(ad)
        a, b = self.storage
        super().__init__(a[: ad.rank], b[:, : ad.rank], ad.alpha)


def reserve_padded(ad: LoraAdapter) -> LoraAdapter:
    """Allocate once. Updates through a/b change the very storage replay reads."""
    if isinstance(ad, _RolloutAdapter) or ad.rank % _RANK_ALIGN == 0:
        return ad
    return _RolloutAdapter(ad)


def _padded_a(ad: LoraAdapter) -> Tensor:
    """Prepare only the down projection. Training always reads the current weights."""
    if isinstance(ad, _RolloutAdapter):
        return ad.storage[0]
    r = ad.rank
    rp = -(-r // _RANK_ALIGN) * _RANK_ALIGN
    if rp == r:
        return ad.a.detach().contiguous()
    a = ad.a.new_zeros((rp, ad.in_features))
    a[:r] = ad.a.detach()
    return a


def _padded_b(ad: LoraAdapter) -> Tensor:
    """Prepare only the up projection, without retaining a copy across updates."""
    if isinstance(ad, _RolloutAdapter):
        return ad.storage[1]
    r = ad.rank
    rp = -(-r // _RANK_ALIGN) * _RANK_ALIGN
    if rp == r:
        return ad.b.detach().contiguous()
    b = ad.b.new_zeros((ad.out_features, rp))
    b[:, :r] = ad.b.detach()
    return b


def _padded(ad: LoraAdapter) -> tuple[Tensor, Tensor]:
    if isinstance(ad, _RolloutAdapter):
        return ad.storage
    return _padded_a(ad), _padded_b(ad)


def prepare_rollout_adapters(
    adapters: list[tuple[dict, MoeLora | None]],
) -> list[tuple[dict, MoeLora | None]]:
    """Build rollout-owned containers without replacing the caller's adapter slots.

    Aligned and already reserved adapters keep their storage. Only unaligned
    adapters need new padded buffers before capture.
    """
    join_a = _fused_epilogue_enabled()
    prepared = []
    for attention, moe in adapters:
        slots = {
            name: reserve_padded(ad) if ad is not None else None for name, ad in attention.items()
        }
        # Keep disjoint 64-row padded views for the unfused reference and IPC updates.
        # Joining the output columns changes neither the K dimension nor its traversal.
        a0, a1 = slots.get("wq_a"), slots.get("wkv")
        if (
            join_a
            and isinstance(a0, _RolloutAdapter)
            and isinstance(a1, _RolloutAdapter)
            # Never rebind storage that a caller may already have captured.
            and a0 is not attention["wq_a"]
            and a1 is not attention["wkv"]
            and a0.rank == a1.rank == 16
            and a0.in_features == a1.in_features
            and a0.a.is_cuda
            and a0.a.device == a0.b.device == a1.a.device == a1.b.device
            and torch.cuda.get_device_capability(a0.a.device) == (9, 0)
        ):
            joint = torch.cat((a0.storage[0], a1.storage[0]))
            for index, ad in enumerate((a0, a1)):
                buf = joint.narrow(0, index * 64, 64)
                ad.storage = (buf, ad.storage[1])
                ad.a = buf[: ad.rank]
                ad.joint_a = joint
                ad.joint_index = index
        if moe is not None:
            moe = replace(moe, **{name: reserve_padded(ad) for name, ad in moe.adapters()})
        prepared.append((slots, moe))
    return prepared


def _gemm_nt(x: Tensor, w: Tensor) -> Tensor:
    from rl_engine.kernels.ops.cuda.matmul.deepgemm import require_deepgemm

    out = torch.empty(x.shape[0], w.shape[0], dtype=torch.float32, device=x.device)
    if x.shape[0]:
        dg, _ = require_deepgemm(x.device)
        dg.bf16_gemm_nt(x.contiguous(), w, out)
    return out


def lora_hidden(x: Tensor, ad: LoraAdapter) -> Tensor:
    """``h = BF16(x @ A^T)`` ``[T, r]`` (the unpadded rank)."""
    return _a_projection(x, _padded_a(ad), rank=ad.rank)


def lora_delta(x: Tensor, ad: LoraAdapter) -> Tensor:
    """``scale * (BF16(x A^T) B^T)`` FP32 ``[T, out]``; ``x`` BF16 ``[T, in]``."""
    if x.dtype != torch.bfloat16 or x.shape[-1] != ad.in_features:
        raise ValueError(f"x must be BF16 [T, {ad.in_features}]")
    a, b = _padded(ad)
    h = _a_projection(x, a)
    return _delta_fp32(h, b) * ad.scale


def lora_up(h: Tensor, ad: LoraAdapter) -> Tensor:
    """``scale * (h B^T)`` FP32 for ``h = lora_hidden(x)`` (BF16 ``[n, r]``): the second half
    of :func:`lora_delta`, byte-equal to it row for row."""
    b = _padded_b(ad)
    rp = b.shape[1]
    if h.shape[1] != rp:
        hp = torch.zeros(h.shape[0], rp, dtype=torch.bfloat16, device=h.device)
        hp[:, : h.shape[1]] = h
        h = hp
    return _delta_fp32(h, b) * ad.scale


def _fused_epilogue_enabled() -> bool:
    """Enable fused LoRA forward paths using the shared default-off switch.

    On SM12x the dense path selects the opt-in v2 numeric profile. On SM90
    the rollout slice path keeps the v1 rounding order and output bytes.
    """
    return os.environ.get("RLK_LORA_FUSED_EPILOGUE", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


_DET_GEMM_OP = None
# CUDA grid-y is capped at 65535 blocks of 64 rows each; larger outputs are chunked.
_MAX_GRID_ELEMS = 65535 * 64


def _det_gemm_fp32(a: Tensor, b: Tensor) -> Tensor:
    """Fixed-order FP32-output Triton GEMM (no split-K, so row/batch-invariant).

    Runs without autograd, matching the DeepGEMM path: ``lora_apply`` is the inference forward and
    adapter gradients are computed explicitly by :func:`lora_backward`.
    """
    global _DET_GEMM_OP
    m, n = a.shape[0], b.shape[1]
    with torch.no_grad():
        if m > _MAX_GRID_ELEMS:
            return torch.cat(
                [
                    _det_gemm_fp32(a[s : s + _MAX_GRID_ELEMS], b)
                    for s in range(0, m, _MAX_GRID_ELEMS)
                ],
                dim=0,
            )
        if n > _MAX_GRID_ELEMS:
            return torch.cat(
                [
                    _det_gemm_fp32(a, b[:, s : s + _MAX_GRID_ELEMS])
                    for s in range(0, n, _MAX_GRID_ELEMS)
                ],
                dim=1,
            )
        if m == 0 or n == 0:
            return torch.empty((m, n), dtype=torch.float32, device=a.device)
        from rl_engine.backends.shared.triton.gemm.det_gemm import TritonDetGemmOp

        if _DET_GEMM_OP is None:
            _DET_GEMM_OP = TritonDetGemmOp()
        # Triton launches on the current device's stream; match the operand device.
        with torch.cuda.device(a.device):
            return _DET_GEMM_OP.forward_fp32(a, b)


def _mm_strict_fp32(a: Tensor, b: Tensor) -> Tensor:
    """CPU fallback: disable autocast and pin the complete FP32 precision policy."""
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        with torch.autocast(device_type=a.device.type, enabled=False):
            return a @ b
    finally:
        torch.set_float32_matmul_precision(prev)


def _a_projection(x: Tensor, a: Tensor, *, rank: int | None = None) -> Tensor:
    """``BF16(x A^T)``: DeepGEMM on SM90, batch-invariant deterministic Triton GEMM elsewhere."""
    if x.is_cuda and torch.cuda.get_device_capability(x.device)[0] == 9:
        out = _gemm_nt(x, a)
    elif x.is_cuda:
        out = _det_gemm_fp32(x, a.t())
    else:
        out = _mm_strict_fp32(x.float(), a.float().t())
    # Split projections need a compact hidden tensor. Trim before the BF16 cast
    # so it packs the logical columns without a separate contiguous copy.
    if rank is not None:
        out = out[:, :rank]
    return out.to(torch.bfloat16)


def _delta_fp32(h: Tensor, b: Tensor) -> Tensor:
    """FP32 delta ``h @ B^T``: DeepGEMM on SM90, batch-invariant deterministic Triton GEMM
    elsewhere."""
    if h.is_cuda and torch.cuda.get_device_capability(h.device)[0] == 9:
        return _gemm_nt(h, b)
    if h.is_cuda:
        return _det_gemm_fp32(h, b.t())
    return _mm_strict_fp32(h.float(), b.float().t())


def lora_apply(
    y_base: Tensor,
    x: Tensor,
    ad: LoraAdapter | Mapping[str, LoraAdapter | None],
    *,
    slices: Sequence[tuple[str, int, int]] | None = None,
) -> Tensor:
    """Add one LoRA adapter, or named adapters on ordered output column slices.

    Set ``RLK_LORA_FUSED_EPILOGUE=1`` before rollout adapter preparation and graph
    capture to use the SM90 slice path or the eligible SM12x dense epilogue.
    The SM90 path retains the v1 numeric profile.
    """
    fused = _fused_epilogue_enabled()
    if slices is None:
        if not isinstance(ad, LoraAdapter):
            raise TypeError("A dense projection requires one LoRA adapter")
        return _lora_apply_dense(y_base, x, ad, fused=fused)
    if not isinstance(ad, Mapping):
        raise TypeError("Sliced projections require a mapping of LoRA adapters")
    return _lora_apply_slices(y_base, x, slices, ad, fused=fused)


def _lora_apply_dense(y_base: Tensor, x: Tensor, ad: LoraAdapter, *, fused: bool) -> Tensor:
    a, b = _padded(ad)
    if x.dtype != torch.bfloat16 or x.shape[-1] != ad.in_features:
        raise ValueError(f"x must be BF16 [T, {ad.in_features}]")
    # The raw Triton kernel is not autograd-differentiable; only use it when no gradient
    # must flow through the inputs (the models run this forward inside a Function.forward).
    needs_grad = torch.is_grad_enabled() and (x.requires_grad or y_base.requires_grad)
    h = None
    if fused and not needs_grad:
        from rl_engine.backends.shared.triton.gemm.lora_epilogue import fused_lora_apply

        # Fused is SM12x-only, where DeepGEMM (SM90-only) cannot compute the A-projection, so
        # use the portable GEMM there; on SM90 this is still DeepGEMM (paths with fused
        # ineligible fall back with the same h).
        h = _a_projection(x, a)
        out = fused_lora_apply(y_base, h, b, ad.scale)
        if out is not None:
            logger.info_once("DSv4 LoRA numeric profile: %s", FUSED_PROFILE)
            return out
    if h is None:
        h = _a_projection(x, a)
    logger.info_once("DSv4 LoRA numeric profile: %s", PROFILE)
    return (y_base.float() + _delta_fp32(h, b) * ad.scale).to(torch.bfloat16)


def _lora_apply_slices(
    y: Tensor,
    x: Tensor,
    slices: Sequence[tuple[str, int, int]],
    adapters: Mapping[str, LoraAdapter | None],
    *,
    fused: bool,
) -> Tensor:
    active = [(lo, hi, ad) for k, lo, hi in slices if (ad := adapters.get(k)) is not None]
    if not active:
        return y

    # Check every active slice before launching even the first projection.
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0] or x.dtype != torch.bfloat16:
        raise ValueError("expected BF16 x and 2D base with matching rows")
    last = 0
    for lo, hi, ad in active:
        if not 0 <= last <= lo < hi <= y.shape[1] or hi - lo != ad.out_features:
            raise ValueError("invalid DSv4 LoRA slice bounds")
        if x.shape[1] != ad.in_features:
            raise ValueError("invalid DSv4 LoRA projection input")
        if not x.device == y.device == ad.a.device == ad.b.device:
            raise ValueError("DSv4 LoRA slice operands must share a device")
        last = hi

    # As in the dense path, never bypass autograd for an input that needs it.
    needs_grad = torch.is_grad_enabled() and (x.requires_grad or y.requires_grad)
    if (
        fused
        and not needs_grad
        and y.is_cuda
        and y.dtype == torch.bfloat16
        and y.stride(1) == 1
        and torch.cuda.get_device_capability(y.device) == (9, 0)
    ):
        logger.info_once("DSv4 LoRA numeric profile: %s", PROFILE)
        with torch.cuda.device(y.device):
            return _apply_sm90_slices(y, x, active)

    parts, last = [], 0
    for lo, hi, ad in active:
        parts += [y[:, last:lo], _lora_apply_dense(y[:, lo:hi], x, ad, fused=fused)]
        last = hi
    parts.append(y[:, last:])
    return torch.cat([part for part in parts if part.shape[1]], dim=1)


def _apply_sm90_slices(y: Tensor, x: Tensor, active: list[tuple[int, int, LoraAdapter]]) -> Tensor:
    """Write covered columns once and batch adjacent WQ-A / WKV in one launch."""
    from rl_engine.backends.shared.triton.gemm.dsv4_lora_store import store_delta, store_pair

    def project(ad):
        a, b = _padded(ad)
        h = _gemm_nt(x, a).to(torch.bfloat16)
        return _gemm_nt(h, b)

    # Only reserved SM90 rollout slots have zero-filled rank padding. The original
    # projection path remains available for partial slices, training and other ranks.
    if y.numel() and all(isinstance(ad, _RolloutAdapter) and ad.rank == 16 for _, _, ad in active):
        from rl_engine.backends.shared.triton.gemm.dsv4_lora_sm90 import up

        if len(active) == 2:
            (lo, split, ad0), (start, end, ad1) = active
            if (
                lo == 0
                and split == start
                and split % 128 == 0
                and end == y.shape[1]
                and isinstance(ad0, _RolloutAdapter)
                and isinstance(ad1, _RolloutAdapter)
                and getattr(ad0, "joint_index", None) == 0
                and getattr(ad1, "joint_index", None) == 1
                and ad0.joint_a is ad1.joint_a
            ):
                h = _gemm_nt(x, ad0.joint_a)
                return up(y, h, ad0.b, ad0.scale, second=(ad1.b, ad1.scale))
        if len(active) == 1 and active[0][:2] == (0, y.shape[1]):
            ad = active[0][2]
            h = _gemm_nt(x, _padded_a(ad))
            return up(y, h[:, :16], ad.b, ad.scale)
    result = torch.empty_like(y, memory_format=torch.contiguous_format)
    if len(active) == 2:
        (start, split, first), (second_start, end, second) = active
        if start == 0 and split == second_start and end == y.shape[1]:
            store_pair(y, project(first), first.scale, project(second), second.scale, result)
            return result
    last = 0
    for lo, hi, ad in active:
        if last < lo:
            result[:, last:lo].copy_(y[:, last:lo])
        store_delta(y[:, lo:hi], project(ad), ad.scale, result[:, lo:hi])
        last = hi
    if last < y.shape[1]:
        result[:, last:].copy_(y[:, last:])
    return result


def lora_backward(dy: Tensor, x: Tensor, ad: LoraAdapter) -> tuple[Tensor, Tensor, Tensor]:
    """``(dx FP32 [T, in], dA FP32 [r, in], dB FP32 [out, r])`` from ``dy`` ``[T, out]``."""
    h = lora_hidden(x, ad).float()
    dd = dy.float() * ad.scale
    db = dd.t() @ h
    dh = dd @ ad.b.detach().float()
    da = dh.t() @ x.float()
    dx = dh @ ad.a.detach().float()
    return dx, da, db


@dataclass
class MoeLora:
    """DSv4 MoE LoRA: routed ``fc1`` (H -> 2F, gate rows then up rows) and ``fc2``
    (F -> H) shared by every routed expert; optional shared-expert ``fc1`` / ``fc2``."""

    fc1: LoraAdapter | None = None
    fc2: LoraAdapter | None = None
    shared_fc1: LoraAdapter | None = None
    shared_fc2: LoraAdapter | None = None

    def adapters(self) -> list[tuple[str, LoraAdapter]]:
        names = ("fc1", "fc2", "shared_fc1", "shared_fc2")
        return [(n, getattr(self, n)) for n in names if getattr(self, n) is not None]


_ATTN = ("wq_a", "wkv", "wq_b", "wo_b")
_MOE = ("fc1", "fc2", "shared_fc1", "shared_fc2")


def adapters_from_tensors(tensors: dict, layers: list[int], alpha: float):
    """Per layer ``(attention dict, MoeLora | None)`` from the ``rlkernel`` engine's exported
    adapters (``layers.<i>.attn.<target>.lora_A`` / ``.lora_B``, ``layers.<i>.moe.<name>...``;
    the rollout plugins' adapter sync). Every tensor must be used."""
    used = set()

    def get(prefix):
        a, b = f"{prefix}.lora_A", f"{prefix}.lora_B"
        if a not in tensors:
            return None
        used.update((a, b))
        return LoraAdapter(tensors[a], tensors[b], alpha)

    out = []
    for i in layers:
        attn = {t: ad for t in _ATTN if (ad := get(f"layers.{i}.attn.{t}")) is not None}
        moe = {n: ad for n in _MOE if (ad := get(f"layers.{i}.moe.{n}")) is not None}
        out.append((attn, MoeLora(**moe) if moe else None))
    extra = set(tensors) - used
    if extra:
        raise ValueError(f"adapters for layers this rollout does not hold: {sorted(extra)[:4]}")
    return out


# ---- ROCm P5 projection boundary (from dsv4-rocm) ----


def lora_projection(
    x: torch.Tensor,
    a: torch.Tensor | None,
    b: torch.Tensor | None,
    alpha: float,
    *,
    base_output: torch.Tensor | None = None,
    recompute: bool = False,
) -> torch.Tensor:
    """Return base-only, LoRA-only or FP32 base+delta before the next P5 boundary.

    The caller owns the frozen quantized base and its input-gradient path.
    Do not detach base_output: frozen base weights still contribute to dX.
    FC1 leaves the result FP32 for activation; FC2's final cast belongs to
    the enclosing expert module. No route weight is applied here.
    """
    if (a is None) != (b is None):
        raise ValueError("LoRA A and B must either both be present or both be absent")
    if base_output is not None:
        if x.ndim != 2 or base_output.ndim != 2 or base_output.shape[0] != x.shape[0]:
            raise ValueError("base_output must have shape [M,N] with the same M as X")
        if base_output.dtype != torch.float32:
            raise TypeError("base_output must be FP32; do not round before adding LoRA")
        if base_output.device != x.device:
            raise ValueError("base_output and LoRA must share one device")
    if a is None or b is None:
        if base_output is None:
            raise ValueError("projection requires a base output or a LoRA adapter")
        return base_output
    if base_output is not None and (b.ndim != 2 or base_output.shape[1] != b.shape[0]):
        raise ValueError("base_output width must equal the LoRA output width")
    # Lazy import: keep the SM90 LoRA path above free of the ROCm/portable op module.
    from rl_engine.ops.moe.lora_delta import shared_grouped_lora_delta

    delta = shared_grouped_lora_delta(x, a, b, alpha, recompute=recompute)
    return delta if base_output is None else base_output + delta
