# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Qwen4 MoE router (golden): FP32 softmax over 256 experts, top-8, renormalize.

QW4-26 (#923). The forward arithmetic is the one of vLLM's ``topk_softmax``
(``csrc/moe/topk_softmax_kernels.cu``, ``topkGating`` with ``SCORING_SOFTMAX``,
no correction bias), written out so a CUDA kernel can match it byte for byte
and so the native vLLM rollout and the RL-Kernel path pick the same experts.

Lane layout (one 32-lane row group per token, as vLLM launches 256 experts)::

    elts  = 16 // itemsize(logits)          16-byte loads: BF16 -> 8, FP32 -> 4
    vecs  = max(1, E // (elts * 32))
    vpt   = vecs * elts                     experts per lane
    lanes = E // vpt                        power of two, <= 32
    slot (j, i) of lane l  ->  expert  l * elts + j * elts * lanes + i

so for E = 256 a BF16 row gives lane ``l`` experts ``8l .. 8l+7`` and an FP32
row gives ``4l .. 4l+3`` and ``128+4l .. 128+4l+3``. The reduction tree below
therefore depends on the logits dtype; that is part of the contract.

Forward, per token, ``x`` = logits upcast to FP32 (exact)::

    m_l   = fmax over lane l's slots, in slot order        (NaN is skipped)
    m     = butterfly fmax over lanes, masks lanes/2 .. 1
    e_s   = expf(x_s - m)                                  libdevice (run on CUDA)
    S_l   = ((0 + e_0) + e_1) + ...  over lane l's slots, in slot order
    S     = butterfly sum: S_l <- S_l + S_{l ^ mask}, masks lanes/2 .. 1
    p_s   = e_s * (1 / S)                                  reciprocal, then multiply
    p_s   = 0 if p_s is NaN or Inf
    ids   = the 8 largest p, ties to the smaller expert id, in that order
    W     = ((((0 + p_ids0) + p_ids1) + ...) + p_ids7)     selection order
    scale = c / (W if W > 0 else 1)  if renormalize, else c    c = routed_scaling_factor
    out_k = p_idsk * scale

The probabilities are never negative after the clamp, so comparing them as
floats and comparing their bits give the same order; ``ids`` is the key
``(p bits descending, expert id ascending)`` that R3 replay (QW4-27) records.

R3 replay: with ``replay_ids`` the selection step is skipped and the supplied
ids are used in the order given; everything else is unchanged, so replaying
the router's own ids is bitwise equal to not replaying. The ids must be kept
in selection order: ``W`` is an ordered sum.

Backward (``ids`` are not differentiable), given ``d = dL/dout`` ``[T, 8]``.

With ``renormalize`` the full-softmax denominator cancels:
``out_k = c * exp(x_idsk) / sum_j exp(x_idsj)``, a softmax over the eight
selected logits only, so the other ``E - 8`` logits get an exact zero::

    q_k    = out_k / c
    g      = ((d_0 * q_0) + d_1 * q_1) + ...                   ascending k, no FMA
    dlogit = out_k * (d_k - g)   at ids_k,   0 elsewhere

Without ``renormalize`` the full softmax stays and ``dlogit`` is dense::

    dw_k   = c * d_k
    h      = ((dw_0 * p_ids0) + dw_1 * p_ids1) + ...           ascending k, no FMA
    dp     = dw scattered to the selected experts, 0 elsewhere
    dlogit = p * (dp - h)                                       all E experts

The gate GEMM's dX and dW are not new reductions here; they are the
deterministic GEMM of the §5.1 reuse audit, ``route_backward_dx`` composes it
with the leaf-tree gold.

On CPU, ``torch.exp`` is not libdevice ``expf`` and may differ in the last
place; the golden is the byte-for-byte oracle for the CUDA kernel only when it
runs on a CUDA device. Every other step is IEEE-exact on both.

Qwen4 strict-profile contract (checked against vLLM ``VLLM_TOPK_SOFTMAX_COMMIT``;
``topkGating`` is the same for packed rows at ``90d317c0`` of #71659):

* Logits are BF16 ``[T, 256]``. vLLM's gate is ``GateLinear(hidden, 256)`` with
  BF16 weights and ``out_dtype=None``, so every FP32-output GEMM tier is off and
  the logits are BF16 at every batch size; ``topk_softmax`` widens them per
  element. The trainer's router GEMM must therefore emit BF16 too. FP32 logits
  stay supported here for unit tests and the QW4-46 dtype ablation.
* ``norm_topk_prob`` is absent from the pinned ``config.json``; the config class
  default (``True`` in transformers 5.27) applies, so ``renormalize=True``.
* Routing is ``RenormalizeNaive`` (softmax, top-k, renormalize), computed by
  ``ops.topk_softmax`` when the experts are modular (SM90 CuTe-DSL, Triton) or
  the DeepGEMM MegaMoE block runs. On SM100 the default BF16 backend is
  FlashInfer TRT-LLM monolithic, which routes inside ``trtllm_bf16_moe`` and is
  not covered by this golden; the strict profile pins ``VLLM_BATCH_INVARIANT=1``
  (or ``--moe-backend triton``), which keeps ``topk_softmax``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

QWEN4_NUM_EXPERTS = 256
QWEN4_TOP_K = 8
QWEN4_ROUTER_LOGITS_DTYPE = torch.bfloat16
QWEN4_NORM_TOPK_PROB = True
QWEN4_ROUTED_SCALING_FACTOR = 1.0
# vLLM main, the commit the arithmetic and the routing path above were read at.
VLLM_TOPK_SOFTMAX_COMMIT = "5a7d9370292783505a50a55129d5b96f6ff933fc"
_WARP = 32
_LOAD_BYTES = 16


@dataclass(frozen=True)
class LaneLayout:
    """Which experts each lane of a token's row group owns, in slot order."""

    num_experts: int
    elts: int
    vecs: int
    lanes: int

    @property
    def vpt(self) -> int:
        return self.vecs * self.elts

    def experts(self) -> Tensor:
        """``int64 [lanes, vpt]``: expert id of every (lane, slot)."""
        lane = torch.arange(self.lanes).view(-1, 1, 1)
        j = torch.arange(self.vecs).view(1, -1, 1)
        i = torch.arange(self.elts).view(1, 1, -1)
        return (lane * self.elts + j * self.elts * self.lanes + i).reshape(self.lanes, self.vpt)


def lane_layout(num_experts: int, dtype: torch.dtype) -> LaneLayout:
    """vLLM's ``topkGating`` lane layout for ``num_experts`` logits of ``dtype``."""
    if dtype not in (torch.float32, torch.bfloat16):
        raise TypeError("router logits must be FP32 or BF16")
    itemsize = torch.empty((), dtype=dtype).element_size()
    elts = min(_LOAD_BYTES, itemsize * num_experts) // itemsize
    vecs = max(1, num_experts // (elts * _WARP))
    vpt = vecs * elts
    lanes = num_experts // vpt if vpt else 0
    if (
        num_experts <= 0
        or num_experts % vpt
        or lanes > _WARP
        or lanes & (lanes - 1)
        or num_experts != lanes * vpt
    ):
        raise ValueError(f"{num_experts} experts do not fit the power-of-two lane layout")
    return LaneLayout(num_experts, elts, vecs, lanes)


def _butterfly(v: Tensor, op) -> Tensor:
    """``v[:, l] <- op(v[:, l], v[:, l ^ mask])`` for masks ``lanes/2 .. 1``."""
    lanes = v.shape[1]
    lane = torch.arange(lanes, device=v.device)
    mask = lanes // 2
    while mask > 0:
        v = op(v, v[:, lane ^ mask])
        mask //= 2
    return v


def _check_logits(logits: Tensor) -> None:
    if logits.dim() != 2:
        raise ValueError("logits must be [T, E]")
    if logits.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError("router logits must be FP32 or BF16")


def check_qwen4_router_logits(logits: Tensor) -> None:
    """Raise unless ``logits`` are what the Qwen4 strict profile routes: BF16 ``[T, 256]``."""
    _check_logits(logits)
    if logits.shape[1] != QWEN4_NUM_EXPERTS:
        raise ValueError(f"Qwen4 router logits must have {QWEN4_NUM_EXPERTS} experts")
    if logits.dtype != QWEN4_ROUTER_LOGITS_DTYPE:
        raise TypeError("Qwen4 router logits must be BF16, as vLLM's gate emits them")


def route_softmax(logits: Tensor) -> Tensor:
    """FP32 softmax probabilities ``[T, E]`` in the fixed lane arithmetic above."""
    _check_logits(logits)
    layout = lane_layout(logits.shape[1], logits.dtype)
    experts = layout.experts().to(logits.device)
    x = logits.to(torch.float32)[:, experts]  # [T, lanes, vpt]

    lane_max = x[:, :, 0]
    for s in range(1, layout.vpt):
        lane_max = torch.fmax(lane_max, x[:, :, s])
    m = _butterfly(lane_max, torch.fmax)

    e = torch.exp(x - m[:, :, None])
    lane_sum = torch.zeros_like(m)
    for s in range(layout.vpt):
        lane_sum = lane_sum + e[:, :, s]
    total = _butterfly(lane_sum, torch.add)

    recip = torch.ones_like(total) / total
    p = e * recip[:, :, None]
    p = torch.where(torch.isfinite(p), p, torch.zeros_like(p))

    probs = torch.empty(logits.shape, dtype=torch.float32, device=logits.device)
    probs[:, experts.reshape(-1)] = p.reshape(p.shape[0], -1)
    return probs


def _select(probs: Tensor, top_k: int) -> Tensor:
    # Stable descending sort keeps equal probabilities in ascending expert order.
    return torch.sort(probs, dim=-1, descending=True, stable=True).indices[:, :top_k]


def _sum_slots(v: Tensor) -> Tensor:
    acc = torch.zeros_like(v[:, 0])
    for k in range(v.shape[1]):
        acc = acc + v[:, k]
    return acc


def _scale(selected: Tensor, renormalize: bool, routed_scaling_factor: float) -> Tensor:
    c = torch.full_like(selected[:, 0], routed_scaling_factor)
    if not renormalize:
        return c
    total = _sum_slots(selected)
    return c / torch.where(total > 0, total, torch.ones_like(total))


def route_topk(
    logits: Tensor,
    top_k: int = QWEN4_TOP_K,
    *,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    replay_ids: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Return ``(weights FP32 [T, top_k], ids int32 [T, top_k])``.

    ``replay_ids`` (int ``[T, top_k]``, selection order) replaces the top-k
    selection for R3 replay; the returned ids are then those ids.
    """
    if not 0 < top_k <= logits.shape[-1]:
        raise ValueError("top_k must be in [1, E]")
    probs = route_softmax(logits)
    if replay_ids is None:
        ids = _select(probs, top_k)
    else:
        ids = _check_replay_ids(replay_ids, logits, top_k)
    selected = probs.gather(1, ids)
    scale = _scale(selected, renormalize, routed_scaling_factor)
    return selected * scale[:, None], ids.to(torch.int32)


def _check_replay_ids(replay_ids: Tensor, logits: Tensor, top_k: int) -> Tensor:
    if replay_ids.shape != (logits.shape[0], top_k):
        raise ValueError(f"replay_ids must be [T, {top_k}]")
    if replay_ids.dtype.is_floating_point or replay_ids.dtype == torch.bool:
        raise TypeError("replay_ids must be an integer tensor")
    ids = replay_ids.to(device=logits.device, dtype=torch.long)
    if ids.numel() and (ids.min() < 0 or ids.max() >= logits.shape[1]):
        raise ValueError("replay_ids out of range")
    if (ids.sort(dim=1).values.diff(dim=1) == 0).any():
        raise ValueError("replay_ids repeat an expert within a token")
    return ids


def route_backward_logits(
    logits: Tensor,
    ids: Tensor,
    d_weights: Tensor,
    *,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
) -> Tensor:
    """``dL/dlogits`` FP32 ``[T, E]``; the softmax is recomputed from ``logits``."""
    probs = route_softmax(logits)
    idx = ids.long()
    selected = probs.gather(1, idx)
    d = d_weights.to(torch.float32)
    c = torch.full_like(selected[:, 0], routed_scaling_factor)
    if renormalize:
        # Softmax over the selected logits only: the unselected ones get exact zeros.
        out = selected * _scale(selected, True, routed_scaling_factor)[:, None]
        q = out / c[:, None]
        g = _sum_slots(d * q)
        dsel = out * (d - g[:, None])
        return torch.zeros_like(probs).scatter(1, idx, dsel)
    dw = c[:, None] * d
    h = _sum_slots(dw * selected)
    dp = torch.zeros_like(probs).scatter(1, idx, dw)
    return probs * (dp - h[:, None])


def route_backward_dx(
    logits: Tensor,
    ids: Tensor,
    d_weights: Tensor,
    gate_weight: Tensor,
    *,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
) -> Tensor:
    """``dL/dX`` BF16 ``[T, H]`` through the gate ``W`` ``[E, H]``.

    The router's own arithmetic ends at ``dlogit``; the gate dgrad is the
    deterministic BF16 GEMM (§5.1), evaluated with its leaf-tree gold.
    """
    from rl_engine.reference.gemm.det_gemm import DetGemmTreeReferenceOp

    dlogit = route_backward_logits(
        logits,
        ids,
        d_weights,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
    )
    return DetGemmTreeReferenceOp()(dlogit.to(torch.bfloat16), gate_weight.to(torch.bfloat16))
