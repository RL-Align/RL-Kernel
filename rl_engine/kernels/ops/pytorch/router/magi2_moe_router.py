# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""MAGI-2 Preview per-head sigmoid MoE router (golden reference).

Implements the router contract of RFC #1114 row 14 (``mh_moe_router``) for the
pinned SandAI revision ``073c84f2102ec3c9287623113a103c14402770ad``.

Official path (``inference/model/magi2_preview.py::CoreMultiHeadMoE._route`` and
``inference/flash_mh_moe/route.py``):

* ``scores = sigmoid(logits)`` (FP32).
* Selection uses ``scores + expert_bias`` where ``expert_bias`` is the effective
  EMA bias (``expert_bias_ema`` copied over ``expert_bias`` by the loader).
* The released tie order is not defined by ``torch.topk``. This contract fixes:
  higher key first; equal keys pick the smaller expert id; slots 0..5 follow that
  order. On inputs without ties this equals ``torch.topk`` with ``sorted=True``.
* Weights are the six **unbiased** selected scores, L1-normalized over the six
  slots (``eps = 1e-12``), then multiplied by ``route_scale = 4.9``.
* The stable route plan is the official ``flash_mh_moe_global_sort``: [H, S, 6]
  ids get ``head * num_experts + local_id`` and a stable sort by global expert
  keeps (head, token, slot) order within an expert. Each head is independent, so
  the global plan is the concatenation of per-head plans built by the shared
  ``build_plan`` (which also keeps the CUDA per-head kernel within its 1024
  expert limit).

Backward is the selected-weight gradient: given upstream ``d_weights`` it returns
``dL/dlogits`` with non-zero entries only at the selected experts. The bias and
the gate projection are frozen; gate projection belongs to the MoE layer row.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from rl_engine.kernels.ops.pytorch.moe.route_plan import build_plan

TOP_K = 6
DEFAULT_ROUTE_SCALE = 4.9
DEFAULT_NORM_EPS = 1e-12


def sigmoid_fixed(x: Tensor) -> Tensor:
    """FP32 sigmoid in PyTorch's ``1 / (1 + exp(-x))`` form.

    Matches ``torch.sigmoid`` bit for bit on CUDA for both positive and negative
    inputs. Non-finite values must stay out of the contract (RFC #1114 numeric
    rule 6 fails non-finite evidence).
    """
    if x.dtype != torch.float32:
        raise TypeError(f"sigmoid_fixed expects float32, got {x.dtype}")
    one = torch.ones_like(x)
    return one / (one + torch.exp(-x))


def _sum_slots(v: Tensor) -> Tensor:
    # Matches PyTorch's CUDA F.normalize reduction order for the six slots.
    return ((v[..., 0] + v[..., 4]) + v[..., 2]) + ((v[..., 1] + v[..., 5]) + v[..., 3])


def _validate_logits_bias(
    logits: Tensor,
    bias: Tensor,
    *,
    top_k: int = TOP_K,
    route_scale: float = DEFAULT_ROUTE_SCALE,
    norm_eps: float = DEFAULT_NORM_EPS,
) -> tuple[int, int, int]:
    if not isinstance(logits, Tensor) or not isinstance(bias, Tensor):
        raise TypeError("logits and bias must be torch.Tensor")
    if logits.dtype != torch.float32:
        raise TypeError(f"logits must be float32, got {logits.dtype}")
    if logits.dim() != 3:
        raise TypeError(f"logits must be [H, S, E], got shape {tuple(logits.shape)}")
    heads, seq_len, experts = logits.shape
    if bias.dtype != torch.float32:
        raise TypeError(f"bias must be float32, got {bias.dtype}")
    if bias.shape != (heads, experts):
        raise ValueError(f"bias must have shape ({heads}, {experts}), got {tuple(bias.shape)}")
    if bias.device != logits.device:
        raise ValueError(f"bias device {bias.device} does not match logits device {logits.device}")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k != TOP_K:
        raise ValueError(f"top_k must be {TOP_K}, got {top_k!r}")
    if experts < TOP_K:
        raise ValueError(f"num_experts ({experts}) must be at least top_k ({TOP_K})")
    if (
        isinstance(route_scale, bool)
        or not isinstance(route_scale, (int, float))
        or not math.isfinite(float(route_scale))
    ):
        raise ValueError(f"route_scale must be a finite number, got {route_scale!r}")
    if (
        isinstance(norm_eps, bool)
        or not isinstance(norm_eps, (int, float))
        or not math.isfinite(float(norm_eps))
        or float(norm_eps) <= 0.0
    ):
        raise ValueError(f"norm_eps must be finite and positive, got {norm_eps!r}")
    return heads, seq_len, experts


def validate_route_ids(ids: Tensor, num_experts: int) -> None:
    """Validate trusted route ids values and per-row uniqueness.

    ``ids`` must be an ``[H, S, 6]`` integer tensor whose six entries in each
    ``(head, token)`` row are distinct and lie in ``[0, num_experts)``.
    """
    if not isinstance(ids, Tensor) or ids.dtype not in (torch.int16, torch.int32, torch.int64):
        raise TypeError("ids must be an integer tensor")
    if ids.dim() != 3 or ids.shape[-1] != TOP_K:
        raise ValueError(f"ids must be [H, S, {TOP_K}]")
    if isinstance(num_experts, bool) or not isinstance(num_experts, int) or num_experts < TOP_K:
        raise ValueError(f"num_experts must be an integer >= {TOP_K}")
    if ids.numel() == 0:
        return
    if bool((ids < 0).any()) or bool((ids >= num_experts).any()):
        raise ValueError(f"ids must be in [0, {num_experts})")
    ordered = torch.sort(ids, dim=-1).values
    if bool((ordered[..., 1:] == ordered[..., :-1]).any()):
        raise ValueError("ids must be unique within each row")


def route_ids_to_int32(ids: Tensor, num_experts: int) -> Tensor:
    """Return contiguous int32 ids; validate before narrowing non-int32 ids.

    Contiguous int32 ids are returned unchanged without a host sync. Other
    integer dtypes are validated in their source width before narrowing so
    out-of-range or duplicate values cannot silently truncate.
    """
    if not isinstance(ids, Tensor) or ids.dtype not in (torch.int16, torch.int32, torch.int64):
        raise TypeError("ids must be an integer tensor")
    if ids.dtype == torch.int32:
        return ids.contiguous()
    validate_route_ids(ids, num_experts)
    return ids.to(torch.int32).contiguous()


def route_topk(
    logits: Tensor,
    bias: Tensor,
    *,
    top_k: int = TOP_K,
    route_scale: float = DEFAULT_ROUTE_SCALE,
    route_norm: bool = True,
    norm_eps: float = DEFAULT_NORM_EPS,
) -> tuple[Tensor, Tensor]:
    """Return ``(weights FP32 [H, S, 6], ids int32 [H, S, 6])``.

    ``bias`` is the effective per-head correction bias ``[H, E]`` (the released
    loader copies ``expert_bias_ema`` over ``expert_bias`` before inference).
    """
    _validate_logits_bias(
        logits,
        bias,
        top_k=top_k,
        route_scale=route_scale,
        norm_eps=norm_eps,
    )
    if not isinstance(route_norm, bool):
        raise TypeError("route_norm must be a bool")
    scores = sigmoid_fixed(logits)
    keys = scores + bias[:, None, :]
    # Stable descending sort keeps equal keys in ascending expert-id order.
    ids = torch.sort(keys, dim=-1, descending=True, stable=True).indices[..., :TOP_K]
    selected = scores.gather(-1, ids)
    if route_norm:
        total = _sum_slots(selected)
        denom = torch.clamp_min(total, norm_eps)
        probs = selected / denom.unsqueeze(-1)
    else:
        probs = selected
    weights = probs * float(route_scale)
    return weights.contiguous(), ids.to(torch.int32).contiguous()


def route_backward_logits(
    logits: Tensor,
    ids: Tensor,
    d_weights: Tensor,
    *,
    route_scale: float = DEFAULT_ROUTE_SCALE,
    route_norm: bool = True,
    norm_eps: float = DEFAULT_NORM_EPS,
    validate_ids: bool = True,
) -> Tensor:
    """Return ``dL/dlogits`` FP32 ``[H, S, E]`` from ``dL/dweights`` ``[H, S, 6]``.

    ``ids`` is an ``[H, S, 6]`` integer tensor produced by ``route_topk``; each
    row's six values must be distinct and in ``[0, num_experts)``. ``ids`` are
    held fixed (top-k selection carries no gradient). The derivative includes
    the L1 normalization coupling between the six selected scores, the
    ``route_scale`` factor, and ``clamp_min(total, norm_eps)`` (including the
    ``total <= norm_eps`` branch).

    ``validate_ids=True`` checks the ``ids`` value/uniqueness contract before
    use. ``validate_ids=False`` is a fast path only for ``ids`` produced by the
    same forward pass.
    """
    if not isinstance(logits, Tensor) or logits.dtype != torch.float32 or logits.dim() != 3:
        raise TypeError("logits must be float32 [H, S, E]")
    heads, seq_len, experts = logits.shape
    if not isinstance(ids, Tensor) or ids.dtype not in (torch.int16, torch.int32, torch.int64):
        raise TypeError("ids must be an integer tensor")
    if ids.shape != (heads, seq_len, TOP_K):
        raise ValueError(
            f"ids must have shape ({heads}, {seq_len}, {TOP_K}), got {tuple(ids.shape)}"
        )
    if ids.device != logits.device:
        raise ValueError("ids and logits must be on the same device")
    if not isinstance(d_weights, Tensor) or d_weights.dtype != torch.float32:
        raise TypeError("d_weights must be a float32 tensor")
    if d_weights.shape != (heads, seq_len, TOP_K):
        raise ValueError(
            f"d_weights must have shape ({heads}, {seq_len}, {TOP_K}), "
            f"got {tuple(d_weights.shape)}"
        )
    if d_weights.device != logits.device:
        raise ValueError("d_weights and logits must be on the same device")
    if not isinstance(route_norm, bool):
        raise TypeError("route_norm must be a bool")
    if (
        isinstance(route_scale, bool)
        or not isinstance(route_scale, (int, float))
        or not math.isfinite(float(route_scale))
    ):
        raise ValueError(f"route_scale must be a finite number, got {route_scale!r}")
    if (
        isinstance(norm_eps, bool)
        or not isinstance(norm_eps, (int, float))
        or not math.isfinite(float(norm_eps))
        or float(norm_eps) <= 0.0
    ):
        raise ValueError(f"norm_eps must be finite and positive, got {norm_eps!r}")
    if not isinstance(validate_ids, bool):
        raise TypeError("validate_ids must be a bool")
    if validate_ids:
        validate_route_ids(ids, experts)

    idx = ids.long()
    selected_logits = logits.gather(-1, idx)
    s = sigmoid_fixed(selected_logits)
    d_out = d_weights * float(route_scale)
    if route_norm:
        total = _sum_slots(s)
        denom = torch.clamp_min(total, norm_eps)
        probs = s / denom.unsqueeze(-1)
        dot = _sum_slots(d_out * probs)
        active = total >= norm_eps
        dv = torch.where(
            active.unsqueeze(-1),
            (d_out - dot.unsqueeze(-1)) / denom.unsqueeze(-1),
            d_out / denom.unsqueeze(-1),
        )
    else:
        dv = d_out
    ds = s * (1.0 - s)
    dz = dv * ds
    d_logits = torch.zeros_like(logits)
    d_logits.scatter_(-1, idx, dz)
    return d_logits


@dataclass
class Magi2RoutePlan:
    """Stable global route plan matching official ``flash_mh_moe_global_sort``."""

    gather_ids: Tensor  # int32 [P], source token id s in [0, S)
    probs_sorted: Tensor  # float32 [P], route weights in plan order
    expert_offsets: Tensor  # int64 [H * E + 1], CSR offsets over global experts
    perm: Tensor  # int64 [P], flat (head * S * K + token * K + slot) of each row
    inv: Tensor  # int64 [P], row of each flat pair
    num_heads: int
    seq_len: int
    num_experts: int
    top_k: int = TOP_K

    @property
    def rows(self) -> int:
        return self.num_heads * self.seq_len * self.top_k


def build_route_plan(ids: Tensor, weights: Tensor, num_experts: int) -> Magi2RoutePlan:
    """Build the stable global plan from ``ids``/``weights`` ``[H, S, 6]``.

    ``ids`` is an ``[H, S, 6]`` integer tensor produced by ``route_topk``; each
    row's six values must be distinct and in ``[0, num_experts)``.

    The global expert id is ``head * num_experts + local_id``. Global order is
    therefore the per-head order concatenated in head order; each head's plan
    reuses the shared ``build_plan`` stable sort.
    """
    if not isinstance(ids, Tensor) or ids.dtype not in (torch.int16, torch.int32, torch.int64):
        raise TypeError("ids must be an integer tensor")
    if not isinstance(weights, Tensor) or weights.dtype != torch.float32:
        raise TypeError("weights must be a float32 tensor")
    if ids.dim() != 3 or ids.shape[-1] != TOP_K:
        raise TypeError(f"ids must be [H, S, {TOP_K}], got shape {tuple(ids.shape)}")
    heads, seq_len, _ = ids.shape
    if weights.shape != (heads, seq_len, TOP_K):
        raise ValueError(
            f"weights must have shape ({heads}, {seq_len}, {TOP_K}), " f"got {tuple(weights.shape)}"
        )
    if weights.device != ids.device:
        raise ValueError("weights and ids must be on the same device")
    if isinstance(num_experts, bool) or not isinstance(num_experts, int) or num_experts < TOP_K:
        raise ValueError(f"num_experts must be an integer >= {TOP_K}, got {num_experts!r}")

    device = ids.device
    flat = weights.reshape(-1)
    perm_parts: list[Tensor] = []
    gather_parts: list[Tensor] = []
    offset_parts: list[Tensor] = []
    row_pairs = seq_len * TOP_K
    for h in range(heads):
        plan_h = build_plan(ids[h], num_experts)
        base = h * row_pairs
        perm_parts.append(plan_h.perm + base)
        gather_parts.append(plan_h.token.to(torch.int32))
        offset_parts.append(plan_h.expert_offsets[:num_experts].to(torch.int64) + base)
    perm = torch.cat(perm_parts) if perm_parts else torch.empty(0, dtype=torch.int64, device=device)
    gather_ids = (
        torch.cat(gather_parts)
        if gather_parts
        else torch.empty(0, dtype=torch.int32, device=device)
    )
    probs_sorted = (
        flat.index_select(0, perm)
        if perm.numel()
        else torch.empty(0, dtype=torch.float32, device=device)
    )
    total_rows = heads * row_pairs
    sentinel = torch.tensor([total_rows], dtype=torch.int64, device=device)
    offsets = torch.cat([*offset_parts, sentinel])
    inv = torch.empty(perm.numel(), dtype=torch.int64, device=device)
    if perm.numel():
        inv[perm] = torch.arange(perm.numel(), dtype=torch.int64, device=device)
    return Magi2RoutePlan(
        gather_ids=gather_ids.contiguous(),
        probs_sorted=probs_sorted.contiguous(),
        expert_offsets=offsets.contiguous(),
        perm=perm.contiguous(),
        inv=inv.contiguous(),
        num_heads=heads,
        seq_len=seq_len,
        num_experts=num_experts,
    )
