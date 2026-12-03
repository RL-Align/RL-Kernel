# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Batch-invariant DSv4.1 MoE block on ROCm (Triton), forward and backward, EP 1 or EP > 1.

A port of the CUDA release's ``Dsv4MoE`` (``rl_engine/models/deepseek_v4/moe.py`` and
``rl_engine/models/deepseek_v41/moe.py`` on ``main``) with every kernel replaced by its
Triton counterpart and the wiring unchanged::

    router  ->  route plan  ->  dispatch [-> all-to-all]  ->  routed experts
            [-> all-to-all back]  ->  combine (slot order) + shared expert + residual

* Router: :class:`Dsv41Router`, gate logits on the batch-invariant Triton GEMM (FP32 out),
  ``rl_engine.backends.rocm.moe.dsv41_router`` (sqrt-softplus, top-6 by ``s + bias`` with
  ties to the smallest id, weights ``* 1.5 / sum``), byte-equal to the golden.
* Plan / combine: ``rl_engine.backends.rocm.moe.dsv41_route_plan`` (pairs sorted by
  (expert, token, slot); combine in slot order), byte-equal to the golden.
* Routed experts: ``TritonRoutedMoeMlp`` (MXFP8 activations x MXFP4 frozen weights,
  clamp-SwiGLU, ``* p_s`` once). Each row's bytes depend only on that row and its expert.
* Shared expert: :class:`Bf16SharedExpert` (the release's MXFP8 weights dequantized exactly
  to BF16, activations rounded to MXFP8, vLLM's clamped SwiGLU; D12 of the CUDA release).

Activations are MXFP8-quantized once per token; the codes / scales are gathered per row
(the quantization is row-local, so this equals quantizing the rows) and are what travels
between ranks.

Expert parallelism (``ep_group`` of size R): rank r owns experts ``[r * E / R, (r + 1) *
E / R)`` and its own tokens; the global token id is rank-major. A rank's rows leave
already sorted by (expert, token, slot); the receiver stable-sorts what arrives
(source-rank major) by local expert, which gives (expert, global token, slot), the EP = 1
order. Results go back along the reverse splits, so the sender gets them in its own plan
order and combines exactly as with EP = 1. Every rank joins every collective, with or
without tokens. Hence the block output does not depend on R. The collectives are RCCL
``all_to_all_single`` (pure byte movement); the split sizes are read on the host (one sync
per forward). The static exchange (``ep_static_tokens``, forward only: the rollout's decode
steps) has no host sync and fixed shapes, so it captures in a graph.

Backward (``_MoEBlockFn``; expert, shared-expert and gate weights frozen): the output
gradient goes to every row of its token, the routed experts run the Triton backward
(``z`` recomputed) on the ranks that own them, along the forward's splits; ``dx`` is the
slot-ordered fan-in plus the shared expert's ``dx``, plus the router's ``dx`` from
``dL/dweights``, summed in FP32 and cast once. With LoRA (``lora``, profile
``dsv41-triton-lora-v1``) the adapters get their gradients, the routed ones summed over the
EP group.

DSv4.1 has no hash-routed layers (the router still accepts ``tid2eid``) and, like the CUDA
release, no image-token routing bias by default (vision is opt-in: ``load_moe(vision=True)``
loads ``gate.bias_vl`` and image-id tokens route by it, as in the official code).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor

from rl_engine.backends.rocm.gemm.dsv41_bf16_linear import Bf16Linear
from rl_engine.backends.rocm.moe.dsv41_mxfp8_act_quant import (
    mxfp8_act_quant_forward,
    mxfp8_act_quant_fwd_triton,
)
from rl_engine.backends.rocm.moe.dsv41_route_plan import (
    build_plan_triton,
    combine_triton,
    dispatch_backward_triton,
)
from rl_engine.backends.rocm.moe.dsv41_routed_mlp import PROFILE as ROUTED_PROFILE
from rl_engine.backends.rocm.moe.dsv41_routed_mlp import routed_backend
from rl_engine.backends.rocm.moe.dsv41_router import (
    gate_logits,
    route_backward_dx_triton,
    route_topk_triton,
)
from rl_engine.backends.rocm.moe.dsv41_swiglu import (
    silu_and_mul_clamp_backward_triton,
    silu_and_mul_clamp_triton,
)
from rl_engine.moe.contract import ExpertBatch
from rl_engine.moe.mx_format import MXTensor
from rl_engine.reference.moe.dsv41_route_plan import RoutePlan, weights_backward

SWIGLU_LIMIT = 10.0
PROFILE = "dsv41-rocm-moe-v1"


# --------------------------------------------------------------------------- router
class _RouterFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate_weight, bias, input_ids, tid2eid, scale, bias_vl=None, image_id=None):
        logits = gate_logits(x, gate_weight)
        weights, ids = route_topk_triton(
            logits,
            bias,
            scale,
            input_ids=input_ids,
            tid2eid=tid2eid,
            bias_vl=bias_vl,
            image_token_id=image_id,
        )
        ctx.save_for_backward(logits, ids, gate_weight)
        ctx.scale = scale
        ctx.x_dtype = x.dtype
        ctx.mark_non_differentiable(ids)
        return weights, ids

    @staticmethod
    def backward(ctx, d_weights, _d_ids):
        logits, ids, gate_weight = ctx.saved_tensors
        dx = None
        if ctx.needs_input_grad[0]:
            if d_weights is None:
                d_weights = torch.zeros_like(ids, dtype=torch.float32)
            dx = route_backward_dx_triton(
                logits, ids, d_weights, gate_weight, ctx.scale, out_dtype=ctx.x_dtype
            )
        return dx, None, None, None, None, None, None, None


@dataclass
class Dsv41Router:
    """One layer's router. ``tid2eid`` set means a hash layer (``input_ids`` required)."""

    gate_weight: Tensor  # BF16 [E, H], frozen
    bias: Tensor | None = None  # FP32 [E], scored layers
    tid2eid: Tensor | None = None  # int32/int64 [vocab, 6], hash layers
    routed_scaling_factor: float = 1.5
    # Vision (opt-in): tokens whose raw id is ``image_token_id`` pick experts by ``bias_vl``
    # (FP32 [E]) instead of ``bias``; the weights stay unbiased. Both None = text-only.
    bias_vl: Tensor | None = None
    image_token_id: int | None = None

    @property
    def vision(self) -> bool:
        return self.bias_vl is not None and self.image_token_id is not None and self.tid2eid is None

    def __call__(self, x: Tensor, input_ids: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """``(weights FP32 [T, 6], ids int32 [T, 6])``; differentiable in ``x``."""
        if self.tid2eid is not None and input_ids is None:
            raise ValueError("hash routing requires input_ids")
        if self.tid2eid is None and self.bias is None:
            raise ValueError("a scored router needs e_score_correction_bias")
        vl = self.vision and input_ids is not None
        return _RouterFunction.apply(
            x,
            self.gate_weight,
            self.bias,
            input_ids if (self.tid2eid is not None or vl) else None,
            self.tid2eid,
            float(self.routed_scaling_factor),
            self.bias_vl if vl else None,
            self.image_token_id if vl else None,
        )


# --------------------------------------------------------------------------- shared expert
class Bf16SharedExpert:
    """``fc2(clamp_swiglu(fc1(x)))`` on BF16 GEMMs (the checkpoint's MXFP8 weights
    dequantized, activations rounded to MXFP8). ``fc1`` = ``[w1 (gate); w3 (up)]``
    ``[2F, H]``, ``fc2`` ``[H, F]``."""

    backward = "bf16"

    def __init__(self, fc1: Bf16Linear, fc2: Bf16Linear, swiglu_limit: float = SWIGLU_LIMIT):
        if fc1.out_features != 2 * fc2.in_features or fc1.in_features != fc2.out_features:
            raise ValueError("shared expert fc1 [2F, H] and fc2 [H, F] do not match")
        self.fc1, self.fc2 = fc1, fc2
        self.swiglu_limit = float(swiglu_limit)

    @classmethod
    def from_mxfp8(cls, w1, w3, w2, swiglu_limit: float = SWIGLU_LIMIT) -> "Bf16SharedExpert":
        """Checkpoint ``(E4M3 weight, E8M0 scale)`` pairs of ``w1`` / ``w3`` / ``w2``."""
        from rl_engine.backends.rocm.gemm.dsv41_bf16_linear import mxfp8_dequant

        fc1 = torch.cat([mxfp8_dequant(*w1), mxfp8_dequant(*w3)]).contiguous()
        return cls(Bf16Linear(fc1, True), Bf16Linear(mxfp8_dequant(*w2), True), swiglu_limit)

    def forward(self, x: Tensor, _weights: Any = None) -> tuple[Tensor, dict]:
        z = self.fc1(x.contiguous())
        if not z.shape[0]:
            empty = torch.empty(0, self.fc2.out_features, device=x.device, dtype=torch.bfloat16)
            return empty, {"z": z}
        h = silu_and_mul_clamp_triton(z, self.swiglu_limit)
        return self.fc2(h), {"z": z}

    def backward_dx(self, dy: Tensor, saved: dict) -> Tensor:
        dy = dy.to(torch.bfloat16).contiguous()
        if not dy.shape[0]:
            return torch.empty(0, self.fc1.in_features, device=dy.device, dtype=torch.float32)
        dh = self.fc2.backward_dx(dy)
        dz = silu_and_mul_clamp_backward_triton(dh, saved["z"], self.swiglu_limit)
        return self.fc1.backward_dx(dz).float()


# --------------------------------------------------------------------------- EP exchange
@dataclass
class _Rows:
    """Dispatched rows in expert order: MXFP8 codes / scales, route weights, offsets."""

    codes: Tensor  # uint8 [Q, H]
    scales: Tensor  # uint8 [Q, H / 32]
    p_s: Tensor  # FP32 [Q]
    offsets: Tensor  # int32 [E_local + 1]


@dataclass
class _Exchange:
    """What the return all-to-all needs from the dispatch one."""

    local_perm: Tensor  # int64 [Q]: row q of the expert-ordered batch is arrival row local_perm[q]
    send_splits: list[int] | None  # None: the static exchange
    recv_splits: list[int] | None
    slot: Tensor | None = None  # static: send-buffer row of each plan row, int64 [rows]
    capacity: int = 0  # static: rows per (source, destination) pair


def _all_to_all(src: Tensor, out_rows: int, out_splits, in_splits, group) -> Tensor:
    out = torch.empty((out_rows, *src.shape[1:]), dtype=src.dtype, device=src.device)
    dist.all_to_all_single(
        out,
        src.contiguous(),
        output_split_sizes=out_splits,
        input_split_sizes=in_splits,
        group=group,
    )
    return out


def _static_all_to_all(t: Tensor, slot: Tensor, rows: int, group) -> Tensor:
    """Place ``t``'s rows at ``slot`` of a zeroed ``[rows, ...]`` buffer; equal-split exchange."""
    buf = t.new_zeros((rows, *t.shape[1:]))
    buf.index_copy_(0, slot, t)
    out = torch.empty_like(buf)
    dist.all_to_all_single(out, buf, group=group)
    return out


def ep_dispatch_static(
    rows: _Rows, plan: RoutePlan, group, capacity: int
) -> tuple[_Rows, _Exchange]:
    """:func:`ep_dispatch` without a host sync: ``capacity`` rows per (source, destination)
    pair, every rank the same. Returns ``world x capacity`` rows in expert order, the valid
    ones first (``offsets[-1]`` of them), then padding."""
    world = dist.get_world_size(group)
    experts = plan.num_experts
    if experts % world:
        raise ValueError(f"{experts} experts do not split over {world} ranks")
    local = experts // world
    q = rows.codes.shape[0]
    if q > capacity:
        raise ValueError(f"{q} rows exceed the static exchange's {capacity} per rank")
    dev = rows.codes.device
    offs = rows.offsets.long()
    i = torch.arange(q, device=dev)
    expert = torch.searchsorted(offs[1:], i, right=True)
    dest = torch.div(expert, local, rounding_mode="floor")
    first = offs[torch.arange(world, device=dev) * local]  # first row for each destination
    slot = dest * capacity + (i - first[dest])
    total = world * capacity
    send_counts = (rows.offsets[1:] - rows.offsets[:-1]).contiguous()  # int32 [E]
    recv_counts = torch.empty_like(send_counts)  # [R * E_local]: source-major
    dist.all_to_all_single(recv_counts, send_counts, group=group)
    codes = _static_all_to_all(rows.codes, slot, total, group)
    scales = _static_all_to_all(rows.scales, slot, total, group)
    p_s = _static_all_to_all(rows.p_s, slot, total, group)

    # Arrival row (s, j): source s's j-th row, of local expert e (its rows are expert-sorted).
    rc = recv_counts.view(world, local).long()
    upto = rc.cumsum(1)
    j = torch.arange(capacity, device=dev).expand(world, capacity).contiguous()
    e = torch.searchsorted(upto, j, right=True)
    valid = (e < local).flatten()
    e = e.clamp(max=local - 1)
    offsets = torch.zeros(local + 1, dtype=torch.int64, device=dev)
    offsets[1:] = rc.sum(0).cumsum(0)
    # Expert e's rows, source-major: offsets[e] + rows of e from lower sources + rank in s.
    base = offsets[:-1].unsqueeze(0) + (rc.cumsum(0) - rc)
    at = base.gather(1, e) + (j - (upto - rc).gather(1, e))
    pad = offsets[-1] + (~valid).long().cumsum(0) - 1
    target = torch.where(valid, at.flatten(), pad)
    local_perm = torch.empty(total, dtype=torch.int64, device=dev)
    local_perm.index_copy_(0, target, torch.arange(total, device=dev))
    out = _Rows(codes[local_perm], scales[local_perm], p_s[local_perm], offsets.to(torch.int32))
    return out, _Exchange(local_perm, None, None, slot, capacity)


def ep_dispatch(rows: _Rows, plan: RoutePlan, group) -> tuple[_Rows, _Exchange]:
    """Send each rank the rows of its experts; return them in (expert, global token, slot)."""
    world = dist.get_world_size(group)
    experts = plan.num_experts
    if experts % world:
        raise ValueError(f"{experts} experts do not split over {world} ranks")
    local = experts // world
    send_counts = (rows.offsets[1:] - rows.offsets[:-1]).contiguous()  # int32 [E]
    recv_counts = torch.empty_like(send_counts)  # [R * E_local]: source-major
    dist.all_to_all_single(recv_counts, send_counts, group=group)
    host = torch.stack([send_counts, recv_counts]).cpu()  # the one host sync
    send_splits = host[0].view(world, local).sum(1).tolist()
    recv_splits = host[1].view(world, local).sum(1).tolist()
    total = sum(recv_splits)

    codes = _all_to_all(rows.codes, total, recv_splits, send_splits, group)
    scales = _all_to_all(rows.scales, total, recv_splits, send_splits, group)
    p_s = _all_to_all(rows.p_s, total, recv_splits, send_splits, group)

    expert_of_arrival = torch.repeat_interleave(
        torch.arange(local, device=codes.device).repeat(world),
        recv_counts.to(torch.int64),
        output_size=total,
    )
    sorted_e, local_perm = torch.sort(expert_of_arrival, stable=True)
    bounds = torch.arange(local + 1, device=codes.device)
    offsets = torch.searchsorted(sorted_e, bounds).to(torch.int32)
    out = _Rows(codes[local_perm], scales[local_perm], p_s[local_perm], offsets)
    return out, _Exchange(local_perm, send_splits, recv_splits)


def ep_send(t: Tensor, ex: _Exchange, group) -> Tensor:
    """Send an extra per-row tensor (plan order) along the dispatch splits; the receiver
    gets it in its expert order, like the dispatched rows."""
    if ex.slot is not None:
        total = ex.local_perm.shape[0]
        return _static_all_to_all(t, ex.slot, total, group)[ex.local_perm]
    assert ex.recv_splits is not None and ex.send_splits is not None
    arrival = _all_to_all(t, sum(ex.recv_splits), ex.recv_splits, ex.send_splits, group)
    return arrival[ex.local_perm]


def ep_return(y_local: Tensor, ex: _Exchange, group) -> Tensor:
    """Send expert outputs back; the sender receives them in its own plan order."""
    arrival = torch.empty_like(y_local)
    arrival[ex.local_perm] = y_local
    if ex.slot is not None:
        back = torch.empty_like(arrival)
        dist.all_to_all_single(back, arrival, group=group)
        return back[ex.slot]
    assert ex.recv_splits is not None and ex.send_splits is not None
    return _all_to_all(arrival, sum(ex.send_splits), ex.send_splits, ex.recv_splits, group)


# --------------------------------------------------------------------------- the block
@dataclass
class Dsv41MoE:
    router: Dsv41Router  # full gate: [E, H]
    w1: MXTensor  # e2m1 [E_local, 2F, H] (gate rows then up rows), frozen
    w2: MXTensor  # e2m1 [E_local, H, F], frozen
    # Shared expert (``forward(x, None) -> (y, saved)``, ``backward_dx``, ``swiglu_limit``,
    # ``fc1`` / ``fc2`` for the LoRA path); None = no shared expert.
    shared_provider: Any = None
    ep_group: Any = None  # torch.distributed process group; None = EP 1
    # MXFP8 quant fail-closed check: True reads the flag back (one host sync per call);
    # "defer" ORs it into ``nonfinite`` on the device (graph capturable; the caller checks
    # it, :meth:`raise_if_nonfinite`); False skips it.
    check_finite: bool | str = True
    nonfinite: Tensor | None = None  # int32 [1], with check_finite == "defer"
    lora: Any = None  # MoeLora (lora_rocm.py): routed fc1 / fc2 and shared-expert adapters
    # Forward-only static EP exchange (module docstring): the most tokens any rank of the
    # EP group has in this forward, the same on every rank; None = the dynamic exchange.
    ep_static_tokens: int | None = None
    # Diagnostics: the last forward's ``(ids, weights)``, detached (for traces).
    last_route: tuple[Tensor, Tensor] | None = field(default=None, repr=False)
    _routed: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self._routed = routed_backend()
        world = 1 if self.ep_group is None else dist.get_world_size(self.ep_group)
        if int(self.w1.shape[0]) * world != self.num_experts:
            raise ValueError(
                f"w1 holds {self.w1.shape[0]} experts; expected {self.num_experts} / {world}"
            )
        if self.check_finite not in (True, False, "defer"):
            raise ValueError(
                f"check_finite must be True, False or 'defer', not {self.check_finite!r}"
            )

    @property
    def num_experts(self) -> int:
        return int(self.router.gate_weight.shape[0])

    @property
    def _shared(self) -> Any:
        return self.shared_provider

    def raise_if_nonfinite(self) -> None:
        """With ``check_finite="defer"``: one host read of the accumulated flag."""
        if self.nonfinite is not None and int(self.nonfinite.item()):
            raise ValueError("non-finite MoE input (deferred MXFP8 check); fail-closed")

    def _expert_batch(self, rows: _Rows, hidden: int) -> tuple[ExpertBatch, MXTensor]:
        q = rows.codes.shape[0]
        x_q = MXTensor(rows.codes, rows.scales, "e4m3", (q, hidden))
        # The provider reads only x_q; ``x`` carries the shape for its checks (no storage).
        shape_only = torch.zeros(1, 1, dtype=torch.bfloat16, device=rows.codes.device)
        batch = ExpertBatch(
            x=shape_only.expand(q, hidden),
            expert_offsets=rows.offsets,
            p_s=rows.p_s,
            w1=self.w1,
            w2=self.w2,
            lora=None,
            output_slot=torch.zeros(1, dtype=torch.int32, device=rows.codes.device).expand(q),
            numeric_profile=ROUTED_PROFILE,
        )
        return batch, x_q

    def _expert_forward(self, rows: _Rows, hidden: int) -> Tensor:
        if rows.codes.shape[0] == 0:
            return torch.empty(0, hidden, dtype=torch.bfloat16, device=rows.codes.device)
        batch, x_q = self._expert_batch(rows, hidden)
        return self._routed.forward(batch, x_q)

    def _expert_backward(self, rows: _Rows, dy: Tensor, hidden: int) -> tuple[Tensor, Tensor]:
        if rows.codes.shape[0] == 0:
            dev = rows.codes.device
            return torch.empty(0, hidden, device=dev), torch.empty(0, device=dev)
        batch, x_q = self._expert_batch(rows, hidden)
        return self._routed.backward(batch, x_q, dy)

    def _quantize(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """MXFP8 codes / scales of the block input, with the configured finite check."""
        if self.check_finite == "defer":
            codes, scales, flag = mxfp8_act_quant_forward(x.contiguous(), True)
            if self.nonfinite is None or self.nonfinite.device != x.device:
                self.nonfinite = torch.zeros(1, dtype=torch.int32, device=x.device)
            self.nonfinite.bitwise_or_(flag)
            return codes, scales
        x_q = mxfp8_act_quant_fwd_triton(x, check_finite=bool(self.check_finite))
        return x_q.codes, x_q.scales

    def routed_rows(self, x: Tensor, weights: Tensor, plan: RoutePlan) -> tuple[Tensor, tuple]:
        """Weighted expert outputs BF16 ``[T * 6, H]`` in this rank's plan order, plus the
        state :meth:`routed_backward` needs."""
        t, hidden = x.shape
        if t:
            codes, scales = self._quantize(x)
        else:
            codes = torch.empty(0, hidden, dtype=torch.uint8, device=x.device)
            scales = torch.empty(0, hidden // 32, dtype=torch.uint8, device=x.device)
        token = plan.token
        rows = _Rows(
            codes.index_select(0, token),
            scales.index_select(0, token),
            weights.reshape(-1).to(torch.float32).index_select(0, plan.perm),
            plan.expert_offsets,
        )
        if self._routed_lora():
            return self._routed_lora_forward(x, rows, plan, hidden, weights.shape[1])
        if self.ep_group is None:
            return self._expert_forward(rows, hidden), (rows, None)
        local, ex = self._dispatch(rows, plan, weights.shape[1])
        return ep_return(self._expert_forward(local, hidden), ex, self.ep_group), (local, ex)

    def _dispatch(self, rows: _Rows, plan: RoutePlan, top_k: int) -> tuple[_Rows, _Exchange]:
        if self.ep_static_tokens is None:
            return ep_dispatch(rows, plan, self.ep_group)
        return ep_dispatch_static(rows, plan, self.ep_group, self.ep_static_tokens * top_k)

    def routed_backward(self, dy_rows: Tensor, state: tuple) -> tuple[Tensor, Tensor]:
        """``(dx_rows FP32 [T * 6, H], dp_s FP32 [T * 6])`` in plan order from ``dy_rows``
        (BF16, plan order); with EP the rows travel along the forward's splits."""
        if len(state) == 3:
            raise RuntimeError("routed-expert LoRA state: use routed_lora_backward")
        rows, ex = state
        hidden = dy_rows.shape[1]
        if ex is None:
            return self._expert_backward(rows, dy_rows, hidden)
        if ex.slot is not None:
            raise NotImplementedError("the static EP exchange is forward only")
        assert ex.recv_splits is not None and ex.send_splits is not None
        arrival = _all_to_all(
            dy_rows, sum(ex.recv_splits), ex.recv_splits, ex.send_splits, self.ep_group
        )
        dx_l, dps_l = self._expert_backward(rows, arrival[ex.local_perm], hidden)
        return ep_return(dx_l, ex, self.ep_group), ep_return(dps_l, ex, self.ep_group)

    # LoRA (lora_rocm.py) --------------------------------------------------------
    def _routed_lora(self) -> bool:
        return self.lora is not None and (self.lora.fc1 is not None or self.lora.fc2 is not None)

    def _shared_lora(self) -> bool:
        return self.lora is not None and (
            self.lora.shared_fc1 is not None or self.lora.shared_fc2 is not None
        )

    def _routed_lora_rows(self, rows: _Rows, hidden: int, z_add, z_token):
        """Expert compute on this rank's rows with the routed adapters:
        fc1_z (+ ``z_add[z_token]``) -> clamp-SwiGLU * p_s -> MXFP8 -> fc3 (+ fc2 delta).
        Returns ``(y BF16 [Q, H], h BF16 [Q, F])``."""
        from rl_engine.models.deepseek_v41.lora_rocm import lora_delta

        lo = self.lora
        q = rows.codes.shape[0]
        dev = rows.codes.device
        if q == 0:
            f = int(self.w1.shape[1]) // 2
            return (
                torch.empty(0, hidden, dtype=torch.bfloat16, device=dev),
                torch.empty(0, f, dtype=torch.bfloat16, device=dev),
            )
        batch, x_q = self._expert_batch(rows, hidden)
        z = self._routed.fc1_z(batch, x_q)
        h_q, h = self._routed.swiglu_quant(z, rows.p_s, z_add, z_token)
        del z
        y = self._routed.fc3(batch, h_q)
        if lo.fc2 is not None:
            y = lora_delta(h, lo.fc2).add_(y).to(torch.bfloat16)
        return y, h

    def _routed_lora_forward(
        self, x: Tensor, rows: _Rows, plan: RoutePlan, hidden: int, top_k: int
    ):
        """Routed experts with the shared routed adapters, EP = 1 or EP > 1."""
        from rl_engine.models.deepseek_v41.lora_rocm import lora_delta, lora_hidden, lora_up

        lo = self.lora
        state = {"x": x, "token": plan.token, "inv": plan.inv}
        if self.ep_group is None:
            # The fc1 delta depends only on the token: once per token, gathered by row.
            z_tok = lora_delta(x, lo.fc1) if lo.fc1 is not None else None
            y, h = self._routed_lora_rows(
                rows, hidden, z_tok, plan.token if z_tok is not None else None
            )
            state["h"] = h
            return y, (rows, None, state)
        # EP: u1 = BF16(x A1^T) travels with the row; the expert's rank applies B1.
        u1 = None
        if lo.fc1 is not None:
            u1 = lora_hidden(x, lo.fc1).index_select(0, plan.token)
        local, ex = self._dispatch(rows, plan, top_k)
        z_add = token = None
        if u1 is not None:
            state["u1_local"] = ep_send(u1, ex, self.ep_group)
            z_add = lora_up(state["u1_local"], lo.fc1)
            token = torch.arange(z_add.shape[0], device=z_add.device)
        y_local, h = self._routed_lora_rows(local, hidden, z_add, token)
        state["h"] = h
        return ep_return(y_local, ex, self.ep_group), (local, ex, state)

    def routed_lora_backward(self, dy_rows: Tensor, state, grads: dict):
        """``(dx_rows FP32, dp_s FP32, dx_tokens FP32 | None)`` in plan order; adds the
        routed adapters' ``(dA, dB)`` to ``grads``, summed over the EP group.

        The fc1 adapter's dX and dA are formed per token (``du`` summed over the token's
        rows in slot order); with EP, ``du`` returns along the forward's splits.
        """
        from rl_engine.models.deepseek_v41.lora_rocm import (
            lora_backward,
            lora_delta,
            lora_hidden,
            lora_up,
        )

        rows, ex, ls = state
        lo = self.lora
        hidden = dy_rows.shape[1]
        group = self.ep_group
        dev = dy_rows.device
        if ex is not None and ex.slot is not None:
            raise NotImplementedError("the static EP exchange is forward only")
        if ex is not None:
            dy_local = ep_send(dy_rows, ex, group)
            u1_local = ls.get("u1_local")
        else:
            dy_local = dy_rows
            u1_local = None
            if lo.fc1 is not None:
                u1_local = lora_hidden(ls["x"], lo.fc1).index_select(0, ls["token"])
        q = rows.codes.shape[0]
        if q:
            batch, x_q = self._expert_batch(rows, hidden)
            z_add = token = None
            if lo.fc1 is not None:
                if ex is None:
                    z_add, token = lora_delta(ls["x"], lo.fc1), ls["token"]
                else:
                    z_add = lora_up(u1_local, lo.fc1)
            dh_add = None
            if lo.fc2 is not None:
                dh_add, da, db = lora_backward(dy_local, ls["h"], lo.fc2)
                grads["fc2"] = (da, db)
            if z_add is not None and token is not None:
                z_add = z_add.index_select(0, token)
            dx_local, dps_local, dz = self._routed.backward(
                batch, x_q, dy_local, z_add=z_add, dh_add=dh_add, return_dz=True
            )
        else:
            dx_local = torch.empty(0, hidden, device=dev)
            dps_local = torch.empty(0, device=dev)
            dz = None
            if lo.fc2 is not None:
                grads["fc2"] = (
                    torch.zeros(lo.fc2.a.shape, device=dev),
                    torch.zeros(lo.fc2.b.shape, device=dev),
                )
        du_local = None
        if lo.fc1 is not None:
            ad = lo.fc1
            if q:
                dd = dz.float() * ad.scale  # [Q, 2F]
                db1 = dd.t() @ u1_local.float()
                du_local = dd @ ad.b.detach().float()  # [Q, r]
            else:
                db1 = torch.zeros(ad.b.shape, device=dev)
                du_local = torch.empty(0, ad.rank, device=dev)
        if ex is not None:
            dx_rows = ep_return(dx_local, ex, group)
            dp_s = ep_return(dps_local, ex, group)
            du_rows = ep_return(du_local, ex, group) if du_local is not None else None
        else:
            dx_rows, dp_s, du_rows = dx_local, dps_local, du_local
        dx_tokens = None
        if lo.fc1 is not None:
            ad, x = lo.fc1, ls["x"]
            assert du_rows is not None  # the fc1 adapter returns du
            if du_rows.shape[0]:
                du_tok = du_rows[ls["inv"]].sum(dim=1)  # [T, r], slot order
            else:
                du_tok = torch.zeros(x.shape[0], ad.rank, device=dev)
            grads["fc1"] = (du_tok.t() @ x.float(), db1)
            dx_tokens = du_tok @ ad.a.detach().float()
        if ex is not None:
            for name in ("fc1", "fc2"):
                if name in grads:
                    for t in grads[name]:
                        dist.all_reduce(t, group=group)
        return dx_rows, dp_s, dx_tokens

    def shared_forward(self, x: Tensor):
        """Shared-expert output BF16 ``[T, H]`` and its saved state (LoRA-aware)."""
        if not self._shared_lora():
            return self._shared.forward(x, None)
        from rl_engine.models.deepseek_v41.lora_rocm import lora_apply

        lo, w = self.lora, self._shared
        z = w.fc1(x.contiguous())
        if lo.shared_fc1 is not None:
            z = lora_apply(z, x, lo.shared_fc1)
        if not z.shape[0]:
            empty = torch.empty(0, w.fc2.out_features, device=x.device, dtype=torch.bfloat16)
            return empty, {"z": z, "x": x, "h": None}
        h = silu_and_mul_clamp_triton(z, w.swiglu_limit)
        y = w.fc2(h)
        if lo.shared_fc2 is not None:
            y = lora_apply(y, h, lo.shared_fc2)
        return y, {"z": z, "x": x, "h": h}

    def shared_backward(self, dout: Tensor, saved, grads: dict) -> Tensor:
        """``dL/dx`` FP32 through the shared expert; adds its adapters' ``(dA, dB)``."""
        if not self._shared_lora():
            return self._shared.backward_dx(dout, saved)
        from rl_engine.models.deepseek_v41.lora_rocm import lora_backward

        if getattr(self._shared, "backward", None) != "bf16":
            raise NotImplementedError("shared-expert LoRA needs the BF16 shared expert")
        lo, w = self.lora, self._shared
        dy = dout.to(torch.bfloat16).contiguous()
        if not dy.shape[0]:
            return torch.empty(0, w.fc1.in_features, device=dy.device, dtype=torch.float32)
        dh = w.fc2.backward_dx(dy)
        if lo.shared_fc2 is not None:
            dx_l, da, db = lora_backward(dy, saved["h"], lo.shared_fc2)
            grads["shared_fc2"] = (da, db)
            dh = (dh.float() + dx_l).to(torch.bfloat16)
        dz = silu_and_mul_clamp_backward_triton(dh, saved["z"], w.swiglu_limit)
        dx = w.fc1.backward_dx(dz).float()
        if lo.shared_fc1 is not None:
            dx_l, da, db = lora_backward(dz, saved["x"], lo.shared_fc1)
            grads["shared_fc1"] = (da, db)
            dx = dx + dx_l
        return dx

    def lora_params(self) -> list[Tensor]:
        """The adapters' ``A`` / ``B`` tensors, in the order the autograd returns grads."""
        if self.lora is None:
            return []
        return [t for _, ad in self.lora.adapters() for t in (ad.a, ad.b)]

    def forward(
        self, x: Tensor, residual: Tensor | None = None, input_ids: Tensor | None = None
    ) -> Tensor:
        """MoE block output BF16 ``[T, H]`` (``+ residual`` once when given).

        Differentiable in ``x`` (and ``residual``) when they require grad; the expert,
        shared-expert and gate weights are frozen.
        """
        if x.ndim != 2 or x.dtype != torch.bfloat16:
            raise ValueError(f"MoE input must be BF16 [T, H], got {x.dtype} {tuple(x.shape)}")
        return _MoEBlockFn.apply(x.contiguous(), residual, input_ids, self, *self.lora_params())

    __call__ = forward


def _expert_mx(checkpoint, prefix: str, experts, names: tuple[str, ...], device) -> MXTensor:
    """Stack the local experts' packed E2M1 codes / E8M0 scales (``names`` concatenated along
    rows, e.g. ``("w1", "w3")`` for fc1) into one ``[E_local, N, K]`` MXFP4 tensor."""
    codes, scales = [], []
    for e in experts:
        parts = [checkpoint.projection(f"{prefix}.experts.{e}.{n}", device=device) for n in names]
        for c, s in parts:
            if c.dtype != torch.uint8 or s is None:
                raise TypeError(f"{prefix}.experts.{e}: expected packed FP4 codes with scales")
        codes.append(torch.cat([c for c, _ in parts]))
        scales.append(torch.cat([s for _, s in parts]))
    c = torch.stack(codes).contiguous()
    s = torch.stack(scales).contiguous()
    if bool((s == 255).any()):
        raise ValueError(f"{prefix}: E8M0 NaN scale in a routed expert")
    return MXTensor(c, s, "e2m1", (c.shape[0], c.shape[1], c.shape[2] * 2))


def load_moe(
    checkpoint,
    text_config: dict,
    layer_id: int,
    device,
    *,
    ep_group=None,
    check_finite: bool | str = True,
    vision: bool = False,
    image_token_id: int | None = None,
) -> Dsv41MoE:
    """One layer's :class:`Dsv41MoE` from the original checkpoint names
    (``layers.<i>.ffn.{gate, experts.<e>.w1/w2/w3, shared_experts.w1/w2/w3}``).

    ``checkpoint`` exposes ``tensor(key, device=)`` and ``projection(prefix, device=)``
    (:class:`~rl_engine.models.deepseek_v41.checkpoint.LayerCheckpoint`). With ``ep_group``
    only this rank's ``E / R`` experts are loaded. ``vision=True`` (opt-in) also loads
    ``gate.bias_vl`` (FP32 [E], the router bias of image-span tokens) and arms the router with
    ``image_token_id`` (required then); the default loads what the text-only release loads.
    """
    t = text_config
    if (t["num_experts_per_tok"], t["scoring_func"], t["swiglu_limit"]) != (
        6,
        "sqrtsoftplus",
        10.0,
    ):
        raise ValueError("unsupported DSv4.1 MoE numerical profile")
    if int(t.get("n_shared_experts", 1)) != 1:
        raise ValueError("the DSv4.1 MoE block expects one shared expert")
    prefix = f"layers.{layer_id}.ffn"
    experts = int(t["n_routed_experts"])
    world = 1 if ep_group is None else dist.get_world_size(ep_group)
    rank = 0 if ep_group is None else dist.get_rank(ep_group)
    if experts % world:
        raise ValueError(f"{experts} experts do not split over {world} ranks")
    local = experts // world
    owned = range(rank * local, (rank + 1) * local)
    gate = checkpoint.tensor(prefix + ".gate.weight", device=device)
    router = Dsv41Router(
        gate.to(torch.bfloat16).contiguous(),
        bias=checkpoint.tensor(prefix + ".gate.bias", device=device).float().contiguous(),
        routed_scaling_factor=float(t["routed_scaling_factor"]),
    )
    if vision:
        if image_token_id is None:
            raise ValueError("vision routing needs image_token_id")
        router.bias_vl = (
            checkpoint.tensor(prefix + ".gate.bias_vl", device=device).float().contiguous()
        )
        router.image_token_id = int(image_token_id)
    w1 = _expert_mx(checkpoint, prefix, owned, ("w1", "w3"), device)
    w2 = _expert_mx(checkpoint, prefix, owned, ("w2",), device)
    s = prefix + ".shared_experts."
    shared = Bf16SharedExpert.from_mxfp8(
        *(checkpoint.projection(s + n, device=device) for n in ("w1", "w3", "w2")),
        swiglu_limit=float(t["swiglu_limit"]),
    )
    return Dsv41MoE(
        router=router,
        w1=w1,
        w2=w2,
        shared_provider=shared,
        ep_group=ep_group,
        check_finite=check_finite,
    )


class _MoEBlockFn(torch.autograd.Function):
    """Whole-block autograd so ``dx`` is summed once in FP32.

    Backward, all FP32 until the final cast:
        dy_rows   = dout[token]                         (exact gather, BF16)
        dx_rows, dp_s = routed experts backward           (Triton, EP along the same splits)
        dweights  = dp_s[inv];  dx_router = router backward (frozen gate)
        dx        = (slot-ordered sum of dx_rows + dx_shared) + dx_router  -> x dtype
    With LoRA (``moe.lora``), the routed fc1 adapter's per-token dX joins before the cast,
    and the adapters' ``A`` / ``B`` tensors (inputs after ``moe``) get their gradients.
    """

    @staticmethod
    def forward(ctx, x, residual, input_ids, moe, *lora_params):
        r = moe.router
        logits = gate_logits(x, r.gate_weight)
        vl = r.vision and input_ids is not None
        hash_ids = input_ids if (r.tid2eid is not None or vl) else None
        if r.tid2eid is not None and input_ids is None:
            raise ValueError("hash routing requires input_ids")
        weights, ids = route_topk_triton(
            logits,
            r.bias,
            r.routed_scaling_factor,
            input_ids=hash_ids,
            tid2eid=r.tid2eid,
            bias_vl=r.bias_vl if vl else None,
            image_token_id=r.image_token_id if vl else None,
        )
        moe.last_route = (ids.detach(), weights.detach())
        plan = build_plan_triton(ids, moe.num_experts)
        y_rows, state = moe.routed_rows(x, weights, plan)
        shared, shared_saved = None, None
        if moe._shared is not None:
            shared, shared_saved = moe.shared_forward(x)
        out = combine_triton(y_rows, plan, shared, residual)
        need = ctx.needs_input_grad[0] or any(ctx.needs_input_grad[4:])
        if need:
            ctx.moe, ctx.plan, ctx.state, ctx.shared_saved = moe, plan, state, shared_saved
            ctx.save_for_backward(logits, ids)
            ctx.x_dtype = x.dtype
        return out

    @staticmethod
    def backward(ctx, dout):
        n_params = len(ctx.needs_input_grad) - 4
        d_res = dout if ctx.needs_input_grad[1] else None
        if not ctx.needs_input_grad[0] and not any(ctx.needs_input_grad[4:]):
            return (None, d_res, None, None) + (None,) * n_params
        moe, plan = ctx.moe, ctx.plan
        logits, ids = ctx.saved_tensors
        dout = dout.to(torch.bfloat16).contiguous()
        dy_rows = dout.index_select(0, plan.token)
        grads: dict = {}
        dx_tokens = None
        if len(ctx.state) == 3:
            dx_rows, dp_s, dx_tokens = moe.routed_lora_backward(dy_rows, ctx.state, grads)
        else:
            dx_rows, dp_s = moe.routed_backward(dy_rows, ctx.state)
        dx_shared = None
        if moe._shared is not None:
            dx_shared = moe.shared_backward(dout, ctx.shared_saved, grads)
        dx = dispatch_backward_triton(dx_rows, plan, dx_shared)
        r = moe.router
        dx_router = route_backward_dx_triton(
            logits,
            ids,
            weights_backward(dp_s, plan),
            r.gate_weight,
            r.routed_scaling_factor,
            torch.float32,
        )
        dx = dx + dx_router
        if dx_tokens is not None:
            dx = dx + dx_tokens
        dx = dx.to(ctx.x_dtype) if ctx.needs_input_grad[0] else None
        lora_grads = []
        if moe.lora is not None:
            for name, ad in moe.lora.adapters():
                if name not in grads:  # no rows reached this adapter
                    grads[name] = (torch.zeros_like(ad.a), torch.zeros_like(ad.b))
                da, db = grads[name]
                lora_grads += [da.to(ad.a.dtype), db.to(ad.b.dtype)]
        return (dx, d_res, None, None, *lora_grads)
