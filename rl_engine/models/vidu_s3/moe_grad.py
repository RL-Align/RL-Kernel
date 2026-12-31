# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict MoE backward for Vidu S3 Pro, TP-sliced experts vs EP (RFC #1015 row 36).

Forward and backward of the MoE FFN in the two layouts of
:mod:`~rl_engine.models.vidu_s3.tp_block`. Both return the same bits as TP 1
for the output and for every gradient. The order of each reduction is fixed
by the math, never by the layout:

* **input gradient**: each route's ``g_h @ fc1[e]^T`` and the router's
  ``g_P @ proj`` are 8-unit FP32 trees (expert hidden / router hidden units,
  like the forward ``fc2``). A token's gradient is ``slot0 + ... + slot7`` left
  to right, then ``+ router``, one BF16 cast.
* **expert weight gradients** reduce over the routes of one expert, taken in
  global (token, slot) order. TP ranks see all tokens; EP owners receive the
  routes of their experts from each rank in rank order, and ranks hold
  contiguous token ranges, so the order is the same.
* **router weight gradients** reduce over all tokens in global order. TP ranks
  already hold every token; EP ranks all-gather the router activations first.
* **combine backward**: ``g_y = bf16(g_out * w)`` elementwise and
  ``g_w = sum(g_out * y)`` per row (one program per row).

Every GEMM is main's batch-invariant FP32-output Triton kernel through
:func:`~.parallel.gemm_fp32`, so slicing M or N between ranks changes nothing.
Weight gradients stay FP32.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor

from rl_engine.models.vidu_s3 import parallel as par
from rl_engine.models.vidu_s3.config import ViduS3Config
from rl_engine.models.vidu_s3.parallel import TPGroup
from rl_engine.models.vidu_s3.tp_block import (
    EPGroup,
    Weights,
    _exchange,
    expert_partials,
    router_logits,
    select_routes,
)
from rl_engine.reference.vidu_s3 import ops

PROJ = "x_mlp.router.proj.weight"
GATE = "x_mlp.router.gate.weight"
BIAS = "x_mlp.router.expert_bias"
FC1 = "x_mlp.experts.linear_fc1.weight"
FC2 = "x_mlp.experts.linear_fc2.weight"


class MoEGrads(NamedTuple):
    """Gradients in this rank's layout (see :func:`moe_tp_train` / :func:`moe_ep_train`)."""

    x: Tensor  # [T_local, H] BF16
    fc1: Tensor  # [E_local, H, eh_local] FP32
    fc2: Tensor  # [E_local, eh_local, H] FP32
    proj: Tensor  # [hd_local, H] FP32 (Linear [out, in] rows of this rank)
    gate: Tensor  # [E, hd_local] FP32


class MoETrainOutput(NamedTuple):
    out: Tensor  # [T_local, H] BF16
    routing: ops.Routing  # tokens this rank routed (TP: all, EP: local)
    grads: MoEGrads


# ----------------------------------------------------------------------------- pieces


class _Router(NamedTuple):
    pre: Tensor  # P = proj x, BF16 [T, hd_local]
    features: Tensor  # gelu(P), BF16
    routing: ops.Routing


def _router_forward(cfg: ViduS3Config, w: Weights, x: Tensor, tp: TPGroup) -> _Router:
    """Same bits as :func:`~.tp_block.route`, keeping the activations."""
    pre = par.col_linear(x, w[PROJ])
    features = F.gelu(pre)
    logits = router_logits(features, w[GATE], tp, cfg.hidden_size)
    return _Router(pre, features, select_routes(logits, w[BIAS], cfg.top_k))


def _gelu_backward(grad: Tensor, pre: Tensor) -> Tensor:
    return torch.ops.aten.gelu_backward(grad, pre, approximate="none")


def _router_backward(w: Weights, r: _Router, g_w: Tensor) -> tuple[Tensor, Tensor]:
    """``(g_logits [T, E] FP32, g_P [T, hd_local] BF16)`` from ``g_w = dL/dweights``.

    ``weights = s_sel / S`` with ``S = ops.slot_sum(s_sel)``, the same ``S`` the forward
    divides by, so ``dL/ds_j = (g_w_j - sum_i g_w_i * weights_i) / S`` (the dot left to
    right, as in ``ops.route_backward``).
    """
    idx, weights = r.routing.indices, r.routing.weights
    s_sel = r.routing.logits.sigmoid().gather(-1, idx)
    total = ops.slot_sum(s_sel)[:, 0]
    dot = par.left_sum(g_w * weights)
    g_s = (g_w - dot[:, None]) / total[:, None]
    g_l = g_s * (s_sel * (1 - s_sel))
    g_logits = torch.zeros_like(r.routing.logits).scatter(-1, idx, g_l)
    gate = w[GATE].t()  # [E, hd_local] FP32
    g_features = par.gemm_fp32(g_logits, gate).to(r.pre.dtype)
    return g_logits, _gelu_backward(g_features, r.pre)


def _router_weight_grads(
    x: Tensor, r_features: Tensor, g_logits: Tensor, g_pre: Tensor
) -> tuple[Tensor, Tensor]:
    """``(d proj rows [hd_local, H], d gate [E, hd_local])`` over all tokens in order."""
    d_gate = par.gemm_fp32(g_logits.t(), r_features.float())
    d_proj = par.gemm_fp32(g_pre.t(), x)
    return d_proj, d_gate


def _expert_backward(
    rows: Tensor,
    experts: Tensor,
    g_y: Tensor,
    fc1: Tensor,
    fc2: Tensor,
    tp: TPGroup,
    expert_hidden: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Per-route FP32 input-gradient subtrees and this rank's expert weight gradients.

    ``rows``/``g_y`` are ``[n, H]`` in global (token, slot) order per expert;
    ``fc1``/``fc2`` are ``[E_l, H, eh_l]`` / ``[E_l, eh_l, H]``.
    """
    g_x = rows.new_zeros((rows.shape[0], rows.shape[1]), dtype=torch.float32)
    d1 = torch.zeros(fc1.shape, device=fc1.device, dtype=torch.float32)
    d2 = torch.zeros(fc2.shape, device=fc2.device, dtype=torch.float32)
    for expert in torch.unique(experts).tolist():
        sel = (experts == expert).nonzero(as_tuple=True)[0]
        x_e, gy_e = rows[sel], g_y[sel]
        pre = par.col_linear(x_e, fc1[expert])
        act = F.gelu(pre)
        g_act = par.gemm_fp32(gy_e, fc2[expert].t()).to(rows.dtype)
        g_pre = _gelu_backward(g_act, pre)
        d2[expert] = par.gemm_fp32(act.t(), gy_e)
        d1[expert] = par.gemm_fp32(x_e.t(), g_pre)
        g_x[sel] = par.unit_partial(g_pre, fc1[expert].t(), tp, expert_hidden)
    return g_x, d1, d2


def _combine_backward(g_out: Tensor, values: Tensor, weights: Tensor) -> tuple[Tensor, Tensor]:
    """``(g_y [T, k, H] BF16, g_w [T, k] FP32)`` for ``out = sum_s values_s * w_s``."""
    g_y = (g_out.float()[:, None, :] * weights[..., None]).to(values.dtype)
    g_w = par.row_dot_fp32(g_out[:, None, :].expand_as(values), values)
    return g_y, g_w


def _input_grad(route_parts: Tensor, router_part: Tensor, dtype: torch.dtype) -> Tensor:
    """``[T, k, H]`` + ``[T, H]`` FP32 trees -> slots left to right, then router, one cast."""
    return (par.left_sum(route_parts.transpose(1, 2)) + router_part).to(dtype)


# ----------------------------------------------------------------------------- TP layout


def moe_tp_train(
    cfg: ViduS3Config, w: Weights, x_local: Tensor, g_out_local: Tensor, total: int, tp: TPGroup
) -> MoETrainOutput:
    """Released layout (every rank holds a slice of every expert): output and gradients.

    ``w`` from ``shard_block_weights(cfg, w, layer, tp)``. ``x_local``/``g_out_local``
    are this rank's token slice. Weight gradients come back as this rank's slices.
    """
    k, hd, eh = cfg.top_k, cfg.hidden_size, cfg.expert_hidden_size
    full = par.gather_sequence(x_local, total, tp)
    r = _router_forward(cfg, w, full, tp)
    rows = full.repeat_interleave(k, dim=0)
    experts = r.routing.indices.reshape(-1)
    partial = expert_partials(rows, experts, w[FC1], w[FC2], tp, eh).view(total, k, -1)
    values = par.reduce_scatter_sequence(partial, tp).to(x_local.dtype)
    weights = par.split_sequence(r.routing.weights, tp)
    out = ops.combine(values, weights)

    g_y_home, g_w_home = _combine_backward(g_out_local, values, weights)
    g_y = par.gather_sequence(g_y_home, total, tp).reshape(total * k, hd)
    g_w = par.gather_sequence(g_w_home, total, tp)
    g_logits, g_pre = _router_backward(w, r, g_w)
    d_proj, d_gate = _router_weight_grads(full, r.features, g_logits, g_pre)
    router_part = par.unit_partial(g_pre, w[PROJ].t(), tp, hd)
    route_parts, d1, d2 = _expert_backward(rows, experts, g_y, w[FC1], w[FC2], tp, eh)
    both = torch.cat([route_parts.view(total, k, hd), router_part[:, None]], dim=1)
    home = par.reduce_scatter_sequence(both, tp)
    g_x = _input_grad(home[:, :k], home[:, k], x_local.dtype)
    return MoETrainOutput(out, r.routing, MoEGrads(g_x, d1, d2, d_proj, d_gate))


# ----------------------------------------------------------------------------- EP layout


def moe_ep_train(
    cfg: ViduS3Config, w: Weights, x_local: Tensor, g_out_local: Tensor, total: int, ep: EPGroup
) -> MoETrainOutput:
    """EP layout: output and gradients on this rank's tokens / owned experts.

    ``w`` from ``shard_block_weights(cfg, w, layer, SINGLE, ep)`` (whole router,
    owned experts). Router weight gradients are full tensors on every rank.
    """
    k, hd, eh, e = cfg.top_k, cfg.hidden_size, cfg.expert_hidden_size, cfg.num_experts
    r = _router_forward(cfg, w, x_local, par.SINGLE)
    experts = r.routing.indices.reshape(-1)
    rows = x_local.repeat_interleave(k, dim=0)
    fc1, fc2 = w[FC1], w[FC2]
    base = ep.owned(e).start if fc1.shape[0] != e else 0
    dest = ep.owner(experts, e)
    order = torch.sort(dest, stable=True).indices
    send = torch.bincount(dest, minlength=ep.size)
    if ep.size > 1:
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=ep.group)
    else:
        recv = send
    sc, rc = send.tolist(), recv.tolist()

    def there(t: Tensor) -> Tensor:
        return _exchange(t[order], sc, rc, ep) if ep.size > 1 else t[order]

    def back(t: Tensor) -> Tensor:
        got = _exchange(t, rc, sc, ep) if ep.size > 1 else t
        out = torch.empty_like(got)
        out[order] = got
        return out

    got_rows, got_experts = there(rows), there(experts) - base
    done = expert_partials(got_rows, got_experts, fc1, fc2, par.SINGLE, eh)
    values = back(done).to(x_local.dtype).view(x_local.shape[0], k, hd)
    out = ops.combine(values, r.routing.weights)

    g_y, g_w = _combine_backward(g_out_local, values, r.routing.weights)
    g_logits, g_pre = _router_backward(w, r, g_w)
    router_part = par.unit_partial(g_pre, w[PROJ].t(), par.SINGLE, hd)
    d_proj, d_gate = _router_weight_grads(
        par.gather_sequence(x_local, total, ep),
        par.gather_sequence(r.features, total, ep),
        par.gather_sequence(g_logits, total, ep),
        par.gather_sequence(g_pre, total, ep),
    )
    parts, d1, d2 = _expert_backward(
        got_rows, got_experts, there(g_y.reshape(-1, hd)), fc1, fc2, par.SINGLE, eh
    )
    route_parts = back(parts).view(x_local.shape[0], k, hd)
    g_x = _input_grad(route_parts, router_part, x_local.dtype)
    return MoETrainOutput(out, r.routing, MoEGrads(g_x, d1, d2, d_proj, d_gate))
