# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict TP/EP Vidu S3 Pro Avatar block (RFC #1015 rows 34-36).

The same function runs at TP 1, 2, 4 and 8 and returns the same bits. The
layout follows the released ``MoEBlock.avatar`` under TP:

* residual streams (video, audio, caption) are split by token
  (:func:`~.parallel.sequence_counts`);
* QKV projections are column-parallel over the gathered tokens, so attention
  runs on ``H/tp`` local heads over every token;
* the video output goes back to local tokens (:func:`~.parallel.heads_to_sequence`)
  and through the replicated ``x_proj``; ``a_proj``/``c_proj`` and every
  ``linear_fc2`` are row-parallel and reduce-scattered;
* MoE: gathered tokens, column-parallel router ``proj``, row-parallel router
  ``gate`` with a canonical FP32 all-reduce (row 35), experts sliced along the
  expert hidden axis (released layout) or owned whole by EP ranks (row 36).

Where the released code sums with NCCL, this block uses the canonical 8-unit
tree from :mod:`.parallel`. Elementwise steps (AdaLN products, RoPE, GELU,
gated residuals, the slot-order combine) are the golden ops. Row statistics,
GEMMs and attention are row/batch/head invariant kernels, so no value depends
on how many tokens or heads a rank holds.

Route selection follows the golden router (``ops.route_from_logits``): it sorts
``sigmoid(logits) + bias`` stably, so ties go to the lower expert id where the
released ``topk`` leaves their order to the implementation, and the top-k
renormalisation divides by ``ops.slot_sum``, the order the released CUDA ``sum``
uses. ``benchmarks/distributed/vidu_s3_ws2_matrix.py`` reports how far the strict
block sits from the golden block.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor

from rl_engine.models.vidu_s3 import parallel as par
from rl_engine.models.vidu_s3.config import ViduS3Config
from rl_engine.models.vidu_s3.parallel import TPGroup
from rl_engine.reference.vidu_s3 import ops
from rl_engine.reference.vidu_s3.block import AvatarPositions
from rl_engine.reference.vidu_s3.rope import apply_rotary

Weights = Mapping[str, Tensor]


# ----------------------------------------------------------------------------- weights


@dataclass(frozen=True)
class EPGroup:
    """Expert-parallel group: rank ``rank`` of ``size`` owns a contiguous block of experts."""

    size: int = 1
    rank: int = 0
    group: dist.ProcessGroup | None = None

    def owner(self, experts: Tensor, num_experts: int) -> Tensor:
        if num_experts % self.size:
            raise ValueError(f"{num_experts} experts not divisible by EP {self.size}")
        return experts // (num_experts // self.size)

    def owned(self, num_experts: int) -> slice:
        per = num_experts // self.size
        return slice(self.rank * per, (self.rank + 1) * per)


def shard_block_weights(
    cfg: ViduS3Config, w: Weights, layer: int, tp: TPGroup, ep: EPGroup | None = None
) -> dict[str, Tensor]:
    """This rank's slices, GEMM weights pre-transposed to ``[K, N]``.

    Column-parallel weights keep the rows of the local heads / hidden units,
    row-parallel weights the matching input columns; both are contiguous
    blocks of :data:`~.parallel.UNITS`-aligned units, the layout the released
    TP4 export stores. With ``ep`` the router stays whole and the rank keeps
    the full hidden of its owned experts only.
    """
    del layer
    hd = cfg.hidden_size
    heads = par.head_slice(cfg.num_attention_heads, tp)
    d = cfg.head_dim
    qkv_rows = slice(heads.start * 3 * d, heads.stop * 3 * d)
    k_heads = slice(heads.start * d, heads.stop * d)
    out: dict[str, Tensor] = {}

    def t(x: Tensor) -> Tensor:
        return x.t().contiguous()

    def cols(n: int) -> slice:
        per = n // tp.size
        return slice(tp.rank * per, (tp.rank + 1) * per)

    for name, value in w.items():
        if ep is not None and name.startswith("x_mlp.router."):
            out[name] = (
                value
                if name.endswith("expert_bias")
                else t(value.float() if "gate" in name else value)
            )
        elif ep is not None and name.startswith("x_mlp.experts."):
            out[name] = value[ep.owned(cfg.num_experts)].contiguous()
        elif name.endswith("_qkv.weight"):
            out[name] = t(value[qkv_rows])
        elif name.endswith(("a_proj.weight", "c_proj.weight")):
            out[name] = t(value[:, k_heads])
        elif name.endswith("x_proj.weight"):
            out[name] = t(value)
        elif name == "x_mlp.router.proj.weight":
            out[name] = t(value[cols(hd)])
        elif name == "x_mlp.router.gate.weight":
            out[name] = t(value[:, cols(hd)].float())
        elif name == "x_mlp.experts.linear_fc1.weight":
            out[name] = value[:, :, cols(cfg.expert_hidden_size)].contiguous()
        elif name == "x_mlp.experts.linear_fc2.weight":
            out[name] = value[:, cols(cfg.expert_hidden_size)].contiguous()
        elif name.endswith("linear_fc1.weight"):
            out[name] = t(value[cols(value.shape[0])])
        elif name.endswith("linear_fc2.weight"):
            out[name] = t(value[:, cols(value.shape[1])])
        else:
            out[name] = value
    return out


# ----------------------------------------------------------------------------- strict leaf ops


def _norm(cfg: ViduS3Config, x: Tensor, weight: Tensor | None = None) -> Tensor:
    if cfg.numerics.rmsnorm_weight_in_fp32:
        raise NotImplementedError("strict TP block covers the Pro cast order only")
    return par.rms_norm_pro(x, weight, cfg.rms_norm_eps)


_ATTENTION = None


def strict_attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Non-causal attention on ``[T, H, D]``; per-head result independent of ``H`` and ``T``."""
    if not q.is_cuda:
        return ops.attention(q, k, v)
    global _ATTENTION
    if _ATTENTION is None:
        from rl_engine.backends.shared.triton.attention.deterministic_attn import (
            TritonDeterministicAttentionOp,
        )

        _ATTENTION = TritonDeterministicAttentionOp(require_bitwise_libm=False)
    out = _ATTENTION.forward(
        q.transpose(0, 1).unsqueeze(0),
        k.transpose(0, 1).unsqueeze(0),
        v.transpose(0, 1).unsqueeze(0),
        causal=False,
    )
    return out.squeeze(0).transpose(0, 1).contiguous()


def _qkv(cfg: ViduS3Config, x: Tensor, w_t: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    q, k, v = par.col_linear(x, w_t).unflatten(-1, (-1, 3, cfg.head_dim)).unbind(-2)
    return q.contiguous(), k.contiguous(), v.contiguous()


def dense_ffn(x_local: Tensor, fc1_t: Tensor, fc2_t: Tensor, total: int, tp: TPGroup) -> Tensor:
    """Gather, column-parallel fc1, exact-erf GELU, row-parallel fc2, reduce-scatter."""
    full = par.gather_sequence(x_local, total, tp)
    hidden = F.gelu(par.col_linear(full, fc1_t))
    return par.row_linear_scatter(hidden, fc2_t, tp, fc2_t.shape[0] * tp.size)


# ----------------------------------------------------------------------------- router (row 35)


def select_routes(logits: Tensor, expert_bias: Tensor, top_k: int) -> ops.Routing:
    """Biased top-k by stable sort; weights renormalised by ``ops.slot_sum``.

    Bitwise ``ops.route_from_logits`` on the same logits (weights and indices).
    """
    scores = logits.sigmoid()
    order = torch.sort(scores + expert_bias, dim=-1, descending=True, stable=True).indices
    indices = order[:, :top_k].contiguous()
    weights = scores.gather(-1, indices)
    return ops.Routing(weights / ops.slot_sum(weights), indices, logits)


def router_logits(features: Tensor, gate_t: Tensor, tp: TPGroup, k_total: int) -> Tensor:
    """FP32 logits ``features @ gate`` as an 8-unit tree, all-reduced in rank order."""
    return par.all_reduce_tree(par.unit_partial(features.float(), gate_t, tp, k_total), tp)


def route(cfg: ViduS3Config, w: Weights, x: Tensor, tp: TPGroup) -> ops.Routing:
    """Router on the tokens every rank of ``tp`` holds (``x`` replicated across ``tp``)."""
    features = F.gelu(par.col_linear(x, w["x_mlp.router.proj.weight"]))
    logits = router_logits(features, w["x_mlp.router.gate.weight"], tp, cfg.hidden_size)
    return select_routes(logits, w["x_mlp.router.expert_bias"], cfg.top_k)


# ----------------------------------------------------------------------------- experts (row 36)


def expert_partials(
    rows: Tensor, experts: Tensor, fc1: Tensor, fc2: Tensor, tp: TPGroup, expert_hidden: int
) -> Tensor:
    """FP32 subtree per route: ``gelu(rows @ fc1[e]) @ fc2[e]`` over this rank's hidden units.

    ``fc1``/``fc2`` are ``[E, in, out]`` local slices (``out``/``in`` sliced by
    hidden units). With ``tp`` = :data:`~.parallel.SINGLE` the result is the
    full 8-unit tree.
    """
    out = rows.new_zeros((rows.shape[0], fc2.shape[-1]), dtype=torch.float32)
    for expert in torch.unique(experts).tolist():
        sel = (experts == expert).nonzero(as_tuple=True)[0]
        hidden = F.gelu(par.col_linear(rows[sel], fc1[expert]))
        out[sel] = par.unit_partial(hidden, fc2[expert], tp, expert_hidden)
    return out


def moe_tp(
    cfg: ViduS3Config, w: Weights, x_local: Tensor, total: int, tp: TPGroup
) -> tuple[Tensor, ops.Routing]:
    """Released "slice of every expert" layout with the canonical reduce-scatter."""
    full = par.gather_sequence(x_local, total, tp)
    routing = route(cfg, w, full, tp)
    k = cfg.top_k
    rows = full.repeat_interleave(k, dim=0)
    partial = expert_partials(
        rows,
        routing.indices.reshape(-1),
        w["x_mlp.experts.linear_fc1.weight"],
        w["x_mlp.experts.linear_fc2.weight"],
        tp,
        cfg.expert_hidden_size,
    ).view(total, k, -1)
    values = par.reduce_scatter_sequence(partial, tp).to(x_local.dtype)
    weights = par.split_sequence(routing.weights, tp)
    return ops.combine(values, weights), routing


def _exchange(
    x: Tensor, send_counts: Sequence[int], recv_counts: Sequence[int], ep: EPGroup
) -> Tensor:
    row = math.prod(x.shape[1:])
    flat = x.contiguous().view(-1)
    out = flat.new_empty((sum(recv_counts) * row,))
    dist.all_to_all_single(
        out,
        flat,
        output_split_sizes=[c * row for c in recv_counts],
        input_split_sizes=[c * row for c in send_counts],
        group=ep.group,
    )
    return out.view(-1, *x.shape[1:]) if x.dim() > 1 else out


def moe_ep(
    cfg: ViduS3Config, w: Weights, x_local: Tensor, ep: EPGroup
) -> tuple[Tensor, ops.Routing]:
    """EP MoE on this rank's tokens; ``w`` holds the full router and the owned experts.

    ``w["x_mlp.experts.linear_fc1.weight"]`` / ``fc2`` may be either the full
    ``[E, ...]`` tensors or just the owned block ``[E/ep, ...]``. Routes go to
    their owner sorted by owner (stable), come back in the same order, and are
    combined on the home rank in top-k slot order.
    """
    k, e = cfg.top_k, cfg.num_experts
    routing = route(cfg, w, x_local, par.SINGLE)
    experts = routing.indices.reshape(-1)
    rows = x_local.repeat_interleave(k, dim=0)
    fc1 = w["x_mlp.experts.linear_fc1.weight"]
    fc2 = w["x_mlp.experts.linear_fc2.weight"]
    owned = ep.owned(e)
    base = owned.start if fc1.shape[0] != e else 0
    if ep.size == 1:
        values = expert_partials(rows, experts - base, fc1, fc2, par.SINGLE, cfg.expert_hidden_size)
    else:
        dest = ep.owner(experts, e)
        order = torch.sort(dest, stable=True).indices
        send_counts = torch.bincount(dest, minlength=ep.size)
        recv_counts = torch.empty_like(send_counts)
        dist.all_to_all_single(recv_counts, send_counts, group=ep.group)
        sc, rc = send_counts.tolist(), recv_counts.tolist()
        got_rows = _exchange(rows[order], sc, rc, ep)
        got_experts = _exchange(experts[order], sc, rc, ep)
        done = expert_partials(
            got_rows, got_experts - base, fc1, fc2, par.SINGLE, cfg.expert_hidden_size
        )
        back = _exchange(done, rc, sc, ep)
        values = torch.empty_like(back)
        values[order] = back
    out = values.to(x_local.dtype).view(x_local.shape[0], k, -1)
    return ops.combine(out, routing.weights), routing


# ----------------------------------------------------------------------------- block


class StreamSizes(NamedTuple):
    video: int
    audio: int
    caption: int
    refs: int = 0


class StrictAvatarOutput(NamedTuple):
    video: Tensor  # local tokens
    audio: Tensor
    caption: Tensor | None
    current: tuple[Tensor, Tensor, Tensor, Tensor]  # raw_k, v, raw_ak, av: all tokens, local heads
    caption_kv: tuple[Tensor, Tensor] | None  # local heads
    routing: ops.Routing | None  # video tokens (TP: all, EP: local)
    refs: Tensor | None = None  # local reference tokens
    reference_kv: tuple[Tensor, Tensor] | None = None  # roped K, V: all ref tokens, local heads
    ref_routing: ops.Routing | None = None  # reference tokens (TP: all, EP: local)


def pro_avatar_block_tp(
    cfg: ViduS3Config,
    w: Weights,
    layer: int,
    tables: Mapping[str, Tensor],
    video: Tensor,
    audio: Tensor,
    caption: Tensor | None,
    step: int,
    pos: AvatarPositions,
    history: Sequence[tuple[Tensor, Tensor, Tensor, Tensor]],
    sizes: StreamSizes,
    tp: TPGroup,
    *,
    caption_kv: tuple[Tensor, Tensor] | None = None,
    ep: EPGroup | None = None,
    refs: Tensor | None = None,
    reference_kv: tuple[Tensor, Tensor] | None = None,
) -> StrictAvatarOutput:
    """Strict Pro Avatar block on this rank's shard; ``w`` from :func:`shard_block_weights`.

    ``history`` entries and ``caption_kv`` hold this rank's heads for every
    token, and so does a cached ``reference_kv``. Reference tokens (``refs``,
    this rank's slice of ``sizes.refs``) follow the released path: step-0
    modulation, ``x_qkv``, per-reference attention over every reference key,
    ``x_proj`` and the video FFN; their roped K/V join the video keys after
    the history. With ``ep`` the MoE
    FFN runs expert-parallel on this rank's tokens instead of on TP-sliced
    experts (``w`` sharded with the same ``ep``), and ``routing`` then covers
    the local tokens only.
    """
    if not (cfg.is_pro and cfg.is_avatar):
        raise ValueError("pro_avatar_block_tp needs an Avatar-Pro config")
    has_refs = pos.references is not None and reference_kv is None
    if has_refs and (refs is None or sizes.refs != int(sum(pos.reference_sizes))):
        raise ValueError("reference positions need refs and sizes.refs = sum(reference_sizes)")
    if caption_kv is None and caption is None:
        raise ValueError("caption tokens are required when caption_kv is not cached")
    last = layer == cfg.num_layers - 1
    xs, xg, xms, xmg = tables["x"][step].unbind(0)
    aas, ag, ams, amg = tables["a"].unbind(0)
    cs, cg, cms, cmg = tables["c"].unbind(0)
    rs, rg, rms, rmg = tables["x"][0].unbind(0)
    rot = apply_rotary

    v_in = par.gather_sequence(_norm(cfg, video) * xs, sizes.video, tp)
    a_in = par.gather_sequence(_norm(cfg, audio) * aas, sizes.audio, tp)
    q, raw_k, v = _qkv(cfg, v_in, w["self_attention.x_qkv.weight"])
    aq, raw_ak, av = _qkv(cfg, a_in, w["self_attention.a_qkv.weight"])
    new_caption_kv = None
    cq = None
    if caption_kv is None:
        assert caption is not None
        c_in = par.gather_sequence(_norm(cfg, caption) * cs, sizes.caption, tp)
        cq, ck, cv = _qkv(cfg, c_in, w["self_attention.c_qkv.weight"])
        cq = _norm(cfg, cq, w["self_attention.c_q_layernorm.weight"])
        ck = _norm(cfg, ck, w["self_attention.c_k_layernorm.weight"])
        new_caption_kv = (ck, cv)
    else:
        ck, cv = caption_kv
    identity = w["self_attention.r_embed.weight"][0].to(q.dtype)
    qn, kn = w["self_attention.q_layernorm.weight"], w["self_attention.k_layernorm.weight"]
    aqn, akn = w["self_attention.a_q_layernorm.weight"], w["self_attention.a_k_layernorm.weight"]
    q = rot(_norm(cfg, q, qn), pos.video) + identity
    k = rot(_norm(cfg, raw_k, kn), pos.video) + identity
    aq = rot(_norm(cfg, aq, aqn), pos.audio)
    ak = rot(_norm(cfg, raw_ak, akn), pos.audio)

    video_keys: list[Tensor] = []
    video_values: list[Tensor] = []
    audio_keys: list[Tensor] = []
    audio_values: list[Tensor] = []
    if history:
        hk, hv, hak, hav = (torch.cat(parts) for parts in zip(*history))
        video_keys.append(rot(_norm(cfg, hk, kn), pos.history_video) + identity)
        video_values.append(hv)
        hak = rot(_norm(cfg, hak, akn), pos.history_audio)
        video_keys += [hak]
        video_values += [hav]
        audio_keys += [hak]
        audio_values += [hav]
    ref_x = None
    new_reference_kv = None
    if reference_kv is not None:
        video_keys.append(reference_kv[0])
        video_values.append(reference_kv[1])
    elif has_refs:
        assert refs is not None and pos.references is not None
        r_in = par.gather_sequence(_norm(cfg, refs) * rs, sizes.refs, tp)
        rq, rk, rv = _qkv(cfg, r_in, w["self_attention.x_qkv.weight"])
        rid = w["self_attention.r_embed.weight"][pos.reference_ids].to(rk.dtype).unsqueeze(1)
        rk = rot(_norm(cfg, rk, kn), pos.references) + rid
        new_reference_kv = (rk, rv)
        video_keys.append(rk)
        video_values.append(rv)
        if not last:
            rq = rot(_norm(cfg, rq, qn), pos.references) + rid
            ro = torch.cat([strict_attention(qq, rk, rv) for qq in rq.split(pos.reference_sizes)])
            ref_x = par.col_linear(
                par.heads_to_sequence(ro, tp).flatten(1), w["self_attention.x_proj.weight"]
            )
    video_keys += [k, ak, ck]
    video_values += [v, av, cv]
    audio_keys += [ak, ck]
    audio_values += [av, cv]

    vo = strict_attention(q, torch.cat(video_keys), torch.cat(video_values))
    vx = par.col_linear(par.heads_to_sequence(vo, tp).flatten(1), w["self_attention.x_proj.weight"])
    ao = strict_attention(aq, torch.cat(audio_keys), torch.cat(audio_values))
    ax = par.row_linear_scatter(
        ao.flatten(1), w["self_attention.a_proj.weight"], tp, cfg.hidden_size
    )
    cx = None
    if not last and caption_kv is None:
        assert cq is not None
        co = strict_attention(cq, ck, cv)
        cx = par.row_linear_scatter(
            co.flatten(1), w["self_attention.c_proj.weight"], tp, cfg.hidden_size
        )

    def video_ffn(x_local: Tensor, total: int) -> tuple[Tensor, ops.Routing | None]:
        if not cfg.is_moe_layer(layer):
            fc1, fc2 = w["x_mlp.linear_fc1.weight"], w["x_mlp.linear_fc2.weight"]
            return dense_ffn(x_local, fc1, fc2, total, tp), None
        if ep is None:
            return moe_tp(cfg, w, x_local, total, tp)
        return moe_ep(cfg, w, x_local, ep)

    ref_routing = None
    if ref_x is not None:
        assert refs is not None
        refs = refs + _norm(cfg, ref_x) * rg
        ref_ffn, ref_routing = video_ffn(_norm(cfg, refs) * rms, sizes.refs)
        refs = refs + _norm(cfg, ref_ffn) * rmg
    video = video + _norm(cfg, vx) * xg
    ffn, routing = video_ffn(_norm(cfg, video) * xms, sizes.video)
    video = video + _norm(cfg, ffn) * xmg

    audio = audio + _norm(cfg, ax) * ag
    audio = (
        audio
        + _norm(
            cfg,
            dense_ffn(
                _norm(cfg, audio) * ams,
                w["a_mlp.linear_fc1.weight"],
                w["a_mlp.linear_fc2.weight"],
                sizes.audio,
                tp,
            ),
        )
        * amg
    )
    if cx is not None:
        assert caption is not None
        caption = caption + _norm(cfg, cx) * cg
        caption = (
            caption
            + _norm(
                cfg,
                dense_ffn(
                    _norm(cfg, caption) * cms,
                    w["c_mlp.linear_fc1.weight"],
                    w["c_mlp.linear_fc2.weight"],
                    sizes.caption,
                    tp,
                ),
            )
            * cmg
        )
    return StrictAvatarOutput(
        video,
        audio,
        caption,
        (raw_k, v, raw_ak, av),
        new_caption_kv,
        routing,
        refs,
        new_reference_kv,
        ref_routing,
    )
