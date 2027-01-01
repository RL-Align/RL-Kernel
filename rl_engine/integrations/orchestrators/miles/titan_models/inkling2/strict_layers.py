# SPDX-License-Identifier: Apache-2.0
"""INK-56: Miles Inkling2 submodules whose forwards call the shared strict model operators.

Each class here subclasses a Miles / TorchTitan module, adds no state and only
replaces ``forward``; ``bind_layers`` swaps the classes of a freshly built
model before FSDP2 / EP wrap it, so parameter names, sharding and the weight
sync stay the Miles ones. The arithmetic is not written here: every forward
calls the operators of ``rl_engine.models.inkling2.strict`` (the framework-free
model whose ``forward_full`` the trainer must match bit for bit), composed the
way ``StrictInkling2Model._layer`` composes them, with the strict model's own
training layout (``strict.layout.full_layout`` / ``conv_history``) and per-expert
step (``strict.moe.expert_rows``). The Miles composition code
(``Inkling2Block.forward``, ``Inkling2Model.forward``) runs unchanged; it
already mirrors ``_layer`` / ``_run``.

If the strict model package is not importable, ``bind_layers`` leaves the
module alone and reports the group as native, which the visit evidence then
records as a fallback.

``ARITH=v3`` fuses every RMSNorm into the AttnRes read or the message gate
(``StrictInkling2Model._layer_v3``), so the Miles composition can no longer run
unchanged: under v3 the blocks become ``StrictInkling2BlockV3`` (the ``_layer_v3``
composition over the Miles submodules), the final norm ``StrictOutputNormV3``
(fused output read, inside the norm's own call so FSDP2 unshards its weight) and
the loop queries ``StrictLoopQueries`` (the four messages in one read). The model
forward is ``StrictInkling2Model._forward_v3``. Both replaced Miles forwards are
pinned by source hash (:data:`MILES_FORWARD_SHA256`).
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import textwrap
from types import SimpleNamespace
from typing import Any

import torch
from miles.backends.torchtitan_utils.models.inkling2 import model as miles_model
from miles.backends.torchtitan_utils.models.inkling2.layers import (
    Inkling2Attention,
    Inkling2RMSNorm,
    MessageController,
    ShortConv,
)
from torch.distributed.tensor import DTensor
from torchtitan.models.common.moe import MoE, RoutedExperts

from rl_engine.integrations.common.inkling2_routing_replay import strict_selection

STRICT_PACKAGE = "rl_engine.models.inkling2.strict"
# sha256 of the dedented source of the Miles forwards that ARITH=v3 replaces (Miles 1e1d3fe8);
# a different Miles fails the v3 build instead of silently diverging from its composition
MILES_FORWARD_SHA256 = {
    "Inkling2Block.forward": "e2c6832ab2b81741248dd0f1ad2c5098acb2537625669521f0df70fc009eb5b6",
    "Inkling2Block._attention_inputs": (
        "50cbb1ac1268e6880bdb48df78552383d9d125eec11e3c49c900993c2f99d4c6"
    ),
    "Inkling2Model.forward": "13eaf05a40906ca91a86cfcd98959dddd467e59b556a1f2443a5889fee55acd8",
    "LoopQueries.forward": "958165d46a138d6e7badb603927d402674dc4aabdf1d863495a7eb88df2351f1",
}
LAYOUT_ATTR = "_rlk_strict_layout"
_V_NORM_EPS = 1e-6

# group -> Miles implementation it replaces (used as the fallback label when unbound)
NATIVE = {
    "norm": "native:miles.F.rms_norm",
    "attn_res": "native:miles.block_attn_res",
    "dense_linear": "native:torchtitan.Linear",
    "short_conv": "native:miles.ShortConv",
    "l2_clip": "native:miles.QKL2Clip",
    "attention": "native:miles.flex_attention",
    "sink_gate": "native:miles.sigmoid_gate",
    "message_controller": "native:miles.MessageController",
    "router": "native:torchtitan.TokenChoiceTopKRouter",
    "experts": "native:torchtitan.grouped_mm",
    "expert_merge": "native:torchtitan.deterministic_scatter_add",
}


class _Strict:
    """The strict model package, resolved once per process."""

    pkg: Any = None
    ops: Any = None
    layout: Any = None
    moe: Any = None
    config: Any = None
    attention: Any = None
    attention_name = "reference"
    moe_backend = "reference"
    moe_triton: Any = None
    model: Any = None
    arith = "v1"


def strict_available() -> bool:
    if _Strict.pkg is not None:
        return True
    try:
        _Strict.pkg = importlib.import_module(STRICT_PACKAGE)
        _Strict.ops = importlib.import_module(STRICT_PACKAGE + ".ops")
        _Strict.layout = importlib.import_module(STRICT_PACKAGE + ".layout")
        _Strict.moe = importlib.import_module(STRICT_PACKAGE + ".moe")
        for name in ("full_layout", "conv_history"):
            getattr(_Strict.layout, name)
        _Strict.moe.expert_rows
    except (ImportError, AttributeError):
        _Strict.pkg = _Strict.ops = _Strict.layout = _Strict.moe = None
        return False
    return True


def _qualname(fn) -> str:
    return f"{fn.__module__}.{fn.__name__}"


def _bf16(weight: torch.Tensor) -> torch.Tensor:
    if isinstance(weight, DTensor):
        weight = weight.to_local()
    return weight.to(torch.bfloat16)


def _local(t):
    return t.to_local() if isinstance(t, DTensor) else t


# ----------------------------------------------------------------- layout ---


def _full_layout(positions: torch.Tensor):
    """``strict.layout.full_layout``: the packed training layout ``forward_full`` uses."""
    cfg = _Strict.config
    return _Strict.layout.full_layout(
        positions,
        sconv_kernel=cfg.sconv_kernel,
        log_n_floor=cfg.log_n_floor,
        log_alpha=cfg.log_alpha,
    )


def layout_of(positions: torch.Tensor):
    """Cached on the positions tensor, which Miles reuses for every visit and recompute."""
    layout = getattr(positions, LAYOUT_ATTR, None)
    if layout is None:
        layout = _full_layout(positions)
        setattr(positions, LAYOUT_ATTR, layout)
    return layout


def _conv(x, positions, kernel, *, dynamic=None, heads=1):
    """``StrictInkling2Model._conv`` for a training call (zero state).

    v1: ``conv_history`` + ``ops.short_conv``. v2: WS1's packed Triton convolution over the
    layout's ``cu_seqlens`` (no per-row history gather), as the strict model does.
    """
    layout = layout_of(positions)
    if _Strict.arith != "v1":  # v2 and v3 share the layer arithmetic
        from rl_engine.models.inkling2.short_conv_triton import (
            inkling_dynamic_conv_with_coefficients,
            inkling_short_conv,
        )

        if dynamic is None:
            out, _ = inkling_short_conv(
                x, layout.pos, kernel, cu_seqlens=layout.cu_seqlens, state=None
            )
        else:
            out, _ = inkling_dynamic_conv_with_coefficients(
                x,
                layout.pos,
                kernel,
                dynamic,
                heads=heads,
                cu_seqlens=layout.cu_seqlens,
                state=None,
            )
        return out
    history, _ = _Strict.layout.conv_history(x, layout)
    extra = {} if dynamic is None else {"dynamic": dynamic, "heads": heads}
    return _Strict.ops.short_conv(x, history, layout.pos, kernel, **extra)


# ---------------------------------------------------------------- modules ---


class StrictRMSNorm(Inkling2RMSNorm):
    def forward(self, x: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        if _Strict.arith == "v3":  # every v3 RMSNorm is the fixed pair tree (embed norm here)
            return _Strict.model.rmsnorm_tree(
                x, _local(self.weight), eps=self.eps, out_dtype=out_dtype
            )
        return _Strict.ops.rmsnorm(x, _local(self.weight), self.eps, out_dtype)


class StrictShortConv(ShortConv):
    def forward(self, x, positions, dynamic_input=None):
        if self.dynamic:
            dynamic = _Strict.ops.det_linear(_bf16(dynamic_input), _bf16(self.weight_proj))
            return _conv(x, positions, _local(self.static_w), dynamic=dynamic, heads=self.n_heads)
        return _conv(x, positions, _local(self.weight))


class StrictMessageController(MessageController):
    def forward(self, destination, message):
        weights = SimpleNamespace(
            down=_bf16(self.down_weight),
            gain=_bf16(self.gain_weight),
            forget=_bf16(self.forget_weight),
        )
        return _Strict.ops.message_controller(
            destination, message, weights, _Strict.config.norm_eps
        )


class StrictAttention(Inkling2Attention):
    """``StrictInkling2Model._attention`` up to the O projection (Miles applies attn_sconv)."""

    def forward(self, q_in, k_in, v_in, docs):
        ops = _Strict.ops
        layout = layout_of(docs.positions)
        n, H, Hkv, Dh = q_in.shape[0], self.n_heads, self.n_kv_heads, self.head_dim
        q = ops.det_linear(q_in, _bf16(self.wq_du.weight))
        k = ops.det_linear(k_in, _bf16(self.wk_dv.weight))
        v = ops.det_linear(v_in, _bf16(self.wv_dv.weight))
        r = ops.det_linear(q_in, _bf16(self.wr_du.weight))
        gate = ops.det_linear(q_in, _bf16(self.gate_attn.weight))
        sinks = ops.det_linear(q_in, _bf16(self.attn_sink_proj.weight))
        if self.is_local:
            k = _conv(k, docs.positions, _local(self.k_sconv.weight))
            v = _conv(v, docs.positions, _local(self.v_sconv.weight))
            tau = None
        else:
            k_dyn = ops.det_linear(k_in, _bf16(self.k_sconv.weight_proj))
            v_dyn = ops.det_linear(v_in, _bf16(self.v_sconv.weight_proj))
            k = _conv(k, docs.positions, _local(self.k_sconv.static_w), dynamic=k_dyn, heads=Hkv)
            v = _conv(v, docs.positions, _local(self.v_sconv.static_w), dynamic=v_dyn, heads=Hkv)
            tau = layout.tau
        q = ops.l2_clip(
            q.view(n, H, Dh),
            threshold=self.q_l2_clip.threshold,
            scale=_local(self.q_l2_clip.scale),
            output_scale=tau,
        )
        k = ops.l2_clip(k.view(n, Hkv, Dh), threshold=self.k_l2_clip.threshold)
        if _Strict.arith == "v3":
            v = _Strict.model.rmsnorm_tree(v.view(n, Hkv, Dh), None, eps=_V_NORM_EPS)
        else:
            v = ops.rmsnorm(v.view(n, Hkv, Dh), None, _V_NORM_EPS)
        r = ops.l2_clip(
            r.view(n, H, self.d_rel),
            threshold=self.rel_l2_clip.threshold,
            scale=_local(self.rel_l2_clip.scale),
            output_scale=tau,
        )
        rel = ops.relative_logits(r, _local(self.rel_logits_proj.proj))
        extra = {"layout": layout, "fresh_kv": True} if _Strict.arith != "v1" else {}
        # a backend with a fused sink/gate epilogue returns the gated BF16 rows (as forward_full)
        fuse = bool(getattr(_Strict.attention, "fused_sink_gate", False))
        if fuse:
            extra.update(gate=gate, sinks=sinks)
        table, block_size = layout.table_for(_Strict.attention)
        context, lse = _Strict.attention(
            q,
            k,
            v,
            rel,
            layout.pos,
            layout.seg,
            table,
            block_size,
            window=self.window,
            scale=Dh**-0.5,
            # v2's Triton attention reads cu_seqlens from the layout; fresh K/V (no paged cache)
            **extra,
        )
        gated = (
            context if fuse else _Strict.model.apply_attention_sink_gate(context, lse, sinks, gate)
        )
        return ops.det_linear(gated.reshape(n, -1).to(q_in.dtype), _bf16(self.wo_ud.weight))


class StrictMoE(MoE):
    """Strict router; routed rows go through ``StrictRoutedExperts`` (one FSDP unit)."""

    def forward(self, x_TD, *, padding_mask_T=None, aux_loss_denominator=None, **router_kwargs):
        if self.shared_experts is not None or self.router.aux_loss is not None:
            raise NotImplementedError("strict Inkling2 MoE has no shared experts or aux loss")
        ops = _Strict.ops
        router = self.router
        bias = (
            self.expert_bias_E
            if self.expert_bias_E is not None
            else x_TD.new_zeros(self.num_experts)
        )
        ids, weights = ops.route(
            x_TD,
            _bf16(router.gate.weight),
            _local(bias),
            top_k=router.top_k,
            route_scale=router.route_scale,
            select=strict_selection(router),  # Miles routing replay (R3), None when off
        )
        # route() slices its descending sort: make the [T, K] tensors dense for the dispatcher
        ids, weights = ids.contiguous(), weights.contiguous()
        # per-expert route counts straight from the router's ids (no dense [T, E] map)
        counted = ids if padding_mask_T is None else ids[~padding_mask_T]
        if self.training:
            import torch_remat as remat

            if not remat.is_recomputing():
                with torch.no_grad():
                    router.tokens_per_expert_E.add_(
                        torch.bincount(counted.reshape(-1), minlength=self.num_experts).float()
                    )
        counts_E = torch.bincount(ids.reshape(-1), minlength=self.num_experts)
        return self.routed_experts(x_TD, weights, ids, counts_E, padding_mask_T=padding_mask_T)


class StrictRoutedExperts(RoutedExperts):
    """Dispatch with TorchTitan (data movement only), per-row strict expert GEMMs,
    exchange back, then the strict fixed-order combine on the token's own rank."""

    def forward(
        self,
        x_TD,
        topk_scores_TK,
        topk_expert_ids_TK,
        num_local_tokens_per_expert_E,
        *,
        padding_mask_T=None,
    ):
        from torchtitan.distributed.spmd_types import maybe_set_sparse_mesh

        del padding_mask_T
        moe = _Strict.moe
        T, K = topk_expert_ids_TK.shape
        dispatcher = self.token_dispatcher
        routed_RD, tokens_per_local_expert, metadata = dispatcher.dispatch(
            x_TD, topk_scores_TK, topk_expert_ids_TK, num_local_tokens_per_expert_E
        )
        w13 = _local(self.w13.weight)  # [e, 2, F, D]: gate rows, then up rows
        w2 = _local(self.w2.weight)  # [e, D, F]
        act = self.activation_fn
        rows = routed_RD.bfloat16()
        if _Strict.moe_backend == "triton":
            out_RD = _grouped_experts_triton(rows, w13, w2, tokens_per_local_expert, act)
        else:
            out_RD = _grouped_experts_reference(rows, w13, w2, tokens_per_local_expert, act, moe)
        if getattr(dispatcher, "ep_mesh", None) is not None:
            with maybe_set_sparse_mesh():
                out_RD = dispatcher._unpermute(
                    out_RD, metadata.input_shape, metadata.permuted_indices
                )
                out_RD = dispatcher._combine_token_exchange(
                    out_RD, "ep", metadata.input_splits, metadata.output_splits
                )
        # rows are in the stable expert-sorted order of this rank's (token, slot) pairs
        order = torch.argsort(topk_expert_ids_TK.reshape(-1), stable=True)
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(order.numel(), device=order.device)
        rows_TKD = out_RD.index_select(0, inverse).view(T, K, -1)
        return moe.combine_expert_rows(rows_TKD, topk_expert_ids_TK, topk_scores_TK).to(x_TD.dtype)


def _grouped_experts_reference(rows, w13, w2, tokens_per_local_expert, act, moe):
    """v1: ``strict.moe.expert_rows`` per local expert (det GEMM; needs host counts)."""
    outputs, offset = [], 0
    for expert, count in enumerate(tokens_per_local_expert.tolist()):
        if not count:
            continue
        group = rows[offset : offset + count]
        # checkpoint layout: row 2f is gate f, row 2f + 1 is up f (a pure row permutation)
        w13_e = _bf16(w13[expert].transpose(0, 1).reshape(-1, w13.shape[-1]))
        outputs.append(
            moe.expert_rows(
                group, w13_e, _bf16(w2[expert]), gate_cap=act.gate_cap, up_cap=act.up_cap
            )
        )
        offset += count
    return torch.cat(outputs) if outputs else rows.new_zeros((0, rows.shape[-1]))


def _grouped_experts_triton(rows, w13, w2, tokens_per_local_expert, act):
    """v2: ``moe_triton`` grouped GEMMs on the expert-grouped rows; stacked ``w13`` as stored,
    device offsets, no per-expert loop, copy or host sync."""
    mt = _Strict.moe_triton
    offsets = torch.zeros(
        tokens_per_local_expert.numel() + 1, dtype=torch.int32, device=rows.device
    )
    offsets[1:] = torch.cumsum(tokens_per_local_expert, 0).to(torch.int32)
    schedule = mt.expert_block_schedule(offsets, rows.shape[0])
    hidden = mt.grouped_gate_up_act(
        rows,
        _bf16(w13),
        offsets,
        w13_layout="stacked",
        gate_cap=act.gate_cap,
        up_cap=act.up_cap,
        schedule=schedule,
    )
    return mt.grouped_down(hidden, _bf16(w2), offsets, schedule=schedule)


# ------------------------------------------------------------------ ARITH v3 ---


def _gate(controller) -> Any:
    return _Strict.model.GateWeights(
        _bf16(controller.down_weight),
        _bf16(controller.gain_weight),
        _bf16(controller.forget_weight),
    )


class StrictLoopQueries(miles_model.LoopQueries):
    """``module=None`` (v3): the four messages of a core visit in one multi-query read.

    Order as ``StrictInkling2Model._loop_messages``: Q[2c], KV[2c], KV[2c+1], Q[2c+1]
    (Miles' attn, k, v, mlp). Read inside this module's call, where FSDP2 has the
    queries unsharded.
    """

    def forward(self, bank, core_index, module=None):
        if module is not None:
            return super().forward(bank, core_index, module)
        c = 2 * core_index
        queries = [self.queries[c], self.kv_queries[c], self.kv_queries[c + 1], self.queries[c + 1]]
        mixes = _Strict.model.block_attention_residual_multi(bank, None, queries)
        return dict(zip(("attn", "k", "v", "mlp"), mixes, strict=True))


class StrictOutputNormV3(Inkling2RMSNorm):
    """v3 final norm: the output AttnRes read with the norm fused (``_run``'s attn_res.output)."""

    def forward(self, blocks, partial, query):  # type: ignore[override]
        (hidden,) = _Strict.model.block_attention_residual_multi(
            blocks,
            partial,
            [query],
            rmsnorm=True,
            rmsnorm_weights=[_local(self.weight)],
            rmsnorm_eps=self.eps,
        )
        return hidden


class StrictInkling2BlockV3(miles_model.Inkling2Block):
    """``StrictInkling2Model._layer_v3`` over the Miles submodules (already strict-bound).

    Attention, its short conv, the MoE and the MLP short conv are the bound Miles
    modules; the residual update is Miles' own (bit-identical to
    ``update_block_residual_strict``, as under v1/v2).
    """

    def forward(self, blocks, partial, docs, messages=None):
        m = _Strict.model
        multi, blend = m.block_attention_residual_multi, m.blend_rmsnorm
        if self.is_local:
            eps = self.attn_norm.eps
            norms = [_local(self.attn_norm.weight)] * 3
        else:
            eps = self.q_input_norm.eps
            norms = [
                _local(n.weight) for n in (self.q_input_norm, self.k_input_norm, self.v_input_norm)
            ]
        msgs = None
        if messages is not None:
            loop_queries, bank, core_index = messages
            msgs = loop_queries(bank, core_index, None)
        if not blocks and (msgs is not None or not self.is_local):
            raise RuntimeError("v3: only the first (local) layer runs without blocks")
        if msgs is None:
            if not blocks:  # layer 0: the raw partial, normalized
                q_in = k_in = v_in = m.rmsnorm_tree(partial, norms[0], eps=eps)
            elif self.is_local:
                (normed,) = multi(
                    blocks,
                    partial,
                    [self.attn_query()],
                    rmsnorm=True,
                    rmsnorm_weights=[norms[0]],
                    rmsnorm_eps=eps,
                )
                q_in = k_in = v_in = normed
            else:
                query = self.attn_query()
                q_in, k_in, v_in = multi(
                    blocks,
                    partial,
                    [query[0], query[1], query[2]],
                    rmsnorm=True,
                    rmsnorm_weights=norms,
                    rmsnorm_eps=eps,
                )
        else:
            query = self.attn_query()
            if self.is_local:
                (mix,) = multi(blocks, partial, [query])
                streams = [mix, mix, mix]
            else:
                streams = multi(blocks, partial, [query[0], query[1], query[2]])
            q_in, k_in, v_in = (
                blend(stream, msgs[name], _gate(self.controllers[name]), weight, eps=eps)
                for name, stream, weight in zip(("attn", "k", "v"), streams, norms, strict=True)
            )
        attention = self.attn_sconv(self.attn(q_in, k_in, v_in, docs), docs.positions)

        if self.is_block_boundary:
            sources, last, addend = [*blocks, partial], attention, None
        else:
            sources, last, addend = blocks, partial, attention
        mlp_norm = _local(self.mlp_norm.weight)
        if msgs is None:
            (moe_in,) = multi(
                sources,
                last,
                [self.mlp_query()],
                partial_addend=addend,
                rmsnorm=True,
                rmsnorm_weights=[mlp_norm],
                rmsnorm_eps=self.mlp_norm.eps,
            )
        else:
            (mix,) = multi(sources, last, [self.mlp_query()], partial_addend=addend)
            moe_in = blend(
                mix, msgs["mlp"], _gate(self.controllers["mlp"]), mlp_norm, eps=self.mlp_norm.eps
            )
        mlp = self.mlp_sconv(self.feed_forward(moe_in), docs.positions)

        if self.is_block_boundary:
            return [*blocks, partial], (attention.float() + mlp.float()).to(partial.dtype)
        return blocks, (partial.float() + attention.float() + mlp.float()).to(partial.dtype)


def miles_forward_sha256() -> dict[str, str]:
    """The dedented source hashes of the Miles forwards v3 replaces, in this process."""
    fns = {
        "Inkling2Block.forward": miles_model.Inkling2Block.forward,
        "Inkling2Block._attention_inputs": miles_model.Inkling2Block._attention_inputs,
        "Inkling2Model.forward": miles_model.Inkling2Model.forward,
        "LoopQueries.forward": miles_model.LoopQueries.forward,
    }
    return {
        name: hashlib.sha256(textwrap.dedent(inspect.getsource(fn)).encode()).hexdigest()
        for name, fn in fns.items()
    }


def _bind_v3(model) -> None:
    got = miles_forward_sha256()
    if got != MILES_FORWARD_SHA256:
        changed = sorted(k for k in got if got[k] != MILES_FORWARD_SHA256.get(k))
        raise RuntimeError(f"ARITH=v3: Miles forwards differ from the pinned ones: {changed}")
    for module in model.modules():
        if type(module) is miles_model.Inkling2Block:
            module.__class__ = StrictInkling2BlockV3
        elif type(module) is miles_model.LoopQueries:
            module.__class__ = StrictLoopQueries
    if type(model.norm) is not StrictRMSNorm:
        raise RuntimeError("ARITH=v3: the final norm is not the bound strict RMSNorm")
    model.norm.__class__ = StrictOutputNormV3


_SWAPS = (
    (Inkling2RMSNorm, StrictRMSNorm, ("norm",)),
    (ShortConv, StrictShortConv, ("short_conv",)),
    (MessageController, StrictMessageController, ("message_controller",)),
    (Inkling2Attention, StrictAttention, ("dense_linear", "l2_clip", "attention", "sink_gate")),
    (MoE, StrictMoE, ("router",)),
    (RoutedExperts, StrictRoutedExperts, ("experts", "expert_merge")),
)


def bind_layers(model, hf_config, *, backends: dict) -> dict[str, str]:
    """Swap the strict forwards into ``model``; returns group -> implementation id.

    ``backends`` is ``inkling2_strict_env.backend_names()``: the arithmetic contract's GEMM,
    attention and MoE backends. A backend the strict package cannot provide is an error,
    never a silent fallback to another contract.
    """
    import os

    from rl_engine.integrations.common.inkling2_strict_env import GEMM_BACKEND

    groups = dict(NATIVE)
    if not strict_available():
        if backends["arith"] != "v1":
            raise RuntimeError(f"ARITH={backends['arith']} needs the strict model package")
        return groups
    pkg, ops = _Strict.pkg, _Strict.ops
    text = hf_config if isinstance(hf_config, dict) else hf_config.to_dict()
    _Strict.config = pkg.StrictInkling2Config.from_hf(text)
    # strict.ops reads its dense-GEMM backend from the environment: pin it to the contract's
    if os.environ.get(GEMM_BACKEND, backends["gemm"]) != backends["gemm"]:
        raise RuntimeError("GEMM backend override disagrees with backend_names()")
    os.environ[GEMM_BACKEND] = backends["gemm"]
    gemm = ops.gemm_kernel_id() if hasattr(ops, "gemm_kernel_id") else ops.GEMM_KERNEL_ID
    if backends["gemm"] != "det" and not hasattr(ops, "gemm_kernel_id"):
        raise RuntimeError("this strict package has no selectable GEMM backend")
    _Strict.attention = pkg.get_attention_backend(backends["attention"])
    _Strict.attention_name = backends["attention"]
    _Strict.moe_backend = backends["moe"]
    _Strict.arith = backends["arith"]
    if backends["arith"] != "v1":
        strict_arith = importlib.import_module(STRICT_PACKAGE + ".arith")
        if strict_arith.arith_version() != backends["arith"]:
            raise RuntimeError(
                f"the strict package does not see ARITH={backends['arith']} in this process"
            )
    if backends["moe"] == "triton":
        _Strict.moe_triton = importlib.import_module("rl_engine.models.inkling2.moe_triton")
        experts = f"rl_engine.moe_triton.grouped[{_Strict.moe_triton.ARITHMETIC_CONTRACT}]"
    elif backends["moe"] == "reference":
        experts = f"rl_engine.strict.moe.expert_rows[{gemm}]"
    else:
        raise RuntimeError(f"unknown MoE backend {backends['moe']!r}")
    for module in model.modules():
        for native_cls, strict_cls, _ in _SWAPS:
            if type(module) is native_cls:
                module.__class__ = strict_cls
    # the exact functions forward_full calls (the fused *_strict drop-ins in newer packages)
    _Strict.model = importlib.import_module(STRICT_PACKAGE + ".model")
    miles_model.block_attn_res = _Strict.model.block_attention_residual
    if backends["arith"] == "v3":
        _bind_v3(model)
    ids = {
        "norm": "rl_engine.strict.ops.rmsnorm",
        "attn_res": _qualname(_Strict.model.block_attention_residual),
        "dense_linear": gemm,
        "short_conv": "rl_engine.strict.ops.short_conv",
        "l2_clip": "rl_engine.strict.ops.l2_clip",
        "attention": _Strict.attention.kernel_id,
        "sink_gate": _qualname(_Strict.model.apply_attention_sink_gate),
        "message_controller": "rl_engine.strict.ops.message_controller",
        "router": f"rl_engine.strict.ops.route[{gemm}]",
        "experts": experts,
        "expert_merge": "rl_engine.strict.moe.combine_expert_rows",
    }
    if backends["arith"] == "v3":
        m = _Strict.model
        ids["norm"] = _qualname(m.rmsnorm_tree)
        ids["attn_res"] = _qualname(m.block_attention_residual_multi) + "[rmsnorm fused]"
        ids["message_controller"] = _qualname(m.blend_rmsnorm)
    groups.update(ids)
    return groups
