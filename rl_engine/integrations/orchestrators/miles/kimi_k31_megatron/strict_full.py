# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""ARITH ``v4`` trainer seams: the parts of the Miles Kimi-K3.1 forward that ``v3`` leaves native.

=============  ======================================================  ==========================
group          Miles / Megatron call site                              strict arithmetic
=============  ======================================================  ==========================
``gemm``       ``TELinear.forward`` (TE column / row / duplicated:     ``strict_math.strict_linear``
               MLA projections, dense MLP, shared experts, latent
               down / up), ``torch.nn.functional.linear`` (KDA
               projections, LoRA A / B)
``tp_reduce``  TE row-parallel reduction, ``mappings._reduce`` and     ``strict_math.tp_all_reduce``
               ``mappings._reduce_scatter_along_first_dim`` (KDA       / ``tp_reduce_scatter``
               ``out_proj``, vocab-parallel embedding)
``mla``        ``KimiK31DSAAttention._forward_mla``                    the whole block on
                                                                       ``strict_math`` (non-absorbed
                                                                       MLA, FP8 indexer, stable
                                                                       top-2048, tree attention)
``moe``        ``MoELayer.forward`` of the latent-MoE layers           strict router, EP all-gather
                                                                       + all-to-all, exact MXFP4
                                                                       dequant, det-GEMM experts,
                                                                       slot-order combine
``lm_head``    ``LinearCrossEntropyModule.forward`` (logits only)      det-GEMM logits per vocab
                                                                       shard
=============  ======================================================  ==========================

Every strict function only runs once a Kimi-K3/K3.1 model module is loaded (``k31_active``) and
counts a visit in the trainer readback. Under ``v1``-``v3`` (or a ``native`` override) the native
function runs and counts a ``native`` visit, so a run shows which seams it reached.

LoRA: the dense adapters (Miles' native LoRA: ``F.linear`` down / up, ``torch.add(alpha=s)``)
already run on the strict ``gemm`` / ``tp_reduce`` seams, except the KDA ``out_proj`` adapter,
which joins its host before the TP reduce and is added per canonical K slice instead of per rank
(:func:`_hook_unreduced_row_adapter`: same bits at every TP size); the routed-expert adapters are
applied inside the strict MoE block (:func:`_expert_lora`) in the same order. The SGLang seams
follow each layer's order (``full_seams``). Known limits: single-adapter only, no LoRA dropout,
CP > 1 is refused by the MLA block, and backward passes are autograd-correct but not strict.
"""

from __future__ import annotations

import functools
import logging
from typing import Any, Callable

import torch

from rl_engine.integrations.common import kimi_k31_strict_math as sm

logger = logging.getLogger(__name__)

TE_EXT = "megatron.core.extensions.transformer_engine"
MEGATRON_MAPPINGS = "megatron.core.tensor_parallel.mappings"
MEGATRON_MLP = "megatron.core.transformer.mlp"
MEGATRON_MOE_LAYER = "megatron.core.transformer.moe.moe_layer"
MEGATRON_LM_HEAD = "megatron.core.transformer.linear_cross_entropy"
MILES_LORA_LINEAR = "miles.backends.megatron_utils.lora.native.modules.linear"

TARGETS = (
    TE_EXT,
    MEGATRON_MAPPINGS,
    MEGATRON_MLP,
    MEGATRON_MOE_LAYER,
    MEGATRON_LM_HEAD,
    MILES_LORA_LINEAR,
)

_PATCHED = "_rlk_k31_native"
#: on the ``linear_fc2`` of a Megatron ``MLP`` and on the ``A`` of its adapter
_MLP_ROW = "_rlk_mlp_row"
_F_LINEAR_NATIVE = torch.nn.functional.linear


def _binding():
    from . import binding

    return binding


def _backend(op: str) -> str:
    return _binding().state().backend(op)


def _active(op: str) -> bool:
    b = _binding()
    active = b.state().k31_active and b.state().backend(op) != "native"
    if active:
        sm.require_gemm()
    return active


def _visit(op: str, entry: str, *, native: bool = False) -> None:
    st = _binding().state()
    if st.k31_active:
        st.readback.visit(
            op,
            "native" if native else _backend(op),
            None if native else sm_profile(op),
            entry=entry,
        )


@functools.lru_cache(maxsize=None)
def sm_profile(op: str) -> str:
    from rl_engine.integrations.common import kimi_k31_strict_env as env

    return env.profile_id(op, "cuda", env.arith()) or op


# ------------------------------------------------------------------ gemm + tp_reduce: TE linears


def _tp_group(module: Any) -> Any:
    for name in ("tp_group", "_tp_group"):
        group = getattr(module, name, None)
        if group is not None:
            return group
    return None


def _k_sharded(weight: Any) -> bool:
    """Megatron's mark of a row-parallel weight; it is set at TP 1 too."""
    return (
        bool(getattr(weight, "tensor_model_parallel", False))
        and getattr(weight, "partition_dim", -1) == 1
    )


def _strict_te_linear_forward(native: Callable[..., Any]) -> Callable[..., Any]:
    from megatron.core.tensor_parallel.mappings import (
        copy_to_tensor_model_parallel_region,
        gather_from_sequence_parallel_region,
        reduce_from_tensor_model_parallel_region,
        reduce_scatter_to_sequence_parallel_region,
    )

    @functools.wraps(native)
    def forward(self, x: torch.Tensor):
        if not _active("gemm") or getattr(self, "parameters_split", None):
            _visit("gemm", "TELinear", native=True)
            return native(self, x)
        weight = self.weight
        if weight.dtype != torch.bfloat16 or x.dtype != torch.bfloat16:
            _visit("gemm", "TELinear(non-bf16)", native=True)
            return native(self, x)
        mode = getattr(self, "parallel_mode", None)
        sp = bool(getattr(self, "sequence_parallel", False))
        group = _tp_group(self)
        tp = group.size() if group is not None else 1
        if mode == "column" and tp > 1:
            # forward: SP gather or identity; backward: reduce-scatter or all-reduce (Megatron's)
            if sp:
                x = gather_from_sequence_parallel_region(
                    x, tensor_parallel_output_grad=True, group=group
                )
            else:
                x = copy_to_tensor_model_parallel_region(x, group=group)
        if mode != "row" and _k_sharded(weight) and sm.gemm_impl() == "quack":
            raise RuntimeError(f"strict Kimi-K3.1: K-sharded TELinear in parallel_mode {mode!r}")
        mlp_row = mode == "row" and getattr(self, _MLP_ROW, False)
        y = sm.strict_linear(x, weight, slices=sm.row_slices(tp, mlp_row) if mode == "row" else 1)
        if mode == "row" and tp > 1:
            if _active("tp_reduce"):
                y = sm.tp_reduce_scatter(y, group) if sp else sm.tp_all_reduce(y, group)
                _visit("tp_reduce", f"TELinear.row{'.sp' if sp else ''}")
            else:
                y = (
                    reduce_scatter_to_sequence_parallel_region(y, group=group)
                    if sp
                    else reduce_from_tensor_model_parallel_region(y, group=group)
                )
                _visit("tp_reduce", "TELinear.row", native=True)
        bias = getattr(self, "bias", None)
        use_bias = bool(getattr(self, "use_bias", False)) and bias is not None and bias.numel()
        _visit("gemm", f"TELinear.{mode or 'duplicated'}{'.mlp' if mlp_row else ''}")
        if getattr(self, "te_return_bias", False):
            return y, (bias if use_bias else None)
        if use_bias:
            y = y + bias
        return y, None

    setattr(forward, _PATCHED, native)
    return forward


def _hook_te(module: Any) -> None:
    cls = module.TELinear
    if not hasattr(cls.forward, _PATCHED):
        cls.forward = _strict_te_linear_forward(cls.forward)
    # fail closed on the fused norm + linear: K3.1 never builds it, a strict run must not reach it
    fused = getattr(module, "TELayerNormColumnParallelLinear", None)
    if fused is not None and not hasattr(fused.forward, _PATCHED):
        native = fused.forward

        @functools.wraps(native)
        def refuse(self, x, *args, **kwargs):
            if _active("gemm"):
                raise RuntimeError("strict Kimi-K3.1: TELayerNormColumnParallelLinear has no seam")
            return native(self, x, *args, **kwargs)

        setattr(refuse, _PATCHED, native)
        fused.forward = refuse
    _install_f_linear()


# ------------------------------------------------------------------ gemm: torch F.linear


def _f_linear_slices(weight: torch.Tensor) -> int:
    """Canonical K slices of an ``F.linear`` weight. Miles runs two row-parallel GEMMs this way, the
    KDA ``out_proj`` and the ``A`` of a row-parallel adapter, and marks both weights."""
    if sm.gemm_impl() != "quack" or not _k_sharded(weight):
        return 1
    from megatron.core import parallel_state

    tp = int(parallel_state.get_tensor_model_parallel_world_size())
    return sm.row_slices(tp, getattr(weight, _MLP_ROW, False))


def _strict_f_linear(input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None):
    if (
        input.is_cuda
        and input.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.dim() == 2
        and _active("gemm")
    ):
        _visit("gemm", "F.linear.mlp_row_A" if getattr(weight, _MLP_ROW, False) else "F.linear")
        return sm.strict_linear(input, weight, bias, _f_linear_slices(weight))
    return _F_LINEAR_NATIVE(input, weight, bias)


def _install_f_linear() -> None:
    if torch.nn.functional.linear is _strict_f_linear:
        return
    setattr(_strict_f_linear, _PATCHED, _F_LINEAR_NATIVE)
    torch.nn.functional.linear = _strict_f_linear


# ------------------------------------------------------------------ tp_reduce: Megatron mappings


def _hook_mappings(module: Any) -> None:
    native_reduce = module._reduce
    if not hasattr(native_reduce, _PATCHED):

        @functools.wraps(native_reduce)
        def _reduce(input_, group, fp32=False):
            if input_.dtype == torch.bfloat16 and not fp32 and _active("tp_reduce"):
                _visit("tp_reduce", "mappings._reduce")
                return sm.tp_tree_all_reduce(input_, group)
            return native_reduce(input_, group, fp32=fp32)

        setattr(_reduce, _PATCHED, native_reduce)
        module._reduce = _reduce

    native_rs = module._reduce_scatter_along_first_dim
    if not hasattr(native_rs, _PATCHED):

        @functools.wraps(native_rs)
        def _reduce_scatter_along_first_dim(
            input_, group, input_split_sizes=None, use_global_buffer=False
        ):
            if (
                input_.dtype == torch.bfloat16
                and input_split_sizes is None
                and group is not None
                and group.size() > 1
                and _active("tp_reduce")
            ):
                _visit("tp_reduce", "mappings._reduce_scatter_along_first_dim")
                full = sm.tp_tree_all_reduce(input_, group)
                n = full.shape[0] // group.size()
                r = group.rank()
                return full[r * n : (r + 1) * n].contiguous()
            return native_rs(input_, group, input_split_sizes, use_global_buffer)

        setattr(_reduce_scatter_along_first_dim, _PATCHED, native_rs)
        module._reduce_scatter_along_first_dim = _reduce_scatter_along_first_dim


# ------------------------------------------------------------------ mla: the MLA + DSA block


def _mla_dims(attn: Any) -> sm.MLADims:
    ind = attn.indexer
    return sm.MLADims(
        local_heads=attn.local_num_heads,
        qk_nope=attn.qk_nope_head_dim,
        qk_extra=attn.qk_extra_head_dim,
        v_head=attn.v_head_dim,
        kv_lora=attn.kv_lora_rank,
        idx_heads=ind.num_heads,
        idx_dim=ind.head_dim,
        topk=attn.index_topk,
        eps=sm.RMS_EPS,
        idx_eps=sm.INDEXER_K_NORM_EPS,
    )


def make_forward_mla(native: Callable[..., Any]) -> Callable[..., Any]:
    """``KimiK31DSAAttention._forward_mla`` on :mod:`kimi_k31_strict_math`.

    Same order as the rollout seam: q latent + norm, q heads, latent + norm, non-absorbed K / V,
    indexer payload, stable top-2048 over each query's causal key range in its packed segment,
    FP32 tree sparse attention, ``sigmoid(g)`` gate, row-parallel ``o_proj``. The linears are
    called as modules (strict ``gemm`` seam, LoRA adapters apply).
    """

    from megatron.core.tensor_parallel.mappings import copy_to_tensor_model_parallel_region
    from miles_plugins.models.kimi_k3.layers import _linear

    @sm.traced("train_mla")
    @functools.wraps(native)
    def _forward_mla(self, hidden_states: torch.Tensor, packed_seq_params: Any) -> torch.Tensor:
        if not _active("mla"):
            _visit("mla", "_forward_mla", native=True)
            return native(self, hidden_states, packed_seq_params)
        if self.cp_size > 1:
            raise RuntimeError("strict Kimi-K3.1 MLA seam: CP > 1 is not supported")
        assert packed_seq_params is not None and packed_seq_params.qkv_format == "thd"
        assert hidden_states.shape[1] == 1
        d = _mla_dims(self)
        x = hidden_states.squeeze(1)
        t = x.shape[0]
        q_an, q4 = sm.mla_queries(
            x,
            lambda v: _linear(self.q_a_proj, v),
            self.q_a_layernorm.weight,
            lambda v: _linear(self.q_b_proj, v),
            d,
        )
        latent = sm.mla_latent(
            x, lambda v: _linear(self.kv_a_proj_with_mqa, v), self.kv_a_layernorm.weight, d
        )
        # Sum the latent's gradient over TP exactly once. kv_b_proj is called as a module, so its
        # input copy does that for the normalised latent; only the key extra, which bypasses it,
        # needs a copy here. (Miles uses kv_b_proj.weight directly and copies the whole latent.)
        c_n, extra = latent.split([d.kv_lora, latent.shape[1] - d.kv_lora], dim=-1)
        extra = copy_to_tensor_model_parallel_region(extra, group=self.tp_group)
        latent = torch.cat([c_n, extra], dim=-1)
        k_tab, v_tab = sm.mla_expand_kv(latent, lambda v: _linear(self.kv_b_proj, v), d)
        ind = self.indexer
        q8, w_eff, k8, ksc = sm.indexer_payload(
            q_an,
            x,
            ind.wq_b.weight,
            ind.wk.weight,
            ind.k_norm.weight,
            ind.k_norm.bias,
            ind.weights_proj.weight,
            d,
        )
        cu = packed_seq_params.cu_seqlens_q.to(torch.int64)
        pos = torch.arange(t, device=x.device)
        seg = torch.searchsorted(cu, pos, right=True) - 1
        starts = cu[seg]
        ends = pos + 1
        with torch.no_grad():
            local = sm.select_topk(q8, w_eff, k8, ksc, starts, ends, d.topk)
            idx = torch.where(local >= 0, local + starts[:, None].to(local.dtype), local)
        # the seam selects by itself, not through get_dsa_topk_fn
        _visit("dsa_topk", "_forward_mla")
        o = sm.sparse_attention_autograd(q4, k_tab, v_tab, idx, scale=d.scale)
        gp = _linear(self.g_proj, hidden_states).reshape(t, -1)
        gated = sm.mla_gated_output(o, gp, d)
        out = _linear(self.o_proj, gated.reshape(t, 1, -1))
        _visit("mla", "_forward_mla")
        return out

    setattr(_forward_mla, _PATCHED, native)
    return _forward_mla


def hook_k31_model(module: Any) -> None:
    cls = getattr(module, "KimiK31DSAAttention", None)
    if cls is not None and not hasattr(cls._forward_mla, _PATCHED):
        cls._forward_mla = make_forward_mla(cls._forward_mla)


# ------------------------------------------------------------------ moe: latent-MoE block


@sm.traced("train_expert_weights")
def _expert_weights(experts: Any, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """BF16 ``(w1, w3, w2)`` of local expert ``i`` from Miles' frozen MXFP4 grouped linears
    (``weight{i}`` = ``[rows, cols/2 packed | cols/32 E8M0]`` uint8) or BF16 weights."""

    def weight(linear: Any) -> torch.Tensor:
        w = getattr(linear, f"weight{i}")
        if w.dtype == torch.uint8:
            cols = w.shape[1] * 32 // 17
            half = cols // 2
            return sm.dequant_mxfp4(w[:, :half], w[:, half : half + cols // 32], cols)
        return w.detach().to(torch.bfloat16)

    w13 = weight(experts.linear_fc1)
    w2 = weight(experts.linear_fc2)
    half = w13.shape[0] // 2
    return w13[:half], w13[half:], w2


#: experts whose BF16 weights exist at once in :func:`_grouped_experts` (66 MB each)
EXPERT_CHUNK = 32


def _stacked_weights(linear: Any, experts: list[int]) -> torch.Tensor:
    """BF16 ``[G, rows, cols]`` of the listed local experts of a grouped linear."""
    raw = torch.stack([getattr(linear, f"weight{i}").detach() for i in experts])
    if raw.dtype != torch.uint8:
        return raw.to(torch.bfloat16)
    cols = raw.shape[2] * 32 // 17
    half = cols // 2
    index = torch.arange(len(experts), device=raw.device)
    return sm.dequant_mxfp4_experts(raw[..., :half], raw[..., half:], index, cols)


def _grouped_experts(
    experts: Any, x: torch.Tensor, ids: torch.Tensor, lo: int, hi: int, out: torch.Tensor
) -> None:
    """The per-expert loop of ``make_moe_forward`` in a few grouped calls per layer: fills
    ``out [t, k, latent]`` for the experts ``[lo, hi)`` with the same bits."""
    active, tok, slot, counts = sm.expert_groups(ids, lo, hi)
    if not counts:
        return
    names = active.tolist()
    chunks = [counts[a : a + EXPERT_CHUNK] for a in range(0, len(counts), EXPERT_CHUNK)]
    sizes = [sum(c) for c in chunks]
    rows = sm._TakeRowsFn.apply(x, tok, slot, ids.shape[1])
    done = 0
    for size, xc, tc, sc in zip(chunks, rows.split(sizes), tok.split(sizes), slot.split(sizes)):
        mine = names[done : done + len(size)]
        group = torch.repeat_interleave(
            torch.arange(len(size), dtype=torch.int32, device=x.device),
            torch.tensor(size, device=x.device),
            output_size=xc.shape[0],
        )
        o = sm.expert_mlp_grouped(
            xc, group, size,
            functools.partial(_stacked_weights, experts.linear_fc1, mine),
            functools.partial(_stacked_weights, experts.linear_fc2, mine),
            sm.SITU_BETA, sm.SITU_LINEAR_BETA,
            _expert_lora(experts, active[done : done + len(size)]),
        )  # fmt: skip
        out.index_put_((tc, sc), o)
        done += len(size)


def _expert_lora(experts: Any, i: int | torch.Tensor) -> sm.ExpertLoRA | None:
    """Local expert ``i``'s (or, for a tensor of experts, their stacked) routed-expert LoRA from
    Miles' grouped adapters (``lora_fc1_adapter``: shared ``w1_A / w3_A``, per-expert ``w1_B /
    w3_B``; ``lora_fc2_adapter``: per-expert ``w2_A``, shared ``w2_B``), or ``None`` without
    adapters. The strict block replaces the grouped linears' forwards, so it applies them itself."""
    fc1 = getattr(experts, "lora_fc1_adapter", None)
    fc2 = getattr(experts, "lora_fc2_adapter", None)
    if fc1 is None and fc2 is None:
        return None
    for adapter in (fc1, fc2):
        if adapter is None:
            continue
        if not hasattr(adapter, "context"):
            raise RuntimeError("strict Kimi-K3.1 moe: multi-LoRA expert adapters are not supported")
        if adapter.context.lora.dropout and experts.training:
            raise RuntimeError("strict Kimi-K3.1 moe: LoRA dropout is not supported")
    scale = float(next(a for a in (fc1, fc2) if a is not None).context.lora.scale)
    lora = sm.ExpertLoRA(scale=scale)
    if fc1 is not None:
        lora.a13 = torch.cat([fc1.w1_A, fc1.w3_A], dim=0)
        lora.b1, lora.b3 = fc1.w1_B[i], fc1.w3_B[i]
    if fc2 is not None:
        lora.a2, lora.b2 = fc2.w2_A[i], fc2.w2_B
    return lora


def _ep_max_tokens(t: int, group: Any, device: Any) -> int:
    """The largest token count in the EP group."""
    import torch.distributed as dist

    n = torch.tensor([t], dtype=torch.int64, device=device)
    dist.all_reduce(n, op=dist.ReduceOp.MAX, group=group)
    return int(n.item())


def _pad_ep_rows(
    x: torch.Tensor, ids: torch.Tensor, rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad ``x [t, latent]`` with zero rows and ``ids [t, k]`` with expert -1 to ``rows``.
    No rank owns expert -1 (``expert_plan`` skips it), so experts see the same rows as before."""
    extra = rows - x.shape[0]
    if extra == 0:
        return x, ids
    pad = torch.nn.functional.pad
    return pad(x, (0, 0, 0, extra)), pad(ids, (0, 0, 0, extra), value=-1)


def make_moe_forward(native: Callable[..., Any]) -> Callable[..., Any]:
    import torch.distributed as dist
    import torch.distributed.nn.functional as dnn

    @sm.traced("train_moe")
    @functools.wraps(native)
    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any):
        if not getattr(self.config, "moe_latent_size", None) or not _active("moe"):
            if _binding().state().k31_active:
                _visit("moe", "MoELayer.forward", native=True)
            return native(self, hidden_states, *args, **kwargs)
        shape = hidden_states.shape
        hidden = shape[-1]
        x = hidden_states.reshape(-1, hidden)
        t = x.shape[0]
        cfg = self.config
        scaling = float(getattr(cfg, "moe_router_topk_scaling_factor", None) or 1.0)
        router = self.router
        # the native router still runs: it pops Miles' R3 replay stream for this layer, and its
        # routing map is kept only as a diagnostic (strict ids are recomputed below)
        with torch.no_grad():
            _probs, native_map = self.route(
                hidden_states,
                kwargs.get("padding_mask"),
                kwargs.get("input_ids"),
                kwargs.get("packed_seq_params"),
            )
        w, ids, _logits = sm.route_autograd(x, router.weight, router.expert_bias, scaling)
        with torch.no_grad():
            own = torch.zeros_like(native_map, dtype=torch.bool).reshape(t, -1)
            own.scatter_(1, ids.long(), True)
            differ = int((own != native_map.reshape(t, -1)).any(-1).sum())
        st = _binding().state()
        st.readback.audit("moe_router_vs_native_map", tokens=t, mismatched=differ, max_abs=0.0)

        x_lat, _ = self.fc1_latent_proj(x)  # strict gemm seam (duplicated linear)
        group = self.ep_group
        ep = dist.get_world_size(group)
        rank = dist.get_rank(group)
        n_exp = cfg.num_moe_experts
        per = n_exp // ep
        lo, hi = rank * per, (rank + 1) * per
        if ep > 1:
            # one EP group can span data-parallel halves whose micro-batches were padded to
            # different lengths (TP4 x EP8), and these collectives need equal shapes
            t_ep = _ep_max_tokens(t, group, x.device)
            x_ep, ids_ep = _pad_ep_rows(x_lat, ids, t_ep)
            x_all = torch.cat(dnn.all_gather(x_ep.contiguous(), group=group), dim=0)
            ids_parts = [torch.empty_like(ids_ep) for _ in range(ep)]
            dist.all_gather(ids_parts, ids_ep.contiguous(), group=group)
            ids_all = torch.cat(ids_parts, dim=0)
        else:
            x_all, ids_all = x_lat, ids
        out_local = x_all.new_zeros((ids_all.shape[0], ids_all.shape[1], x_all.shape[1]))
        experts = self.experts
        # det_gemm's grouped kernel needs whole row tiles per expert: v4 keeps the loop
        grouped = sm.gemm_impl() == "quack"
        if grouped:
            _grouped_experts(experts, x_all, ids_all, lo, hi, out_local)
        for e, tok, slot in [] if grouped else sm.expert_plan(ids_all, lo, hi):
            w1, w3, w2 = _expert_weights(experts, e - lo)
            tok_d, slot_d = tok.to(x_all.device), slot.to(x_all.device)
            o = sm.expert_mlp(
                x_all[tok_d], w1, w3, w2, sm.SITU_BETA, sm.SITU_LINEAR_BETA,
                _expert_lora(experts, e - lo),
            )  # fmt: skip
            out_local.index_put_((tok_d, slot_d), o)
        if ep > 1:
            recv = torch.empty_like(out_local)
            recv = dnn.all_to_all_single(recv, out_local.contiguous(), group=group)
            recv = recv.view(ep, t_ep, ids.shape[1], -1)[:, :t]
            owner = (ids.long() // per).clamp(max=ep - 1)
            mine = (
                recv.permute(1, 2, 0, 3)
                .gather(2, owner[:, :, None, None].expand(-1, -1, 1, recv.shape[-1]))
                .squeeze(2)
            )
        else:
            mine = out_local
        comb = sm.combine_slots(mine, w)
        rn = sm.canonical_rmsnorm(comb, self.routed_expert_norm.weight, sm.RMS_EPS)
        up, _ = self.fc2_latent_proj(rn)
        shared = self.shared_experts_compute(hidden_states)
        out = up.reshape(shape) + shared.reshape(shape)
        _visit("moe", "MoELayer.forward")
        return out, None

    setattr(forward, _PATCHED, native)
    return forward


def _hook_moe_layer(module: Any) -> None:
    cls = module.MoELayer
    if not hasattr(cls.forward, _PATCHED):
        cls.forward = make_moe_forward(cls.forward)


# ------------------------------------------------------------------ lm_head


def _hook_lm_head(module: Any) -> None:
    from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region

    cls = module.LinearCrossEntropyModule
    native = cls.forward
    if hasattr(native, _PATCHED):
        return

    @functools.wraps(native)
    def forward(
        self, input_, weight=None, runtime_gather_output=None, output_cross_entropy_loss=False, **kw
    ):
        if output_cross_entropy_loss or not _active("lm_head"):
            if _binding().state().k31_active:
                _visit("lm_head", "LinearCrossEntropyModule", native=True)
            return native(
                self, input_, weight, runtime_gather_output, output_cross_entropy_loss, **kw
            )
        w = self.weight if weight is None else weight
        gather = self.gather_output if runtime_gather_output is None else runtime_gather_output
        if gather:
            raise RuntimeError("strict Kimi-K3.1 lm_head: gathered logits are not supported")
        x = input_
        group = self.tp_group
        if self.sequence_parallel and group.size() > 1:
            x = gather_from_sequence_parallel_region(
                x, tensor_parallel_output_grad=True, group=group
            )
        elif group.size() > 1:
            from megatron.core.tensor_parallel.mappings import copy_to_tensor_model_parallel_region

            x = copy_to_tensor_model_parallel_region(x, group=group)
        y = sm.strict_linear(x, w)
        _visit("lm_head", "LinearCrossEntropyModule")
        return y, None

    setattr(forward, _PATCHED, native)
    cls.forward = forward


# ------------------------------------------------------------------ gemm: MLP rows, row LoRA


def _hook_mlp(module: Any) -> None:
    """Mark the ``linear_fc2`` of every ``MLP`` (dense MLP, shared experts): its K slices are
    :func:`strict_math.mlp_row_slices`. The routed experts are grouped linears, not an ``MLP``."""
    cls = module.MLP
    native = cls.__init__
    if hasattr(native, _PATCHED):
        return

    @functools.wraps(native)
    def __init__(self, *args, **kwargs):
        native(self, *args, **kwargs)
        setattr(self.linear_fc2, _MLP_ROW, True)

    setattr(__init__, _PATCHED, native)
    cls.__init__ = __init__


def _hook_mlp_row_adapter(module: Any) -> None:
    """The ``A`` of an MLP row's adapter runs through ``F.linear``, which sees the weight only: mark
    the weight when Miles binds the adapter to its host."""
    cls = module.LoRALinear
    native = cls.bind_host
    if hasattr(vars(cls).get("bind_host"), _PATCHED):
        return

    @functools.wraps(native)
    def bind_host(self, host):
        native(self, host)
        if getattr(host, _MLP_ROW, False):
            a = getattr(self, f"{self.param_prefix}_A")
            if not _k_sharded(a):
                raise RuntimeError("strict Kimi-K3.1 LoRA: an MLP row's A is not marked as sharded")
            setattr(a, _MLP_ROW, True)

    setattr(bind_host, _PATCHED, native)
    cls.bind_host = bind_host


def _hook_miles_lora(module: Any) -> None:
    _hook_mlp_row_adapter(module)
    _hook_unreduced_row_adapter(module)


def _hook_unreduced_row_adapter(module: Any) -> None:
    """``LoRAUnreducedRowLinear`` (KDA ``out_proj``) rounds ``base + delta`` once per TP rank, so
    its bits follow the TP size. Miles calls ``bind_host`` right after it made the adapter part of
    the host's forward: wrap that forward with the TP-independent order."""
    cls = module.LoRAUnreducedRowLinear
    native_bind = cls.bind_host
    # its own method only: an inherited, already hooked LoRALinear.bind_host is not this hook
    if hasattr(vars(cls).get("bind_host"), _PATCHED):
        return

    @functools.wraps(native_bind)
    def bind_host(self, host):
        native_bind(self, host)
        composed = host.forward

        def forward(x, *args, **kwargs):
            w = host.weight
            if (
                x.dtype != torch.bfloat16
                or w.dtype != torch.bfloat16
                or args
                or kwargs
                or not _active("gemm")
            ):
                return composed(x, *args, **kwargs)
            if getattr(host, "bias", None) is not None:
                raise RuntimeError("strict Kimi-K3.1 LoRA: out_proj with a bias is not supported")
            lora = self.context.lora
            if lora.dropout and host.training:
                raise RuntimeError("strict Kimi-K3.1 LoRA: dropout is not supported")
            _visit("gemm", "LoRAUnreducedRowLinear")
            return sm.row_lora_partial(
                x,
                w,
                getattr(self, f"{self.param_prefix}_A"),
                getattr(self, f"{self.param_prefix}_B"),
                float(lora.scale),
                int(self.context.tp_size),
            )

        setattr(forward, _PATCHED, composed)
        host.forward = forward

    setattr(bind_host, _PATCHED, native_bind)
    cls.bind_host = bind_host


HOOKS: dict[str, Callable[[Any], None]] = {
    TE_EXT: _hook_te,
    MEGATRON_MAPPINGS: _hook_mappings,
    MEGATRON_MLP: _hook_mlp,
    MEGATRON_MOE_LAYER: _hook_moe_layer,
    MEGATRON_LM_HEAD: _hook_lm_head,
    MILES_LORA_LINEAR: _hook_miles_lora,
}

__all__ = ["HOOKS", "TARGETS", "hook_k31_model", "make_forward_mla", "make_moe_forward"]
