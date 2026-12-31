# SPDX-License-Identifier: Apache-2.0
"""INK-56 strict Inkling 2 Mini text model: one forward for training and inference.

``forward_full`` runs a packed training sequence (positions restart at 0 at
every document, as in Miles). ``prefill_chunk`` and ``decode_step`` run
inference sequences against per-visit paged KV buffers and conv histories.
All three call the same ``_run`` with the same operators and reduction
order; they differ only in where K/V and conv history rows come from. Every
operator is row-invariant (see ``ops.py``, ``attention.py``, ``moe.py``), so
a token's selected logprob is bitwise the same in every mode, batch, packing
and chunking.

Semantics follow Miles' TorchTitan model (``Inkling2Model`` /
``Inkling2Block`` / ``Inkling2Attention``): 24 physical layers, 48 visits
(prelude 0-5, core 6-17 three times, coda 18-23); passes 2 and 3 restart from
the prelude state with the previous pass's last core block and final partial
as the message bank; Block Attention Residual mixing without query
pre-scaling; rank-64 message controllers; per-token sink and output gate.

``mutation`` (diagnostics only, INK-43..53 ablations): every operator call goes
through ``ctx.call(site, visit, fn, *args, **kwargs)``. With ``mutation=None``
that is exactly ``fn(*args, **kwargs)``; otherwise ``mutation(site, visit, fn,
*args, **kwargs)`` runs instead and may change arguments, the function or the
result. ``visit`` is the logical visit (``None`` for the output mix and the LM
head). An optional ``mutation.pass_order`` (distinct pass indices) executes the
core passes in another order or count. A mutated forward records every visit
with ``fallback="diagnostic_mutation"`` and ``evidence["mutated"] = True``, so
it can never pass as ``fallback_free`` strict evidence.
Sites: ``visit`` (one whole ``_layer``), ``attn_res.input.{i}``,
``attn_res.mlp``, ``attn_res.message.{attn,k,v,mlp}``, ``attn_res.output``,
``message_controller.{attn,k,v,mlp}``, ``linear.{wq,wk,wv,wr,gate,sink,
k_sconv_proj,v_sconv_proj,wo}``, ``conv_history.{k,v,attn,mlp}``,
``short_conv.{k,v,attn,mlp}``, ``l2_clip.{q,k,r}``, ``rmsnorm.v``,
``relative_logits``, ``attention``, ``sink_gate``, ``route``, ``moe``,
``block_residual``, ``lm_head``.
"""

from __future__ import annotations

import functools
import subprocess
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

# Fused Triton kernels of ink56-ops-kernels, forward bit-identical to the eager references.
from rl_engine.models.inkling2.attn_res_mix import (
    block_attention_residual_multi_strict as block_attention_residual_multi,
)
from rl_engine.models.inkling2.attn_res_mix import (
    block_attention_residual_strict as block_attention_residual,
)
from rl_engine.models.inkling2.expert_merge import (
    update_block_residual_strict as update_block_residual,
)
from rl_engine.models.inkling2.message_gates import GateWeights
from rl_engine.models.inkling2.message_gates import (
    blend_cross_pass_message_rmsnorm_strict as blend_rmsnorm,
)
from rl_engine.models.inkling2.message_gates import (
    blend_cross_pass_messages_rmsnorm_strict as blend_rmsnorms,
)
from rl_engine.models.inkling2.norm_clip import inkling_rmsnorm_tree_strict as rmsnorm_tree
from rl_engine.models.inkling2.sink_gate import (
    apply_attention_sink_gate_strict as apply_attention_sink_gate,
)
from rl_engine.runtime.provenance.inkling2 import VisitEvidence, read_topology

from .arith import arith_version, backend_names
from .attention import get_attention_backend
from .cache import PagedSequenceCache, StrictCache, StrictKVPool, StrictSequenceState
from .config import StrictInkling2Config, Visit
from .layout import (
    StrictLayout,
    cached_layout,
    conv_history,
    debug_checks,
    decode_layout,
    full_layout,
)
from .moe import get_moe_backend
from .ops import (
    PackedWeights,
    det_linear,
    det_linear_multi,
    gemm_kernel_id,
    l2_clip,
    lm_head_logits,
    message_controller,
    relative_logits,
    rmsnorm,
    route,
    selected_logprob,
    short_conv,
)
from .parallel import TensorParallel, check_shard, shard_config
from .weights import LayerWeights, StrictInkling2Weights

BACKEND_ID = "rl_engine.inkling2.strict"
_V_NORM_EPS = 1e-6
MUTATION_FALLBACK = "diagnostic_mutation"
_LOGIT_ROWS = 1024
_SIDE_STREAM_ROWS = 512  # a larger batch already fills the GPU


@dataclass
class StrictForwardOutput:
    hidden: torch.Tensor  # [N, D] BF16 final-norm hidden
    routes: torch.Tensor  # [N, visits, top_k] expert IDs, selection order
    evidence: dict[str, Any]
    logprob: torch.Tensor | None = None  # [N] FP32 selected-token logprob
    logits: torch.Tensor | None = None  # [N, valid_vocab] FP32 capped logits
    trace: dict[str, Any] | None = None
    captures: dict[int, torch.Tensor] = field(default_factory=dict)


class _ForwardContext:
    def __init__(self, layout, cache, trace, capture, recorder, evidence, mutation=None) -> None:
        self.layout: StrictLayout = layout
        self.cache: StrictCache | None = cache
        self.evidence: VisitEvidence = evidence
        self.trace = trace
        self.capture = capture
        self.recorder = recorder
        self.routes: list[torch.Tensor] = []
        self.captures: dict[int, torch.Tensor] = {}
        self.slots: dict[int, tuple[torch.Tensor, int, torch.Tensor]] = {}
        self.v2 = False
        self.v3 = False
        self.attention: Callable[..., Any] = None  # type: ignore[assignment]
        self.moe: Callable[..., Any] = None  # type: ignore[assignment]
        self.kernel_id = ""
        self.overrides: list[str] = []
        self.mutation = mutation
        self.side_stream: torch.cuda.Stream | None = None  # see StrictInkling2Model.side_stream

    def call(self, site: str, visit: int | None, fn: Callable[..., Any], *args, **kwargs):
        """Run ``fn`` at a named site; a mutation may replace the call (diagnostics only)."""
        if self.mutation is None:
            return fn(*args, **kwargs)
        return self.mutation(site, visit, fn, *args, **kwargs)


def _triton_version() -> str:
    import triton

    return str(triton.__version__)


@functools.lru_cache(maxsize=None)
def _ptxas_build(path: str) -> str:
    """The ``Build`` line of ``ptxas --version``, e.g. ``cuda_13.0.r13.0/compiler.36424714_0``."""
    try:
        out = subprocess.check_output([path, "--version"], stderr=subprocess.STDOUT, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    lines = [ln.strip() for ln in out.decode("utf-8", "replace").splitlines() if ln.strip()]
    build = [ln for ln in lines if ln.startswith("Build ")]
    return build[-1][len("Build ") :] if build else (lines[-1] if lines else "unknown")


def _ptxas_version(device: torch.device) -> str:
    """The ptxas build Triton assembles with for ``device``, read at every forward.

    The same PTX assembles to different bits under two ptxas builds (Triton's
    bundled ``ptxas-blackwell`` vs CUDA's, which ``flashinfer.triton`` selects
    through ``TRITON_PTXAS_BLACKWELL_PATH``), so the build is part of the
    kernel id. Only the build string is recorded, never the path.
    """
    if device.type != "cuda" or torch.version.hip is not None:
        return "none"
    try:
        from triton.backends.nvidia.compiler import get_ptxas
    except ImportError:
        return "unknown"
    major, minor = torch.cuda.get_device_capability(device)
    try:
        path = get_ptxas(major * 10 + minor).path
    except Exception:  # noqa: BLE001 - a missing tool is recorded, not raised
        return "unknown"
    return _ptxas_build(path)


class StrictInkling2Model:
    """Framework-free strict Inkling 2 Mini text decoder."""

    def __init__(
        self,
        weights: StrictInkling2Weights,
        *,
        attention_backend: str | None = None,
        moe_backend: str | None = None,
        parallel: TensorParallel | None = None,
    ) -> None:
        """``attention_backend`` / ``moe_backend`` pin a backend; ``None`` (default)
        follows ``RL_KERNEL_INKLING2_ARITH`` (and its per-operator overrides) at
        every forward, so the trainer and the engine switch together.

        ``parallel``: ``weights`` are one rank's share (:mod:`.parallel`), and so are the KV
        buffers and k/v convolution states of its caches (``cache_config``). Every rank calls
        the same forwards with the same rows. Inference only."""
        self.weights = weights
        self.parallel = parallel
        self.packed_q: PackedWeights | None = None
        # An engine may set a second stream. A captured decode batch then computes V and the
        # relative logits of a visit on it, beside K: neither reads the other's output, and
        # a small batch leaves most of the GPU idle. Same kernels, so the same bits.
        self.side_stream: torch.cuda.Stream | None = None
        self.config: StrictInkling2Config = weights.config
        # the head counts this process computes and caches; ``config`` is always the whole model
        self.cache_config = self.config
        if parallel is not None:
            self.cache_config = shard_config(self.config, parallel.size)
            check_shard(weights, parallel.size)
        self.device = weights.embed.device
        self.attention_backend = attention_backend
        self.moe_backend = moe_backend
        groups = {} if parallel is None else {"tp": parallel.group}
        self._topology = read_topology(self.device, groups, platform="cuda")

    def pack_query_projections(self) -> None:
        """Hold each layer's ``[wq, wr, gate, sink]`` concatenated instead of per visit.

        Only for an engine that calls :meth:`refresh_packed_weights` after every
        weight update; the same values, so the same bits.
        """
        self.packed_q = PackedWeights(
            [[lw.wq, lw.wr, lw.gate, lw.sink] for lw in self.weights.layers]
        )

    def refresh_packed_weights(self) -> None:
        if self.packed_q is not None:
            self.packed_q.refresh()

    def _backends(self) -> tuple[str, Callable[..., Any], Callable[..., Any], str, list[str]]:
        """(arith, attention backend, MoE backend, kernel id, overrides) for one forward.

        Names come from the env contract (``arith.backend_names``). A per-op env
        override or a backend pinned in the constructor that differs from the
        contract is listed in ``overrides``; it is recorded as a fallback.
        """
        names = backend_names()
        version, overrides = names["arith"], list(names["overrides"])
        for op, pinned in (("attention", self.attention_backend), ("moe", self.moe_backend)):
            if pinned and pinned != names[op]:
                names[op] = pinned
                overrides.append(f"{op}={pinned}")
        attention = get_attention_backend(names["attention"])
        moe = get_moe_backend(names["moe"])
        kernel_id = ";".join(
            (
                f"arith={version}",
                # Compiled arithmetic depends on the Triton version and the ptxas
                # build (and the GPU architecture, recorded in the evidence
                # topology): runs on two toolchains are not bit-comparable.
                f"triton={_triton_version()}",
                f"ptxas={_ptxas_version(self.device)}",
                f"attention={attention.kernel_id}",  # type: ignore[attr-defined]
                f"moe={moe.kernel_id}",  # type: ignore[attr-defined]
                f"gemm={gemm_kernel_id()}",
            )
        )
        return version, attention, moe, kernel_id, overrides

    @property
    def kernel_id(self) -> str:
        """Arithmetic version and backends a forward started now would use."""
        return self._backends()[3]

    # ------------------------------------------------------------- sub-blocks
    def _conv(self, ctx: _ForwardContext, visit: Visit, stream: str, x, kernel, **dyn):
        layout, cache = ctx.layout, ctx.cache
        if ctx.v2 and cache is not None and hasattr(cache, "conv_state_ref"):
            # The engine's state pool is read and rewritten in place: no gather, no scatter.
            ref = cache.conv_state_ref(visit.logical, stream)
            if ref is not None:
                return self._conv_in_place(ctx, visit, stream, x, kernel, ref, **dyn)
        state = None if cache is None else cache.conv_state(visit.logical, stream)
        if ctx.v2:
            # WS1 packed short convolution: no per-row history gather.
            from rl_engine.models.inkling2.short_conv_triton import (
                inkling_dynamic_conv_with_coefficients,
                inkling_short_conv,
            )

            if dyn:
                out, next_state = ctx.call(
                    f"short_conv.{stream}",
                    visit.logical,
                    inkling_dynamic_conv_with_coefficients,
                    x,
                    layout.pos,
                    kernel,
                    dyn["dynamic"],
                    heads=dyn["heads"],
                    cu_seqlens=layout.cu_seqlens,
                    state=state,
                )
            else:
                out, next_state = ctx.call(
                    f"short_conv.{stream}",
                    visit.logical,
                    inkling_short_conv,
                    x,
                    layout.pos,
                    kernel,
                    cu_seqlens=layout.cu_seqlens,
                    state=state,
                )
            if cache is not None:
                cache.set_conv_state(visit.logical, stream, next_state)
            return out
        history, new_state = ctx.call(
            f"conv_history.{stream}", visit.logical, conv_history, x, layout, state
        )
        if cache is not None:
            cache.set_conv_state(
                visit.logical, stream, new_state.view(layout.num_segments, layout.taps, -1)
            )
        return ctx.call(
            f"short_conv.{stream}", visit.logical, short_conv, x, history, layout.pos, kernel, **dyn
        )

    def _conv_kv(self, ctx: _ForwardContext, visit: Visit, k, v, k_kernel, v_kernel, **kw):
        """The k and v convolutions of one visit: one launch pair when the engine's state pools
        can be addressed in place (and no diagnostic mutation wraps the call), else two calls."""
        cache = ctx.cache
        if (
            ctx.v2
            and ctx.mutation is None
            and cache is not None
            and hasattr(cache, "conv_state_ref")
        ):
            refs = (
                cache.conv_state_ref(visit.logical, "k"),
                cache.conv_state_ref(visit.logical, "v"),
            )
            if refs[0] is not None and refs[1] is not None and refs[0][1] is refs[1][1]:
                from rl_engine.models.inkling2.short_conv_triton import (
                    inkling_dynamic_conv_with_coefficients_indexed_pair,
                    inkling_short_conv_indexed_pair,
                )

                layout = ctx.layout
                if kw:
                    return inkling_dynamic_conv_with_coefficients_indexed_pair(
                        (k, v),
                        layout.pos,
                        (k_kernel, v_kernel),
                        kw["dyn"],
                        heads=kw["heads"],
                        cu_seqlens=layout.cu_seqlens,
                        state_refs=refs,
                    )
                return inkling_short_conv_indexed_pair(
                    (k, v),
                    layout.pos,
                    (k_kernel, v_kernel),
                    cu_seqlens=layout.cu_seqlens,
                    state_refs=refs,
                )
        if kw:
            k_dyn, v_dyn = kw["dyn"]
            k = self._conv(ctx, visit, "k", k, k_kernel, dynamic=k_dyn, heads=kw["heads"])
            v = self._conv(ctx, visit, "v", v, v_kernel, dynamic=v_dyn, heads=kw["heads"])
            return k, v
        return (
            self._conv(ctx, visit, "k", k, k_kernel),
            self._conv(ctx, visit, "v", v, v_kernel),
        )

    def _conv_in_place(self, ctx: _ForwardContext, visit, stream, x, kernel, ref, **dyn):
        from rl_engine.models.inkling2.short_conv_triton import (
            inkling_dynamic_conv_with_coefficients_indexed,
            inkling_short_conv_indexed,
        )

        layout = ctx.layout
        if dyn:
            return ctx.call(
                f"short_conv.{stream}",
                visit.logical,
                inkling_dynamic_conv_with_coefficients_indexed,
                x,
                layout.pos,
                kernel,
                dyn["dynamic"],
                heads=dyn["heads"],
                cu_seqlens=layout.cu_seqlens,
                state_ref=ref,
            )
        return ctx.call(
            f"short_conv.{stream}",
            visit.logical,
            inkling_short_conv_indexed,
            x,
            layout.pos,
            kernel,
            cu_seqlens=layout.cu_seqlens,
            state_ref=ref,
        )

    def _kv(self, ctx: _ForwardContext, visit: Visit, k, v):
        layout, cache = ctx.layout, ctx.cache
        if cache is None:
            table, block = layout.table_for(ctx.attention)
            return k, v, table, block
        table, block = cache.block_table(visit.logical)
        # Visits share one or two tables (full / local): compute their slots once per forward.
        # Keyed on the table object itself (kept alive in the entry), never on an address.
        hit = ctx.slots.get(id(table))
        if hit is not None and hit[0] is table and hit[1] == block:
            slots = hit[2]
        else:
            slots = table[layout.seg, layout.pos // block].long() * block + layout.pos % block
            ctx.slots[id(table)] = (table, block, slots)
        k_buf, v_buf = cache.kv_buffers(visit.logical)
        from rl_engine.backends.shared.triton.inkling2_ws1.kv_store import kv_store

        if not kv_store(k_buf, v_buf, slots, k, v):
            k_buf[slots] = k
            v_buf[slots] = v
        return k_buf, v_buf, table, block

    def _attention(self, ctx, visit: Visit, lw: LayerWeights, q_in, k_in, v_in):
        cfg, layout = self.config, ctx.layout
        heads = self.cache_config
        n, H, Hkv, Dh = q_in.shape[0], heads.n_heads, heads.n_kv_heads, cfg.head_dim
        j = visit.logical

        def linear(name, x, weight):
            return ctx.call(f"linear.{name}", j, det_linear, x, weight)

        if ctx.v2:
            # One GEMM for the four projections of q_in (same bits per column).
            packed = self.packed_q
            q, r, gate, sinks = ctx.call(
                "linear.q_group",
                j,
                det_linear_multi,
                q_in,
                [lw.wq, lw.wr, lw.gate, lw.sink],
                cat=None if packed is None else packed.buffers[visit.physical],
            )
        else:
            q = linear("wq", q_in, lw.wq)
            r = linear("wr", q_in, lw.wr)
            gate = linear("gate", q_in, lw.gate)
            sinks = linear("sink", q_in, lw.sink)
        tau = None if lw.is_local else layout.tau

        def relative(r):
            r = ctx.call(
                "l2_clip.r",
                j,
                l2_clip,
                r.view(n, H, cfg.d_rel),
                threshold=cfg.rel_clip,
                scale=lw.rel_scale,
                output_scale=tau,
            )
            return ctx.call("relative_logits", j, relative_logits, r, lw.rel_proj)

        assert lw.is_local or (lw.k_sconv_proj is not None and lw.v_sconv_proj is not None)
        side, rel, k_dyn, v_dyn = ctx.side_stream, None, None, None
        if side is not None:
            # The allocator hands a freed block out again without waiting for another stream.
            # So v_in and r stay referenced until the join, and the side stream allocates
            # nothing after v (its block) is freed here, until the next visit's wait.
            main = torch.cuda.current_stream()
            side.wait_stream(main)
            with torch.cuda.stream(side):
                v = linear("wv", v_in, lw.wv)
                if not lw.is_local:
                    v_dyn = linear("v_sconv_proj", v_in, lw.v_sconv_proj)
                v_ready = side.record_event()
                rel = relative(r)
                rel_ready = side.record_event()
            k = linear("wk", k_in, lw.wk)
            if not lw.is_local:
                k_dyn = linear("k_sconv_proj", k_in, lw.k_sconv_proj)
            main.wait_event(v_ready)
        else:
            k = linear("wk", k_in, lw.wk)
            v = linear("wv", v_in, lw.wv)
            if not lw.is_local:
                k_dyn = linear("k_sconv_proj", k_in, lw.k_sconv_proj)
                v_dyn = linear("v_sconv_proj", v_in, lw.v_sconv_proj)
        if lw.is_local:
            k, v = self._conv_kv(ctx, visit, k, v, lw.k_sconv, lw.v_sconv)
        else:
            k, v = self._conv_kv(
                ctx, visit, k, v, lw.k_sconv, lw.v_sconv, dyn=(k_dyn, v_dyn), heads=Hkv
            )
        q = ctx.call(
            "l2_clip.q",
            j,
            l2_clip,
            q.view(n, H, Dh),
            threshold=cfg.qk_clip,
            scale=lw.q_scale,
            output_scale=tau,
        )
        k = ctx.call("l2_clip.k", j, l2_clip, k.view(n, Hkv, Dh), threshold=cfg.qk_clip)
        if ctx.v3:
            v = ctx.call("rmsnorm.v", j, rmsnorm_tree, v.view(n, Hkv, Dh), None, eps=_V_NORM_EPS)
        else:
            v = ctx.call("rmsnorm.v", j, rmsnorm, v.view(n, Hkv, Dh), None, _V_NORM_EPS)
        if side is None:
            rel = relative(r)
        k_store, v_store, table, block = self._kv(ctx, visit, k, v)
        if side is not None:
            main.wait_event(rel_ready)
        # A backend with a fused sink/gate epilogue returns the gated BF16 rows
        # directly (bitwise equal to the separate epilogue below + BF16 cast).
        fuse = bool(getattr(ctx.attention, "fused_sink_gate", False))
        extra = {"gate": gate, "sinks": sinks} if fuse else {}
        context, lse = ctx.call(
            "attention",
            j,
            ctx.attention,
            q,
            k_store,
            v_store,
            rel,
            layout.pos,
            layout.seg,
            table,
            block,
            window=cfg.window(lw.layer),
            scale=Dh**-0.5,
            layout=layout,
            fresh_kv=ctx.cache is None,
            **extra,
        )
        if fuse:
            gated = context
        else:
            gated = ctx.call("sink_gate", j, apply_attention_sink_gate, context, lse, sinks, gate)
        gated = gated.reshape(n, -1).to(q_in.dtype)
        if self.parallel is not None:
            gated = self.parallel.gather_heads(gated)
        out = linear("wo", gated, lw.wo)
        return self._conv(ctx, visit, "attn", out, lw.attn_sconv)

    def _moe(self, ctx, visit: Visit, lw: LayerWeights, x):
        cfg = self.config
        j = visit.logical
        ids, weights = ctx.call(
            "route",
            j,
            route,
            x,
            lw.router,
            lw.router_bias,
            top_k=cfg.top_k,
            route_scale=cfg.route_scale,
        )
        ctx.routes.append(ids)
        if ctx.recorder is not None:
            ctx.recorder.route(visit.logical, ids)
        extra = {} if self.parallel is None else {"parallel": self.parallel}
        y = ctx.call(
            "moe",
            j,
            ctx.moe,
            x,
            ids,
            weights,
            lw.w13,
            lw.w2,
            gate_cap=cfg.gate_cap,
            up_cap=cfg.up_cap,
            **extra,
        )
        return self._conv(ctx, visit, "mlp", y, lw.mlp_sconv)

    def _loop_messages(self, ctx, visit: int, bank, core_index: int) -> dict[str, torch.Tensor]:
        """The four cross-pass messages of a core visit in one multi-query AttnRes pass.

        Bit-identical to four single-query reads (ink56-ops-kernels multi-query
        kernel); used by ARITH v2 and v3.
        """
        w = self.weights
        queries = [
            w.loop_queries[2 * core_index],
            w.loop_kv_queries[2 * core_index],
            w.loop_kv_queries[2 * core_index + 1],
            w.loop_queries[2 * core_index + 1],
        ]
        mixes = ctx.call(
            "attn_res.message", visit, block_attention_residual_multi, bank, None, queries
        )
        return dict(zip(("attn", "k", "v", "mlp"), mixes, strict=True))

    def _loop_message(self, ctx, visit: int, bank, core_index: int, stream: str):
        w = self.weights
        queries = w.loop_queries if stream in ("attn", "mlp") else w.loop_kv_queries
        return ctx.call(
            f"attn_res.message.{stream}",
            visit,
            block_attention_residual,
            bank,
            None,
            queries[2 * core_index + int(stream in ("mlp", "v"))],
        )

    def _layer(self, ctx, visit: Visit, blocks, partial, messages):
        if ctx.v3:
            return self._layer_v3(ctx, visit, blocks, partial, messages)
        cfg = self.config
        lw = self.weights.layers[visit.physical]
        eps = cfg.norm_eps
        j = visit.logical
        count = 1 if lw.is_local else 3
        msgs = None
        if messages is not None and ctx.v2:
            msgs = self._loop_messages(ctx, j, messages[0], messages[1])
        if not blocks:
            streams = [partial] * count
        elif ctx.v2 and not lw.is_local:
            assert lw.attn_query is not None
            streams = ctx.call(
                "attn_res.input",
                j,
                block_attention_residual_multi,
                blocks,
                partial,
                [lw.attn_query[0], lw.attn_query[1], lw.attn_query[2]],
            )
        elif lw.is_local:
            streams = [
                ctx.call(
                    "attn_res.input.0",
                    j,
                    block_attention_residual,
                    blocks,
                    partial,
                    lw.attn_query,
                )
            ]
        else:
            assert lw.attn_query is not None
            streams = [
                ctx.call(
                    f"attn_res.input.{i}",
                    j,
                    block_attention_residual,
                    blocks,
                    partial,
                    lw.attn_query[i],
                )
                for i in range(3)
            ]
        if messages is not None:
            bank, core_index = messages
            assert lw.controllers is not None
            if lw.is_local:
                streams = streams * 3
            streams = [
                ctx.call(
                    f"message_controller.{name}",
                    j,
                    message_controller,
                    stream,
                    (
                        msgs[name]
                        if msgs is not None
                        else self._loop_message(ctx, j, bank, core_index, name)
                    ),
                    lw.controllers[name],
                    eps,
                )
                for name, stream in zip(("attn", "k", "v"), streams, strict=True)
            ]
        if lw.is_local and messages is None:
            q_in = k_in = v_in = rmsnorm(streams[0], lw.input_norms[0], eps)
        elif lw.is_local:
            q_in, k_in, v_in = (rmsnorm(s, lw.input_norms[0], eps) for s in streams)
        else:
            q_in, k_in, v_in = (
                rmsnorm(s, w, eps) for s, w in zip(streams, lw.input_norms, strict=True)
            )
        attention = self._attention(ctx, visit, lw, q_in, k_in, v_in)

        boundary = lw.layer % cfg.block_size == 0
        if boundary:
            mlp_input = ctx.call(
                "attn_res.mlp",
                j,
                block_attention_residual,
                [*blocks, partial],
                attention,
                lw.mlp_query,
            )
        else:
            mlp_input = ctx.call(
                "attn_res.mlp",
                j,
                block_attention_residual,
                blocks,
                partial,
                lw.mlp_query,
                partial_addend=attention,
            )
        if messages is not None:
            bank, core_index = messages
            assert lw.controllers is not None
            mlp_input = ctx.call(
                "message_controller.mlp",
                j,
                message_controller,
                mlp_input,
                (
                    msgs["mlp"]
                    if msgs is not None
                    else self._loop_message(ctx, j, bank, core_index, "mlp")
                ),
                lw.controllers["mlp"],
                eps,
            )
        mlp = self._moe(ctx, visit, lw, rmsnorm(mlp_input, lw.mlp_norm, eps))
        new_partial = ctx.call(
            "block_residual",
            j,
            update_block_residual,
            partial,
            attention,
            mlp,
            block_boundary=boundary,
        )
        new_blocks = [*blocks, partial] if boundary else blocks
        self._record(ctx, visit, attention, mlp, new_partial)
        return new_blocks, new_partial

    def _layer_v3(self, ctx, visit: Visit, blocks, partial, messages):
        """ARITH v3: the v2 layer with ink56-ops-kernels' fused normalization.

        Every RMSNorm is the fixed pair tree (``inkling_rmsnorm_tree_*``), fused
        into the AttnRes read (``block_attention_residual_multi_strict(...,
        rmsnorm=True)``) or into the tensor-core message gate
        (``blend_cross_pass_message_rmsnorm_strict``). Same Miles semantics as
        v1/v2, different rounding; trainer and engine must both select v3.
        """
        cfg = self.config
        lw = self.weights.layers[visit.physical]
        eps = cfg.norm_eps
        j = visit.logical
        norms = list(lw.input_norms) if not lw.is_local else [lw.input_norms[0]] * 3
        msgs = None if messages is None else self._loop_messages(ctx, j, *messages)

        def gate(name):
            c = lw.controllers[name]  # type: ignore[index]
            return GateWeights(c.down, c.gain, c.forget)

        if msgs is None:
            if not blocks:  # layer 0 (local): the raw partial, normalized
                normed = ctx.call("rmsnorm.input", j, rmsnorm_tree, partial, norms[0], eps=eps)
                q_in = k_in = v_in = normed
            elif lw.is_local:
                (normed,) = ctx.call(
                    "attn_res.input",
                    j,
                    block_attention_residual_multi,
                    blocks,
                    partial,
                    [lw.attn_query],
                    rmsnorm=True,
                    rmsnorm_weights=[norms[0]],
                    rmsnorm_eps=eps,
                )
                q_in = k_in = v_in = normed
            else:
                assert lw.attn_query is not None
                q_in, k_in, v_in = ctx.call(
                    "attn_res.input",
                    j,
                    block_attention_residual_multi,
                    blocks,
                    partial,
                    [lw.attn_query[0], lw.attn_query[1], lw.attn_query[2]],
                    rmsnorm=True,
                    rmsnorm_weights=norms,
                    rmsnorm_eps=eps,
                )
        else:
            if lw.is_local:
                (mix,) = ctx.call(
                    "attn_res.input",
                    j,
                    block_attention_residual_multi,
                    blocks,
                    partial,
                    [lw.attn_query],
                )
                streams = [mix, mix, mix]
            else:
                assert lw.attn_query is not None
                streams = ctx.call(
                    "attn_res.input",
                    j,
                    block_attention_residual_multi,
                    blocks,
                    partial,
                    [lw.attn_query[0], lw.attn_query[1], lw.attn_query[2]],
                )
            names = ("attn", "k", "v")
            if ctx.mutation is None:  # the three gates are independent: one launch per stage
                q_in, k_in, v_in = blend_rmsnorms(
                    streams,
                    [msgs[name] for name in names],
                    [gate(name) for name in names],
                    norms,
                    eps=eps,
                )
            else:
                q_in, k_in, v_in = (
                    ctx.call(
                        f"message_controller.{name}",
                        j,
                        blend_rmsnorm,
                        stream,
                        msgs[name],
                        gate(name),
                        norm_w,
                        eps=eps,
                    )
                    for name, stream, norm_w in zip(names, streams, norms, strict=True)
                )
        attention = self._attention(ctx, visit, lw, q_in, k_in, v_in)

        boundary = lw.layer % cfg.block_size == 0
        sources, last, addend = (
            ([*blocks, partial], attention, None) if boundary else (blocks, partial, attention)
        )
        if msgs is None:
            (moe_in,) = ctx.call(
                "attn_res.mlp",
                j,
                block_attention_residual_multi,
                sources,
                last,
                [lw.mlp_query],
                partial_addend=addend,
                rmsnorm=True,
                rmsnorm_weights=[lw.mlp_norm],
                rmsnorm_eps=eps,
            )
        else:
            (mix,) = ctx.call(
                "attn_res.mlp",
                j,
                block_attention_residual_multi,
                sources,
                last,
                [lw.mlp_query],
                partial_addend=addend,
            )
            moe_in = ctx.call(
                "message_controller.mlp",
                j,
                blend_rmsnorm,
                mix,
                msgs["mlp"],
                gate("mlp"),
                lw.mlp_norm,
                eps=eps,
            )
        mlp = self._moe(ctx, visit, lw, moe_in)
        new_partial = ctx.call(
            "block_residual",
            j,
            update_block_residual,
            partial,
            attention,
            mlp,
            block_boundary=boundary,
        )
        new_blocks = [*blocks, partial] if boundary else blocks
        self._record(ctx, visit, attention, mlp, new_partial)
        return new_blocks, new_partial

    def _record(self, ctx, visit: Visit, attention, mlp, partial) -> None:
        fields = dict(
            backend=BACKEND_ID,
            kernel=ctx.kernel_id,
            cache_slot=visit.logical,
            conv_slot=visit.logical,
            splits=1,
            # A mutated (ablation) forward is never strict evidence.
            fallback=(
                MUTATION_FALLBACK
                if ctx.mutation is not None
                else ("override:" + ",".join(ctx.overrides) if ctx.overrides else None)
            ),
        )
        ctx.evidence.record(visit.logical, **fields)
        if ctx.recorder is not None:
            ctx.recorder.visit(visit.logical, **fields)
        if ctx.capture:
            ctx.captures[visit.logical] = partial.detach().clone()
        if ctx.trace is not None:
            kernel = ctx.kernel_id
            ctx.trace.record(
                visit.logical, "attention", attention, backend=BACKEND_ID, kernel=kernel
            )
            ctx.trace.record(visit.logical, "mlp", mlp, backend=BACKEND_ID, kernel=kernel)
            ctx.trace.record(
                visit.logical, "routes", ctx.routes[-1], backend=BACKEND_ID, kernel=kernel
            )
            ctx.trace.record(visit.logical, "partial", partial, backend=BACKEND_ID, kernel=kernel)

    # ---------------------------------------------------------------- forward
    def _embed(self, tokens: torch.Tensor, version: str) -> torch.Tensor:
        cfg, w = self.config, self.weights
        if version in ("v2", "v3"):
            from rl_engine.models.inkling2.token_embedding import token_embedding_triton

            embedded = token_embedding_triton(tokens, w.embed, validate=debug_checks())
        else:
            embedded = w.embed[tokens]
        if version == "v3":
            return rmsnorm_tree(embedded, w.embed_norm, eps=cfg.norm_eps)
        return rmsnorm(embedded, w.embed_norm, cfg.norm_eps)

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        """Token embedding and embed norm, ``[N, hidden]``: what a forward starts from.

        Image rows replace rows of it; pass the result to a forward as ``decoder_input``.
        """
        return self._embed(tokens.to(device=self.device, dtype=torch.long), self._backends()[0])

    def _run(
        self,
        tokens: torch.Tensor,
        layout: StrictLayout,
        cache: StrictCache | None,
        *,
        targets: torch.Tensor | None,
        return_logits: bool,
        trace: Any,
        capture: bool,
        recorder: Any,
        mutation: Any = None,
        decoder_input: torch.Tensor | None = None,
    ) -> StrictForwardOutput:
        cfg, w = self.config, self.weights
        if self.parallel is not None and torch.is_grad_enabled():
            raise RuntimeError("the tensor-parallel strict model has no backward: use no_grad")
        evidence = VisitEvidence(self._topology)
        ctx = _ForwardContext(layout, cache, trace, capture, recorder, evidence, mutation)
        version, ctx.attention, ctx.moe, ctx.kernel_id, ctx.overrides = self._backends()
        ctx.v2 = version in ("v2", "v3")  # tensor-core GEMM, Triton attention/MoE/conv/embedding
        ctx.v3 = version == "v3"  # plus fused tree-RMSNorm AttnRes, gate+norm, tc LM head
        if (
            self.side_stream is not None
            and cache is not None
            and ctx.v2
            and mutation is None
            and layout.pos.numel() <= _SIDE_STREAM_ROWS
            and torch.cuda.is_current_stream_capturing()
        ):
            ctx.side_stream = self.side_stream
        tokens = tokens.to(device=self.device, dtype=torch.long)
        if debug_checks() and bool(((tokens < 0) | (tokens >= cfg.vocab_size)).any()):
            raise ValueError("token id outside the embedding table")
        if decoder_input is None:
            partial = self._embed(tokens, version)
        else:
            expected = (tokens.shape[0], w.embed.shape[1])
            if tuple(decoder_input.shape) != expected or decoder_input.dtype != torch.bfloat16:
                raise ValueError(
                    f"decoder_input must be BF16 {expected}, got {decoder_input.dtype} "
                    f"{tuple(decoder_input.shape)}"
                )
            partial = decoder_input
        blocks: list[torch.Tensor] = []
        visits = cfg.visits()
        core = cfg.core_start
        prelude, coda = visits[:core], visits[core + cfg.num_passes * cfg.num_core :]
        passes = [
            visits[core + p * cfg.num_core : core + (p + 1) * cfg.num_core]
            for p in range(cfg.num_passes)
        ]
        # Diagnostics only: an ablation may execute the core passes in another
        # order or count. Visits keep their logical IDs; the default is 0, 1, 2.
        order = tuple(getattr(mutation, "pass_order", None) or range(cfg.num_passes))
        if len(set(order)) != len(order) or not all(0 <= p < cfg.num_passes for p in order):
            raise ValueError(f"pass_order must be distinct pass indices, got {order}")

        def layer(visit, blocks, partial, messages):
            return ctx.call(
                "visit", visit.logical, self._layer, ctx, visit, blocks, partial, messages
            )

        for visit in prelude:
            blocks, partial = layer(visit, blocks, partial, None)
        prelude_blocks, prelude_partial = list(blocks), partial
        for slot, pass_index in enumerate(order):
            bank = None
            if slot:
                bank = [*blocks[len(prelude_blocks) + 1 :], partial]
                blocks, partial = list(prelude_blocks), prelude_partial
            for core_index, visit in enumerate(passes[pass_index]):
                messages = None if bank is None else (bank, core_index)
                blocks, partial = layer(visit, blocks, partial, messages)
        for visit in coda:
            blocks, partial = layer(visit, blocks, partial, None)
        if ctx.v3:
            (hidden,) = ctx.call(
                "attn_res.output",
                None,
                block_attention_residual_multi,
                blocks,
                partial,
                [w.output_query],
                rmsnorm=True,
                rmsnorm_weights=[w.norm],
                rmsnorm_eps=cfg.norm_eps,
            )
        else:
            mixed = ctx.call(
                "attn_res.output", None, block_attention_residual, blocks, partial, w.output_query
            )
            hidden = rmsnorm(mixed, w.norm, cfg.norm_eps)

        logprob = logits = None
        if targets is not None:
            logprob = self.selected_logprob(hidden, targets, mutation=mutation)
        if return_logits:
            logits = self.logits(hidden, mutation=mutation)

        report = ctx.evidence.report()
        report["logical_visits"] = len(report["records"])
        report["mutated"] = mutation is not None
        report["arith"] = version
        report["overrides"] = list(ctx.overrides)
        if trace is not None and logprob is not None and bool(torch.isfinite(logprob).all()):
            # Tracing is synchronous diagnostics anyway.
            trace.record_logprob(logprob.detach().float())
        return StrictForwardOutput(
            hidden=hidden,
            routes=torch.stack(ctx.routes, dim=1).to(torch.int32),
            evidence=report,
            logprob=logprob,
            logits=logits,
            trace=None if trace is None else trace.report(),
            captures=ctx.captures,
        )

    def _raw_logits(self, hidden: torch.Tensor, mutation: Any) -> torch.Tensor:
        """Uncapped FP32 logits over the valid vocabulary (the dense GEMM backend)."""
        cfg, w = self.config, self.weights
        args = (hidden, w.unembed[: cfg.valid_vocab], torch.float32)
        if mutation is None:
            return det_linear(*args)
        return mutation("lm_head", None, det_linear, *args)

    def _lm_head(self, hidden: torch.Tensor, mutation: Any) -> torch.Tensor:
        cfg, w = self.config, self.weights
        if arith_version() in ("v2", "v3"):
            # v3 samples from these too; its selected logprob uses the fused tc LM head.
            raw = self._raw_logits(hidden, mutation)
            return cfg.logit_softcap * torch.tanh(raw / cfg.logit_softcap)
        args = (hidden, w.unembed, cfg.valid_vocab, cfg.logit_softcap)
        if mutation is None:
            return lm_head_logits(*args)
        return mutation("lm_head", None, lm_head_logits, *args)

    def logits(self, hidden: torch.Tensor, *, mutation: Any = None) -> torch.Tensor:
        """Softcapped FP32 logits over the valid vocabulary, [N, valid_vocab]."""
        rows = [
            self._lm_head(hidden[i : i + _LOGIT_ROWS], mutation)
            for i in range(0, hidden.shape[0], _LOGIT_ROWS)
        ]
        return torch.cat(rows)

    def sampling_logits(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
        """``(logits [N, vocab], lse [N])`` for an engine that samples, or None if unsupported.

        The logits are those of :meth:`logits`, padded with ``-inf`` to the table's rows. With
        ``lse``, :meth:`sampled_logprob` gives :meth:`selected_logprob` of the sampled ids
        without computing the vocabulary again.
        """
        from rl_engine.models.inkling2 import lm_head_logprob as head

        if arith_version() != "v3" or hidden.shape[0] > _LOGIT_ROWS:
            return None
        if not head.split_head_supported(hidden.device):
            return None
        return head.lm_head_logits_lse_tc(
            hidden, self.weights.unembed, valid_vocab_size=self.config.valid_vocab
        )

    def sampled_logprob(
        self, hidden: torch.Tensor, targets: torch.Tensor, lse: torch.Tensor
    ) -> torch.Tensor:
        """:meth:`selected_logprob` from the ``lse`` of :meth:`sampling_logits`, same bits."""
        from rl_engine.models.inkling2.lm_head_logprob import lm_head_logprob_from_lse_tc

        return lm_head_logprob_from_lse_tc(hidden, self.weights.unembed, targets, lse)

    def selected_logprob(
        self, hidden: torch.Tensor, targets: torch.Tensor, *, mutation: Any = None
    ) -> torch.Tensor:
        """FP32 selected-token logprob at temperature 1 (``-100`` rows return 0).

        ARITH v2 fuses the softcap into WS1's logprob kernel (same values as the
        unfused v2 composition). ARITH v3 uses WS1's fused tensor-core LM head
        (``lm_head_logprob_tc``: GEMM, softcap and logprob over 64 fixed vocab
        tiles, no FP32 logits); its bits differ from the v2 path, so the trainer
        must call this method too. Rows are processed 1024 at a time.
        """
        targets = targets.to(self.device)
        version = arith_version()
        rows = []
        for i in range(0, hidden.shape[0], _LOGIT_ROWS):
            h, t = hidden[i : i + _LOGIT_ROWS], targets[i : i + _LOGIT_ROWS]
            if version == "v3":
                from rl_engine.models.inkling2.lm_head_logprob import lm_head_logprob_tc

                cfg = self.config
                if mutation is None:
                    rows.append(
                        lm_head_logprob_tc(
                            h,
                            self.weights.unembed,
                            t,
                            valid_vocab_size=cfg.valid_vocab,
                            validate=debug_checks(),
                        )
                    )
                else:
                    rows.append(
                        mutation(
                            "lm_head",
                            None,
                            lm_head_logprob_tc,
                            h,
                            self.weights.unembed,
                            t,
                            valid_vocab_size=cfg.valid_vocab,
                            validate=debug_checks(),
                        )
                    )
            elif version == "v2":
                from rl_engine.models.inkling2.lm_head_logprob import softcap_selected_logprob

                raw = self._raw_logits(h, mutation)
                rows.append(softcap_selected_logprob(raw, t, validate=debug_checks()))
            else:
                rows.append(selected_logprob(self._lm_head(h, mutation), t))
        return torch.cat(rows)

    def full_layout(
        self, positions: torch.Tensor, cu_seqlens: torch.Tensor | None = None
    ) -> StrictLayout:
        cfg = self.config
        return full_layout(
            positions.to(self.device),
            cu_seqlens=cu_seqlens,
            sconv_kernel=cfg.sconv_kernel,
            log_n_floor=cfg.log_n_floor,
            log_alpha=cfg.log_alpha,
        )

    def forward_full(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
        return_logits: bool = False,
        trace: Any = None,
        capture: bool = False,
        recorder: Any = None,
        mutation: Any = None,
        cu_seqlens: torch.Tensor | None = None,
        decoder_input: torch.Tensor | None = None,
    ) -> StrictForwardOutput:
        """Packed training forward; ``positions`` restart at 0 at every document.

        ``targets[i]`` is the token whose logprob row ``i`` scores (``-100``
        to skip). Autograd flows through every operator when enabled. Passing
        ``cu_seqlens`` (document boundaries on the device) avoids the host sync
        that finds them from ``positions``. ``decoder_input`` replaces :meth:`embed`
        of ``tokens`` (image rows placed).
        """
        if tokens.shape != positions.shape or tokens.ndim != 1:
            raise ValueError("tokens and positions must be matching 1-D tensors")
        return self._run(
            tokens,
            self.full_layout(positions, cu_seqlens),
            None,
            targets=targets,
            return_logits=return_logits,
            trace=trace,
            capture=capture,
            recorder=recorder,
            mutation=mutation,
            decoder_input=decoder_input,
        )

    def forward_cached(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None,
        cache: StrictCache,
        *,
        targets: torch.Tensor | None = None,
        return_logits: bool = False,
        trace: Any = None,
        capture: bool = False,
        recorder: Any = None,
        mutation: Any = None,
        decode: bool = False,
        decoder_input: torch.Tensor | None = None,
    ) -> StrictForwardOutput:
        """Inference forward of new rows (prefill chunks and decode) against ``cache``.

        Rows follow ``cache.segments``; ``positions`` (optional) must equal
        ``prefix_len + 0, 1, ...`` per segment. No autograd.

        ``decode=True``: one row per sequence, ``positions`` [B] on the GPU are
        the prefix lengths and ``cache.segments`` is not read. Under ARITH=v2
        with page sizes that are multiples of 64 this path has no host
        synchronization and no host-derived value, so it can be captured in a
        CUDA graph (build the cache tables at a fixed width beforehand and warm
        up once eagerly). Rows are bitwise equal to the segments path.

        ``decoder_input`` replaces :meth:`embed` of ``tokens`` (image rows placed).
        """
        cfg = self.config
        if decode:
            if positions is None or positions.shape != tokens.reshape(-1).shape:
                raise ValueError("decode needs one GPU position per token")
            layout = decode_layout(
                positions,
                sconv_kernel=cfg.sconv_kernel,
                log_n_floor=cfg.log_n_floor,
                log_alpha=cfg.log_alpha,
            )
            positions = None  # already the layout's positions
        else:
            layout = cached_layout(
                cache.segments,
                device=self.device,
                sconv_kernel=cfg.sconv_kernel,
                log_n_floor=cfg.log_n_floor,
                log_alpha=cfg.log_alpha,
            )
        if tokens.numel() != layout.pos.numel():
            raise ValueError("token count does not match cache segments")
        if (
            debug_checks()
            and positions is not None
            and not torch.equal(positions.to(self.device).long(), layout.pos)
        ):
            raise ValueError("positions disagree with cache segments")
        with torch.no_grad():
            return self._run(
                tokens.reshape(-1),
                layout,
                cache,
                targets=None if targets is None else targets.reshape(-1),
                return_logits=return_logits,
                trace=trace,
                capture=capture,
                recorder=recorder,
                mutation=mutation,
                decoder_input=decoder_input,
            )

    def new_sequence(self, pool: StrictKVPool) -> StrictSequenceState:
        return StrictSequenceState.new(pool)

    def prefill_chunk(
        self,
        states: list[StrictSequenceState],
        chunks: list[torch.Tensor],
        *,
        targets: list[torch.Tensor] | None = None,
        **kwargs: Any,
    ) -> StrictForwardOutput:
        """Append one chunk of tokens to each sequence; rows follow ``states`` order."""
        if len(states) != len(chunks):
            raise ValueError("one token chunk per sequence")
        cache = PagedSequenceCache(states, [int(c.numel()) for c in chunks])
        out = self.forward_cached(
            torch.cat([c.reshape(-1) for c in chunks]),
            None,
            cache,
            targets=None if targets is None else torch.cat([t.reshape(-1) for t in targets]),
            **kwargs,
        )
        cache.commit()
        return out

    def decode_step(
        self,
        states: list[StrictSequenceState],
        tokens: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> StrictForwardOutput:
        """One new token per sequence (the same path as a one-token prefill chunk)."""
        tokens = tokens.reshape(-1)
        if tokens.numel() != len(states):
            raise ValueError("one decode token per sequence")
        return self.prefill_chunk(
            states,
            list(tokens.split(1)),
            targets=None if targets is None else list(targets.reshape(-1).split(1)),
            **kwargs,
        )
