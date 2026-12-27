# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The SGLang call sites the strict Kimi-K3.1 binding replaces, and their wrappers.

Bound seams (each wrapper calls the RL-Kernel operator, or in ``noop_control`` the
SGLang op it replaced):

``kda``
    The KDA recurrence of every ``KimiK3DeltaAttention`` layer: the backend's
    ``kernel_dispatcher.decode`` / ``.extend`` (SGLang's FLA chunk / fused
    recurrent kernels) -> ``rl_engine.ops.linear_attn.kda.kda_decode_``
    (``kda-recurrent-cuda-v1``, RFC #924 items 11-13). Prefill, decode and
    chunked-prefill continuation run the same token-serial kernel on SGLang's own
    FP32 state pool (``[slots, HV, V, K]``, the layout the strict kernel uses);
    SGLang keeps the short convolution, the slot allocator and the radix cache.
``router_top16``
    ``KimiK3MoE.gate`` (``MoEGate``: cuBLAS / tiny-GEMM logits) and ``.topk``
    (``select_experts``) -> ``k31_gate_logits`` + ``k31_route_topk_cuda``
    (``k31-router-sigmoid-top16-v1``, item 20). The routed-experts capture used
    by Miles' routing replay still runs on the strict ids.
``situ_glu``
    ``KimiK3MLP.act_fn`` (``SituAndMul``) of the dense layer-0 MLP and the shared
    experts -> ``rl_engine.ops.activation.situ_glu`` (``situ-glu-cuda-v1``,
    item 23). The routed experts' SiTU is fused into SGLang's MoE GEMM and stays
    native until item 22 lands.

Strict mode also switches off the SGLang fast paths that would bypass a wrapper
(the merged MoE front GEMM, the fused KDA decode and packed decode); the ledger's
per-forward counts catch any path that still does.

``attn_res``, ``rmsnorm``, ``dsa_topk`` and ``logp`` (the contract groups item 39
binds on the trainer) live in :mod:`.contract_seams`.

SGLang call sites that are *not* bound are listed in :data:`PENDING_SEAMS` with
the row that owns them; a readback line reports them so a partial binding is
never mistaken for a complete one.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
from torch import nn

from .dispatch import DispatchLedger, SeamCapture

logger = logging.getLogger(__name__)

SEAMS = (
    "kda",
    "router_top16",
    "situ_glu",
    "attn_res",
    "rmsnorm",
    "dsa_topk",
    "logp",
    "kda_conv",
    "kda_norm",
    "gemm",
    "tp_reduce",
    "mla",
    "moe",
    "lm_head",
)

#: SGLang call sites that still run SGLang's own kernels under the strict binding, with
#: the RFC #924 row that owns their strict operator. ``contract_seams`` binds the
#: AttnRes, RMSNorm, DSA top-k and selected-logprob groups, ``kda_contract_seams`` the
#: KDA short conv and gated output norm (``ARITH=v2``).
PENDING_SEAMS: dict[str, str] = {
    "dense_projections": "deterministic dense GEMMs (row 09) are not qualified for K3.1 yet",
    "routed_experts_mxfp4": "deterministic MXFP4 grouped expert GEMM (rows 10 / 22)",
    "gated_mla_projections": "strict MLA projections (row 14) are not wired into SGLang yet",
    "dsa_indexer_scores": (
        "the DSA indexer's FP8 score GEMM (rows 15 / 17 / 19); the top-2048 over its "
        "scores is bound (dsa_topk)"
    ),
    "dsa_sparse_attention": "strict sparse MLA attention (rows 15 / 17 / 19)",
    "lm_head_projection": (
        "the vocab-parallel lm_head GEMM (row 26); the selected-token logprob over its "
        "logits is bound (logp)"
    ),
}

#: the ARITH v4 contract group whose seam binds each pending call site (``full_seams``)
PENDING_GROUP: dict[str, str] = {
    "dense_projections": "gemm",
    "routed_experts_mxfp4": "moe",
    "gated_mla_projections": "mla",
    "dsa_indexer_scores": "mla",
    "dsa_sparse_attention": "mla",
    "lm_head_projection": "lm_head",
}


def _forward_kind(forward_batch: Any | None) -> str:
    if forward_batch is None:
        return "unknown"
    mode = forward_batch.forward_mode
    if mode.is_decode():
        return "decode"
    prefix = getattr(forward_batch, "extend_prefix_lens_cpu", None)
    if prefix is not None and any(int(p) > 0 for p in prefix):
        return "extend_cached"  # chunked-prefill continuation / prefix hit
    return "prefill"


class SeamContext:
    """What every wrapper shares: mode, backend per seam, ledger, capture, forward state."""

    def __init__(
        self, mode: str, impls: dict[str, str], ledger: DispatchLedger, capture: SeamCapture
    ):
        if mode not in ("strict", "noop_control"):
            raise ValueError(f"seams are installed only in strict / noop_control, not {mode}")
        self.mode = mode
        self.impls = dict(impls)  # seam -> backend (cuda / triton), from the contract
        self.ledger = ledger
        self.capture = capture
        self.forward_batch: Any | None = None
        self.weight_version = 0
        # KDA calls so far in this forward = the KDA layer ordinal (layers run in order)
        self.kda_calls_in_forward = 0

    def begin_forward(self, forward_batch: Any) -> None:
        self.forward_batch = forward_batch
        self.kda_calls_in_forward = 0

    def next_kda_layer(self) -> int:
        ordinal = self.kda_calls_in_forward
        self.kda_calls_in_forward += 1
        return ordinal

    @property
    def strict(self) -> bool:
        return self.mode == "strict"

    def kind(self) -> str:
        return f"{_forward_kind(self.forward_batch)}-w{self.weight_version}"

    def path(self) -> str:
        """Ledger path a wrapper reports.

        ``noop_control`` reports ``strict`` although it ran SGLang's op: it is the
        counterfeit a patch that never reaches the kernel would produce, so its
        ledger passes and only the independent recompute can reject it.
        """
        return "strict"


# ---------------------------------------------------------------------------- SiTU-GLU
# The MLP seams replace ``module.forward`` on the instance (the module keeps its
# class, parameters and parameter names, so SGLang's loaders and online weight
# updates are unchanged); ``module._rlk_seam`` holds the seam and makes the
# installation idempotent.
class SituSeam:
    """``KimiK3MLP.act_fn`` (``SituAndMul``): ``[T, 2I] -> [T, I]``."""

    seam = "situ_glu"

    def __init__(self, op: Any, ctx: SeamContext, label: str):
        self.native_forward = op.forward
        self.ctx = ctx
        self.label = label
        self.beta = float(op.beta)
        self.linear_beta = None if op.linear_beta is None else float(op.linear_beta)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        ctx = self.ctx
        if ctx.strict:
            from rl_engine.ops.activation.situ_glu import situ_glu

            out = situ_glu(
                x.contiguous(),
                beta=self.beta,
                linear_beta=self.linear_beta,
                impl=ctx.impls[self.seam],
            )
        else:
            out = self.native_forward(x)
        ctx.ledger.bump(self.seam, ctx.path())
        label = f"{ctx.kind()}-{self.label}"
        if ctx.capture.wants(self.seam, label):
            ctx.capture.save(
                self.seam,
                label,
                {
                    "x": x,
                    "out": out,
                    "beta": self.beta,
                    "linear_beta": self.linear_beta,
                    "impl": ctx.impls[self.seam],
                    "mode": ctx.mode,
                },
            )
        return out


# ---------------------------------------------------------------------- router top-16
class GateSeam:
    """``KimiK3MoE.gate`` (``MoEGate``): FP32 logits ``[T, E]`` from the strict gate GEMM.

    The FP32 copy of the gate weight is made on every call: a cached derived weight
    would be frozen at CUDA graph capture and miss online weight updates.
    """

    def __init__(self, gate: Any, ctx: SeamContext):
        self.gate = gate
        self.native_forward = gate.forward
        self.ctx = ctx

    def __call__(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if not self.ctx.strict:
            return self.native_forward(hidden_states, *args, **kwargs)
        from rl_engine.ops.router.k31_router import k31_gate_logits

        return k31_gate_logits(hidden_states.contiguous(), self.gate.weight.float().contiguous())


class TopKSeam:
    """``KimiK3MoE.topk`` (``TopK``): strict sigmoid + bias top-k and renormalised weights."""

    seam = "router_top16"

    def __init__(self, topk: Any, gate: Any, ctx: SeamContext, layer_id: int):
        from rl_engine.contracts.operators.k31_router import K31RouterContract

        self.topk = topk
        self.native_forward = topk.forward
        self.gate = gate
        self.ctx = ctx
        self.layer_id = layer_id
        cfg = topk.topk_config
        fmt = getattr(cfg, "output_format", None)
        if fmt is not None and getattr(fmt, "name", str(fmt)).upper() != "STANDARD":
            raise RuntimeError(
                f"layer {layer_id}: strict router emits StandardTopKOutput, not {fmt}"
            )
        # fails closed on anything but the K3.1 geometry (896 experts, top-16, sigmoid,
        # noaux_tc, renormalised, ungrouped); shared-expert fusion widens top_k past 16,
        # so serve with --disable-shared-experts-fusion, as Miles' K3.1 recipes do
        self.contract = K31RouterContract(
            num_experts=int(gate.weight.shape[0]),
            top_k=int(cfg.top_k),
            hidden_size=int(gate.weight.shape[1]),
            routed_scaling_factor=float(cfg.routed_scaling_factor or 1.0),
            renormalize=bool(cfg.renormalize),
            score_func=str(cfg.scoring_func),
            num_expert_group=int(cfg.num_expert_group or 1),
            topk_group=int(cfg.topk_group or 1),
        )

    def __call__(self, hidden_states: torch.Tensor, router_logits: torch.Tensor, **kwargs: Any):
        ctx = self.ctx
        if not ctx.strict:
            out = self.native_forward(hidden_states, router_logits, **kwargs)
            weights, ids = out[0], out[1]
        else:
            from sglang.srt.layers.moe.topk import (
                StandardTopKOutput,
                capture_routed_experts_if_allowed,
            )

            from rl_engine.kernels.ops.cuda.router.k31_router import k31_route_topk_cuda

            bias = self.gate.e_score_correction_bias.float().contiguous()
            weights, ids = k31_route_topk_cuda(
                router_logits, bias, self.contract.routed_scaling_factor
            )
            # Miles' routing replay (R3) reads the ids SGLang captures here
            capture_routed_experts_if_allowed(
                self.topk.topk_config, self.layer_id, ids, kwargs.get("num_token_non_padded")
            )
            out = StandardTopKOutput(weights, ids, router_logits)
        ctx.ledger.bump(self.seam, ctx.path())
        label = f"{ctx.kind()}-L{self.layer_id}"
        if ctx.capture.wants(self.seam, label):
            weight_file = ctx.capture.save_once(
                f"gate-L{self.layer_id}-w{ctx.weight_version}", self.gate.weight
            )
            ctx.capture.save(
                self.seam,
                label,
                {
                    "hidden": hidden_states,
                    "gate_weight_file": weight_file,
                    "bias": self.gate.e_score_correction_bias,
                    "logits": router_logits,
                    "weights": weights,
                    "ids": ids,
                    "routed_scaling_factor": self.contract.routed_scaling_factor,
                    "mode": ctx.mode,
                },
            )
        return out


# -------------------------------------------------------------------------------- KDA
class StrictKDADispatcher:
    """Replaces ``KDAAttnBackend.kernel_dispatcher`` (one per attention backend).

    ``decode`` and ``extend`` receive SGLang's post-convolution ``q/k/v``
    (``[1, T, H, D]``), the raw full-rank gate and the raw beta, and the layer's
    ``A_log`` / ``dt_bias``; both run ``kda_decode_`` on the slot pool in place.
    A request's first extend starts from a zero state whatever its slot holds.
    Speculative verify and the radix-cache track snapshots are refused (fail closed).
    """

    seam = "kda"
    supports_packed_decode = False
    supports_packed_decode_safe_gate = False
    supports_track_state_snapshot = False

    def __init__(self, native: Any, ctx: SeamContext):
        self.native = native
        self.ctx = ctx
        self._contracts: dict[tuple, Any] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self.native, name)

    def effective_extend_kernel(self, *args: Any, **kwargs: Any) -> Any:
        return self

    def packed_decode(self, *args: Any, **kwargs: Any) -> None:
        return None  # forces forward_decode onto the unpacked decode() below

    def _contract(self, q: torch.Tensor, v: torch.Tensor, lower_bound: float | None):
        from rl_engine.contracts.operators.kda import KDAContract

        key = (q.shape[-2], v.shape[-2], q.shape[-1], v.shape[-1], lower_bound)
        if key not in self._contracts:
            self._contracts[key] = KDAContract(
                num_heads=int(q.shape[-2]),
                num_v_heads=int(v.shape[-2]),
                head_k_dim=int(q.shape[-1]),
                head_v_dim=int(v.shape[-1]),
                gate_mode="softplus" if lower_bound is None else "lower_bound_sigmoid",
                lower_bound=None if lower_bound is None else float(lower_bound),
            )
        return self._contracts[key]

    @staticmethod
    def _flat(x: torch.Tensor, heads: int, dim: int | None = None) -> torch.Tensor:
        """``[1, T, ...]`` or ``[T, ...]`` -> ``[T, heads(, dim)]``."""
        if x.dim() >= 2 and x.shape[0] == 1 and x.dim() > 2:
            x = x[0]
        tokens = x.shape[0]
        shape = (tokens, heads) if dim is None else (tokens, heads, dim)
        return x.reshape(shape)

    def _run(self, q, k, v, a, b, A_log, dt_bias, ssm_states, cache_indices, cu_host, lower_bound):
        from rl_engine.ops.linear_attn.kda import kda_decode_

        contract = self._contract(q, v, lower_bound)
        H, HV, K, V = (
            contract.num_heads,
            contract.num_v_heads,
            contract.head_k_dim,
            contract.head_v_dim,
        )
        q3, k3 = self._flat(q, H, K), self._flat(k, H, K)
        v3 = self._flat(v, HV, V)
        g3 = self._flat(a, HV, K)
        b2 = self._flat(b, HV)
        out = kda_decode_(
            q3,
            k3,
            v3,
            g3,
            b2,
            A_log.reshape(-1).float(),
            dt_bias.reshape(-1).float(),
            ssm_states,
            cache_indices.to(torch.int64),
            contract=contract,
            impl=self.ctx.impls["kda"],
            cu_seqlens=cu_host,
            out_dtype=v.dtype,
            check_indices=False,
        )
        return out.unsqueeze(0), (q3, k3, v3, g3, b2)

    def _capture(self, kind, inputs, A_log, dt_bias, lower_bound, cu, idx, before, after, out,
                 layer_id=None, prefix_lens=None, kda_layer=None):  # fmt: skip
        ctx = self.ctx
        if not ctx.capture.wants(self.seam, kind):
            return
        q3, k3, v3, g3, b2 = inputs
        ctx.capture.save(
            self.seam,
            kind,
            {
                "q": q3,
                "k": k3,
                "v": v3,
                "g": g3,
                "beta": b2,
                "A_log": A_log.reshape(-1).float(),
                "dt_bias": dt_bias.reshape(-1).float(),
                "lower_bound": lower_bound,
                "cu_seqlens": cu,
                "slots": idx,
                "state_before": before,
                "state_after": after,
                "out": out,
                "layer_id": layer_id,
                "kda_layer": kda_layer,  # ordinal among the KDA layers of this forward
                # per row; 0 = the request's first extend (zero initial state); None = decode
                "prefix_lens": prefix_lens,
                "impl": ctx.impls["kda"],
                "mode": ctx.mode,
            },
        )

    def decode(self, q, k, v, a, b, *, A_log, dt_bias, ssm_states, cache_indices,
               query_start_loc, lower_bound=None, **kwargs):  # fmt: skip
        ctx = self.ctx
        kda_layer = ctx.next_kda_layer()
        kind = ctx.kind()
        want = ctx.capture.wants(self.seam, kind)
        # the int64 slot copy only for a capture (the op takes its own in _run)
        idx = cache_indices.to(torch.int64) if want else None
        before = ssm_states.index_select(0, idx).clone() if idx is not None else None
        if ctx.strict:
            out, inputs = self._run(
                q, k, v, a, b, A_log, dt_bias, ssm_states, cache_indices, None, lower_bound
            )
        else:
            out = self.native.decode(
                q, k, v, a, b, A_log=A_log, dt_bias=dt_bias, ssm_states=ssm_states,
                cache_indices=cache_indices, query_start_loc=query_start_loc,
                lower_bound=lower_bound, **kwargs,
            )  # fmt: skip
            inputs = None
        ctx.ledger.bump(self.seam, ctx.path())
        if idx is not None:
            if inputs is None:
                inputs = self._inputs_for_capture(q, k, v, a, b, lower_bound)
            cu = torch.arange(idx.numel() + 1, dtype=torch.int64)
            after = ssm_states.index_select(0, idx)
            self._capture(
                kind, inputs, A_log, dt_bias, lower_bound, cu, idx, before, after, out,
                kda_layer=kda_layer,
            )  # fmt: skip
        return out

    def _inputs_for_capture(self, q, k, v, a, b, lower_bound):
        contract = self._contract(q, v, lower_bound)
        H, HV, K, V = (
            contract.num_heads,
            contract.num_v_heads,
            contract.head_k_dim,
            contract.head_v_dim,
        )
        return (
            self._flat(q, H, K),
            self._flat(k, H, K),
            self._flat(v, HV, V),
            self._flat(a, HV, K),
            self._flat(b, HV),
        )

    def extend(self, q, k, v, g, beta, *, ssm_states, cache_indices, query_start_loc,
               **kwargs):  # fmt: skip
        ctx = self.ctx
        if kwargs.get("return_intermediate_states") or kwargs.get("track_state") is not None:
            raise RuntimeError(
                "strict KDA does not write radix-cache track snapshots; start SGLang with "
                "--mamba-radix-cache-strategy no_buffer or --disable-radix-cache"
            )
        if kwargs.get("is_spec_decode"):
            raise RuntimeError("strict KDA serves no speculative decoding")
        A_log, dt_bias = kwargs["A_log"], kwargs["dt_bias"]
        lower_bound = kwargs.get("lower_bound")
        if not kwargs.get("beta_is_raw", False):
            raise RuntimeError("strict KDA expects the raw (pre-sigmoid) beta")
        seq_cpu = kwargs.get("extend_seq_lens_cpu")
        prefix = kwargs.get("extend_prefix_lens")
        if seq_cpu is None or prefix is None:
            raise RuntimeError("strict KDA extend needs extend_seq_lens_cpu / extend_prefix_lens")
        cu = torch.zeros(len(seq_cpu) + 1, dtype=torch.int64)
        cu[1:] = torch.cumsum(torch.as_tensor([int(n) for n in seq_cpu], dtype=torch.int64), 0)
        kda_layer = ctx.next_kda_layer()
        kind = ctx.kind()
        want = ctx.capture.wants(self.seam, kind)
        idx = cache_indices[: len(seq_cpu)].to(torch.int64)
        if ctx.strict:
            # a request's first extend starts from zero, whatever its slot held before
            keep = (prefix[: len(seq_cpu)] > 0).view(-1, 1, 1, 1)
            rows = ssm_states.index_select(0, idx)
            ssm_states.index_copy_(0, idx, torch.where(keep, rows, torch.zeros_like(rows)))
        before = ssm_states.index_select(0, idx).clone() if want else None
        if ctx.strict:
            out, inputs = self._run(
                q, k, v, g, beta, A_log, dt_bias, ssm_states, idx, cu, lower_bound
            )
        else:
            out = self.native.extend(
                q, k, v, g, beta, ssm_states=ssm_states, cache_indices=cache_indices,
                query_start_loc=query_start_loc, **kwargs,
            )  # fmt: skip
            inputs = None
        ctx.ledger.bump(self.seam, ctx.path())
        if want:
            if inputs is None:
                inputs = self._inputs_for_capture(q, k, v, g, beta, lower_bound)
            after = ssm_states.index_select(0, idx)
            self._capture(
                kind, inputs, A_log, dt_bias, lower_bound, cu, idx, before, after, out,
                layer_id=kwargs.get("layer_id"), prefix_lens=prefix[: len(seq_cpu)],
                kda_layer=kda_layer,
            )  # fmt: skip
        return out

    def target_verify(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("strict KDA serves no speculative decoding (target_verify)")


# ------------------------------------------------------------------------- install
def _bind(module: nn.Module, seam: Any) -> None:
    module.forward = seam  # instance attribute: nn.Module.__call__ dispatches to it
    module._rlk_seam = seam


def install_mlp_seams(model: nn.Module, ctx: SeamContext, seams: tuple[str, ...]) -> None:
    """Bind the SiTU and router seams on every layer (idempotent; call after each load)."""
    from sglang.srt.models.kimi_k3 import KimiK3MLP, KimiK3MoE

    ledger = ctx.ledger
    situ = router = 0
    for name, module in model.named_modules():
        if "situ_glu" in seams and isinstance(module, KimiK3MLP):
            act = module.act_fn
            if not hasattr(act, "_rlk_seam"):
                if type(act).__name__ != "SituAndMul":
                    raise RuntimeError(f"{name}: act_fn is {type(act).__name__}, not SituAndMul")
                _bind(act, SituSeam(act, ctx, "shared" if "shared_experts" in name else "dense"))
            situ += 1
        if isinstance(module, KimiK3MoE):
            if "router_top16" in seams:
                if not hasattr(module.gate, "_rlk_seam"):
                    _bind(module.gate, GateSeam(module.gate, ctx))
                if not hasattr(module.topk, "_rlk_seam"):
                    _bind(module.topk, TopKSeam(module.topk, module.gate, ctx, module.layer_idx))
                router += 1
            # The merged-front fast paths compute the router (and the shared gate_up)
            # inside one fused GEMM and would bypass both seams: switch them off through
            # their cached-property gates (SGLang pops these on every re-merge, so this
            # runs after each load). ``_front_w`` itself stays: the gate, shared gate_up
            # and latent down weights are views into it, and SGLang re-merges into the
            # same buffer on online updates, which keeps the pointers captured in CUDA
            # graphs valid; dropping it makes the re-merge allocate a new buffer.
            for prop in (
                "_eligible_for_fused_front",
                "_front_fp32",
                "_routing_contract_ok",
                "_ep_front_eligible",
            ):
                module.__dict__[prop] = False
            if getattr(module, "_use_mega_moe", False):
                raise RuntimeError("strict Kimi-K3.1 does not run MegaMoE")
    ledger.installed["situ_glu"] = situ
    ledger.installed["router_top16"] = router
    # every dense MLP / shared-expert block and every MoE layer runs once per forward
    ledger.per_forward["situ_glu"] = situ
    ledger.per_forward["router_top16"] = router


def disable_kda_fast_paths(model: nn.Module) -> int:
    """Keep every KDA layer on the backend's unfused decode / extend path."""
    from sglang.srt.models.kimi_k3 import KimiK3DeltaAttention

    count = 0
    for module in model.modules():
        if isinstance(module, KimiK3DeltaAttention):
            module._kda_fused_decode_ready = False
            for attr in ("_k3_fused_decode_args", "_k3_hip_fused_decode_args"):
                if getattr(module.attn, attr, None) is not None:
                    setattr(module.attn, attr, None)
            count += 1
    return count


def install_kda_seam(ctx: SeamContext) -> int:
    """Swap the dispatcher of every KDA attention backend reachable from the forward context.

    Runs lazily at the first forward (the backends exist only then); returns the
    number of backends bound.
    """
    from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
    from sglang.srt.model_executor.forward_context import get_attn_backend

    root = get_attn_backend()
    seen: set[int] = set()
    found: list[Any] = []

    def visit(obj: Any, depth: int) -> None:
        if obj is None or id(obj) in seen or depth > 4:
            return
        seen.add(id(obj))
        if isinstance(obj, KDAAttnBackend):
            found.append(obj)
            return
        for attr in ("linear_attn_backend", "full_attn_backend", "attn_backend_list"):
            child = getattr(obj, attr, None)
            if isinstance(child, (list, tuple)):
                for c in child:
                    visit(c, depth + 1)
            else:
                visit(child, depth + 1)

    visit(root, 0)
    for backend in found:
        if not isinstance(backend.kernel_dispatcher, StrictKDADispatcher):
            backend.kernel_dispatcher = StrictKDADispatcher(backend.kernel_dispatcher, ctx)
    return len(found)


__all__ = [
    "PENDING_GROUP",
    "PENDING_SEAMS",
    "SEAMS",
    "SeamContext",
    "GateSeam",
    "SituSeam",
    "StrictKDADispatcher",
    "TopKSeam",
    "disable_kda_fast_paths",
    "install_kda_seam",
    "install_mlp_seams",
]
