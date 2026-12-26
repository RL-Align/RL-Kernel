# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RFC #642 Task 46: RL-Kernel numerical adapter for SGLang's Qwen3.5-MoE rollout path.

Target: ``Qwen/Qwen3.6-35B-A3B`` (``Qwen3_5MoeForConditionalGeneration``, ``qwen3_5_moe``),
ordinary decode, BF16, text only, as served by the SGLang of the miles Qwen3.6 recipe
(``sglang-miles``; see ``docs/integrations/engines/rollout/sglang/qwen3-5-moe.md`` for the module
map this file is written against).

The adapter works on SGLang's own model instance inside each TP worker, after its weights are
loaded and its attention backends exist, before any CUDA graph is captured
(``srt_plugin.py``). It never edits SGLang's source; it replaces or wraps forwards of module
*instances*, and ``handle.remove()`` restores every one.

What it does, in this order, before anything changes:

1. **Source gate.** SGLang's installed version string does not identify the code that runs (the
   miles images install an editable ``sglang-miles`` checkout whose version string is that of a
   different base). The gate hashes the SGLang source files the adapter depends on
   (:data:`SOURCE_FILES`) and accepts only digests in :data:`TESTED_SGLANG_SOURCES`, in every
   mode. A new SGLang revision is added after the evidence tool
   (``tools/validation/models/qwen3_5_moe_sglang_rollout.py``) passes on it.
   ``allow_untested=True`` lets ``observe`` / ``partial`` run on another revision for
   development; it is recorded in the report and is refused in ``strict``.
2. **Server refusals** (:func:`check_server_args`): settings under which a bound or counted
   forward would not run, or that change what the model is: CUDA graphs (a replay re-runs the
   recorded kernels, not the Python forwards), ``torch.compile``, speculative decoding,
   quantization, LoRA, pipeline / data-parallel attention, an MoE all-to-all backend, mixed
   chunks, and FlashInfer all-reduce fusion (it calls ``norm.forward_with_allreduce_fusion`` and
   bypasses ``norm.forward``).
3. **Discovery** (:func:`discover`): the Qwen3.5-MoE module tree (``model.model.layers``, the
   linear-attention (GDN) and full-attention decoder layers, the MoE blocks, the final norm,
   lm_head and logits processor). Every numerical *site* is listed with the *family* it belongs
   to (:data:`FAMILIES`), the RFC tasks that own the family's operator, and what SGLang runs there.
4. **Mode.**
   * ``observe``: nothing numerical changes; every site is wrapped with a call counter.
   * ``partial``: families with a qualified RL-Kernel operator (:data:`BOUND_FAMILIES`) are bound;
     every other site keeps SGLang's forward, is counted, and is listed as a **native fallback**.
     A partial run is never a strict run.
   * ``strict``: every family must be bound. Any family without an RL-Kernel operator is refused
     *before* any forward changes, in one error that names every such family, the task that owns
     it and what SGLang would have run. Until the operator tasks land, strict refuses.

Readback: the handle counts each site's calls and the model forwards; ``handle.readback()``
lists every site that did not run exactly once per model forward (SGLang took another path, or
a fused kernel bypassed it), and ``assert_ran`` raises on any. ``handle.implementations`` names
what ran at every site: an RL-Kernel operator or SGLang's own (``native:``).

Target logprobs are captured independently (``logprob_capture.py``) in every mode.

Bound now (the operators that exist on ``test-qwen36-miles``):

* ``rope``: Qwen3.6 text partial RoPE (#713, ``TritonQwen3_6PartialRoPEOp``) on the first 64 of
  256 channels of Q and K. SGLang's CUDA path fuses Gemma QK-norm, RoPE and the gate split into
  one kernel (``fused_qk_gemma_rmsnorm_rope_gate``); binding RoPE replaces that fused call by
  SGLang's own ``q_norm`` / ``k_norm`` modules (``GemmaRMSNorm``, native fallback of family
  ``qk_norm``), the RL-Kernel RoPE with the adapter's FP32 tables (:func:`text_rope_tables`) and
  a copy-only gate split. Positions must be text positions (all three M-RoPE rows equal).
* ``target_logprob``: the capture above.

Everything else is reported unbound with its owner task; see :data:`FAMILIES`.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

CONTRACT = "qwen3_5_moe-sglang-rollout-v1"
ENGINE = "sglang"
MODES = ("observe", "partial", "strict")
ARCHITECTURE = "Qwen3_5MoeForConditionalGeneration"
BACKBONE = "Qwen3_5MoeForCausalLM"
LINEAR_LAYER = "Qwen3_5LinearDecoderLayer"
ATTENTION_LAYER = "Qwen3_5AttentionDecoderLayer"
MOE_BLOCK = "Qwen2MoeSparseMoeBlock"

# SGLang source files the adapter's seams live in (relative to the ``sglang`` package).
SOURCE_FILES = (
    "srt/models/qwen3_5.py",
    "srt/models/qwen3_vl.py",
    "srt/models/qwen2_moe.py",
    "srt/layers/radix_attention.py",
    "srt/layers/radix_linear_attention.py",
    "srt/layers/attention/hybrid_linear_attn_backend.py",
    "srt/layers/attention/linear/gdn_backend.py",
    "srt/layers/layernorm.py",
    "srt/layers/linear.py",
    "srt/layers/quantization/unquant.py",
    "srt/layers/moe/topk.py",
    "srt/layers/logits_processor.py",
    "srt/layers/sampler.py",
    "srt/model_executor/model_runner.py",
    "srt/managers/tp_worker.py",
)
# Digest of SOURCE_FILES (``sglang_identity()["digest"]``) -> the revision it was validated on.
# The pinned commit and how to get it: configs/integrations/engines/rollout/sglang-qwen3_6.json.
TESTED_SGLANG_SOURCES: dict[str, str] = {
    "8a300d058c58b82ce78bcc22d0e307a3b772057e2e3f050b0719b79eeab2aa59": (
        "sglang-miles 297e54fd (SGLang of the miles 65feb4a6 Qwen3.6 recipe)"
    ),
}

ROPE_TABLE_CONTRACT = "qwen3_6-text-rope-table-v1"
ROTARY_DIM = 64
HEAD_DIM = 256


@dataclass(frozen=True)
class Family:
    """One numerical path of the rollout forward and who owns its RL-Kernel operator."""

    name: str
    tasks: tuple[int, ...]
    sglang: str


FAMILIES: dict[str, Family] = {
    f.name: f
    for f in (
        Family("embedding", (9,), "VocabParallelEmbedding (F.embedding; TP>1 masked all-reduce)"),
        Family("residual_norm", (10,), "GemmaRMSNorm (sgl_kernel gemma_[fused_add_]rmsnorm)"),
        Family("projection", (12,), "UnquantizedLinearMethod.apply (F.linear / BF16 GEMM)"),
        Family("gdn_conv", (21,), "causal conv1d update / fn (Triton), conv state in MambaPool"),
        Family("gdn_gating", (22,), "g = -exp(A_log)*softplus(a+dt_bias), beta = sigmoid(b)"),
        Family(
            "gdn_recurrence", (23, 24), "fused recurrent packed decode / chunk_gated_delta_rule"
        ),
        Family("gdn_state", (26,), "MambaPool conv/temporal state, mamba_cache_indices"),
        Family("gdn_output_norm", (10, 22), "fla RMSNormGated: rmsnorm(x)*w*silu(z) (Triton)"),
        Family("qk_norm", (10,), "Gemma (1+w) RMSNorm of Q and K heads"),
        Family("rope", (11,), "NeoX partial RoPE on 64 of 256 channels (M-RoPE axis map)"),
        Family("full_attention", (15, 16), "RadixAttention -> hybrid backend full-attention"),
        Family("attention_gate", (14,), "fused_sigmoid_mul: attn *= sigmoid(gate)"),
        Family("router", (12, 29), "router GEMM + TopK (softmax, top-8, renormalize)"),
        Family("experts", (14, 30, 31, 32), "FusedMoE runner (Triton / FlashInfer TRT-LLM)"),
        Family("shared_expert", (14, 31, 33), "Qwen2MoeMLP: gate_up GEMM, SiluAndMul, down GEMM"),
        Family("moe_combine", (33, 34), "routed sum + fused_gate_sigmoid_mul_add shared gate"),
        Family("tp_reduction", (38,), "layer-boundary all-reduce of partial sums (TP > 1)"),
        Family("lm_head", (17,), "LogitsProcessor._compute_lm_head (BF16 matmul, FP32 cast)"),
        Family("target_logprob", (18,), "Sampler log-softmax of the sampled token"),
    )
}
GDN_FAMILIES = ("gdn_conv", "gdn_gating", "gdn_recurrence", "gdn_state")
# The families each module of an ``IntegrationPlan`` (RFC #642 Task 44) covers on the rollout side.
# A ``modules`` selection binds only these; families outside every module (embedding,
# residual_norm, projection, tp_reduction) are bound only when every module is selected.
MODULE_FAMILIES: dict[str, tuple[str, ...]] = {
    "attention": (
        "rope",
        "qk_norm",
        "full_attention",
        "attention_gate",
        *GDN_FAMILIES,
        "gdn_output_norm",
    ),
    "ffn": ("router", "experts", "shared_expert", "moe_combine"),
    "logp": ("lm_head", "target_logprob"),
}
# Families whose RL-Kernel operator runs beside SGLang's path instead of replacing it: SGLang
# still samples from, and returns, its own logprobs. They never make a module RL-Kernel.
CAPTURE_FAMILIES = ("target_logprob",)


def _gdn_ops() -> Any:
    """``rl_engine.ops.linear_attn`` (RFC #642 Tasks 21-23), or ``None`` where it is absent."""

    import importlib

    try:
        linear_attn = importlib.import_module("rl_engine.ops.linear_attn")
    except ImportError:
        return None
    needed = ("gated_delta_rule_recurrent", "causal_conv1d_sequence", "GDNContract")
    return linear_attn if all(hasattr(linear_attn, name) for name in needed) else None


GDN_OPS = _gdn_ops()
GDN_OPERATOR = (
    "causal_conv1d_sequence + gated_delta_rule_recurrent (rl_engine.ops.linear_attn, "
    "GDNContract vllm_decode_v1); state: copy-only gather/scatter of SGLang's MambaPool slots"
)
# Families with a qualified RL-Kernel operator and the operator each one runs. The GDN families
# are bound where the Task 21-23 operators are importable.
BOUND_FAMILIES: dict[str, str] = {
    "rope": "TritonQwen3_6PartialRoPEOp (#713) with qwen3_6-text-rope-table-v1",
    "target_logprob": "triton_deterministic_linear_logp (independent capture)",
}
if GDN_OPS is not None:
    BOUND_FAMILIES.update({name: GDN_OPERATOR for name in GDN_FAMILIES})


def _sglang_root() -> Path | None:
    try:
        import sglang
    except ImportError:
        return None
    return Path(sglang.__file__).resolve().parent


def sglang_identity(root: Path | None = None) -> dict[str, Any]:
    """Version string, source location and SHA-256 of every file in :data:`SOURCE_FILES`."""

    root = _sglang_root() if root is None else root
    try:
        version: str | None = importlib.metadata.version("sglang")
    except importlib.metadata.PackageNotFoundError:
        version = None
    files: dict[str, str | None] = {}
    if root is not None:
        for name in SOURCE_FILES:
            path = root / name
            files[name] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    digest = None
    if root is not None and all(files.values()):
        joined = "".join(f"{name}:{files[name]}\n" for name in SOURCE_FILES)
        digest = hashlib.sha256(joined.encode()).hexdigest()
    return {
        "dist_version": version,
        "source_root": None if root is None else str(root),
        "files": files,
        "digest": digest,
        "tested": None if digest is None else TESTED_SGLANG_SOURCES.get(digest),
    }


def source_refusal(identity: Mapping[str, Any]) -> str | None:
    if identity["source_root"] is None:
        return "SGLang is not importable"
    missing = [name for name, sha in identity["files"].items() if sha is None]
    if missing:
        return "SGLang lacks the adapter's seam files: " + ", ".join(missing)
    if identity["tested"] is None:
        return (
            f"SGLang source digest {identity['digest'][:16]} is not a validated revision "
            f"(validated: {', '.join(TESTED_SGLANG_SOURCES.values()) or 'none'}); run "
            "tools/validation/models/qwen3_5_moe_sglang_rollout.py on it and add it to "
            "TESTED_SGLANG_SOURCES"
        )
    return None


def check_server_args(server_args: Any, *, tp: int, bind: Iterable[str] = ()) -> list[str]:
    """Settings under which a bound or counted forward would not run, or the model changes."""

    get = lambda name, default=None: getattr(server_args, name, default)  # noqa: E731
    refusals = []
    graphs_off = get("disable_cuda_graph", False) or (
        get("disable_decode_cuda_graph", False) and get("disable_prefill_cuda_graph", False)
    )
    if not graphs_off:
        refusals.append(
            "CUDA graphs are enabled (a replay re-runs recorded kernels, not the bound or counted "
            "forwards; graphs are Task 55); pass --disable-cuda-graph"
        )
    if get("enable_torch_compile", False):
        refusals.append("enable_torch_compile is set")
    if get("speculative_algorithm"):
        refusals.append("speculative decoding is set (ordinary decode only; Tasks 56-60)")
    if get("quantization"):
        refusals.append(f"quantization={get('quantization')!r} (BF16 checkpoint only)")
    if get("enable_lora", False) or get("lora_paths"):
        refusals.append("LoRA is set")
    if (get("pp_size", 1) or 1) > 1:
        refusals.append("pipeline parallelism is set (the adapter binds a full layer stack)")
    if get("enable_dp_attention", False) or (get("dp_size", 1) or 1) > 1:
        refusals.append("data-parallel attention / dp_size > 1 is set")
    if get("moe_a2a_backend") not in (None, "none"):
        refusals.append(f"moe_a2a_backend={get('moe_a2a_backend')!r} (EP dispatch is Task 39)")
    if get("enable_mixed_chunk", False):
        refusals.append("enable_mixed_chunk is set (mixed extend/decode rows)")
    if "gdn_recurrence" in set(bind) and not get("disable_radix_cache", False):
        refusals.append(
            "the radix cache is on: prefix reuse restores and snapshots GDN state outside the "
            "bound path (state lifecycle is Task 26); pass --disable-radix-cache"
        )
    if tp > 1 and get("enable_flashinfer_allreduce_fusion", False):
        refusals.append(
            "FlashInfer all-reduce fusion is on (it bypasses norm.forward); pass "
            "--enforce-disable-flashinfer-allreduce-fusion or --enable-deterministic-inference"
        )
    return refusals


# -- discovery --------------------------------------------------------------------------------


@dataclass
class Site:
    """One call site of the rollout forward."""

    path: str
    families: tuple[str, ...]
    owner: Any  # module (wrapped ``forward``) or object (wrapped ``attribute``)
    attribute: str = "forward"
    native: str = ""
    bound: str | None = None  # the RL-Kernel operator when bound

    @property
    def implementation(self) -> str:
        return self.bound if self.bound is not None else f"native: {self.native}"


@dataclass
class Discovery:
    model: torch.nn.Module
    backbone: torch.nn.Module
    layers: list[tuple[int, str, torch.nn.Module]]  # (index, "linear"|"attention", layer)
    sites: list[Site]
    problems: list[str]


def _cls(obj: Any) -> str:
    return type(obj).__name__


def _linear_native(module: torch.nn.Module) -> str:
    method = getattr(module, "quant_method", None)
    return f"{_cls(module)}.{_cls(method)}.apply" if method is not None else _cls(module)


def _module_site(path: str, families: Iterable[str], module: Any) -> Site:
    native = _linear_native(module) if hasattr(module, "quant_method") else _cls(module)
    return Site(path, tuple(families), module, native=native)


def _projection_problem(path: str, module: torch.nn.Module, tp: int) -> str | None:
    if hasattr(module, "base_layer"):
        return f"{path}: LoRA wrapper"
    method = getattr(module, "quant_method", None)
    if method is not None and _cls(method) != "UnquantizedLinearMethod":
        return f"{path}: quantized ({_cls(method)})"
    weight = getattr(module, "weight", None)
    if weight is not None and weight.dtype != torch.bfloat16:
        return f"{path}: weight dtype {weight.dtype}, expected bfloat16"
    shards = getattr(module, "tp_size", tp)
    if shards != tp:
        return f"{path}: sharded over {shards} TP ranks, tp={tp}"
    return None


def discover(model: torch.nn.Module, *, tp: int = 1, bind: Iterable[str] = ()) -> Discovery:
    """Walk SGLang's Qwen3.5-MoE module tree and list every numerical site.

    ``bind`` names the families the caller will bind; it changes which sites a fused path
    exposes (binding ``rope`` replaces SGLang's fused QK-norm/RoPE/gate kernel by separate calls
    of its ``q_norm`` / ``k_norm`` modules and the RL-Kernel RoPE).
    """

    bind = set(bind)
    problems: list[str] = []
    if _cls(model) != ARCHITECTURE:
        problems.append(f"model is {_cls(model)}, expected {ARCHITECTURE}")
    backbone = getattr(model, "model", None)
    if backbone is None or _cls(backbone) != BACKBONE:
        problems.append(f"model.model is {_cls(backbone)}, expected {BACKBONE}")
        return Discovery(model, backbone, [], [], problems)
    sites: list[Site] = [
        _module_site("model.embed_tokens", ("embedding",), backbone.embed_tokens),
    ]
    layers: list[tuple[int, str, torch.nn.Module]] = []
    for index, layer in enumerate(backbone.layers):
        prefix = f"model.layers.{index}"
        name = _cls(layer)
        if name == "PPMissingLayer":
            problems.append(f"{prefix}: not on this pipeline stage (PP is refused)")
            continue
        for norm in ("input_layernorm", "post_attention_layernorm"):
            sites.append(_module_site(f"{prefix}.{norm}", ("residual_norm",), getattr(layer, norm)))
        if name == LINEAR_LAYER:
            layers.append((index, "linear", layer))
            gdn = layer.linear_attn
            for proj in ("in_proj_qkvz", "in_proj_ba", "out_proj"):
                path = f"{prefix}.linear_attn.{proj}"
                sites.append(_module_site(path, ("projection",), getattr(gdn, proj)))
                problem = _projection_problem(path, getattr(gdn, proj), tp)
                if problem:
                    problems.append(problem)
            sites.append(
                _module_site(
                    f"{prefix}.linear_attn.attn",
                    ("gdn_conv", "gdn_gating", "gdn_recurrence", "gdn_state"),
                    gdn.attn,
                )
            )
            sites.append(_module_site(f"{prefix}.linear_attn.norm", ("gdn_output_norm",), gdn.norm))
        elif name == ATTENTION_LAYER:
            layers.append((index, "attention", layer))
            for proj in ("qkv_proj", "o_proj"):
                path = f"{prefix}.{proj}"
                sites.append(_module_site(path, ("projection",), getattr(layer, proj)))
                problem = _projection_problem(path, getattr(layer, proj), tp)
                if problem:
                    problems.append(problem)
            if not getattr(layer, "attn_output_gate", False):
                problems.append(f"{prefix}: no attention output gate (not the Qwen3.6 layer)")
            rotary = getattr(layer, "rotary_emb", None)
            if getattr(rotary, "rotary_dim", None) != ROTARY_DIM or layer.head_dim != HEAD_DIM:
                problems.append(
                    f"{prefix}: rotary_dim {getattr(rotary, 'rotary_dim', None)} / head_dim "
                    f"{layer.head_dim}, expected {ROTARY_DIM} / {HEAD_DIM}"
                )
            if "rope" in bind:
                for norm in ("q_norm", "k_norm"):
                    sites.append(
                        _module_site(f"{prefix}.{norm}", ("qk_norm",), getattr(layer, norm))
                    )
                sites.append(
                    Site(
                        f"{prefix}.forward_prepare_cuda_fused",
                        ("rope",),
                        layer,
                        attribute="forward_prepare_cuda_fused",
                        native="fused_qk_gemma_rmsnorm_rope_gate",
                    )
                )
            else:
                sites.append(
                    Site(
                        f"{prefix}.forward_prepare_cuda_fused",
                        ("qk_norm", "rope"),
                        layer,
                        attribute="forward_prepare_cuda_fused",
                        native="fused_qk_gemma_rmsnorm_rope_gate",
                    )
                )
            sites.append(_module_site(f"{prefix}.attn", ("full_attention",), layer.attn))
            sites.append(
                Site(
                    f"{prefix}.self_attention",
                    ("attention_gate",),
                    layer,
                    attribute="self_attention",
                    native="fused_sigmoid_mul",
                )
            )
        else:
            problems.append(f"{prefix}: unexpected decoder layer {name}")
            continue
        mlp = layer.mlp
        if _cls(mlp) != MOE_BLOCK:
            problems.append(f"{prefix}.mlp is {_cls(mlp)}, expected {MOE_BLOCK}")
            continue
        sites.append(_module_site(f"{prefix}.mlp.gate", ("router",), mlp.gate))
        sites.append(_module_site(f"{prefix}.mlp.topk", ("router",), mlp.topk))
        sites.append(_module_site(f"{prefix}.mlp.experts", ("experts",), mlp.experts))
        shared = mlp.shared_expert
        for proj in ("gate_up_proj", "down_proj"):
            path = f"{prefix}.mlp.shared_expert.{proj}"
            sites.append(_module_site(path, ("projection",), getattr(shared, proj)))
            problem = _projection_problem(path, getattr(shared, proj), tp)
            if problem:
                problems.append(problem)
        sites.append(
            _module_site(f"{prefix}.mlp.shared_expert.act_fn", ("shared_expert",), shared.act_fn)
        )
        sites.append(
            Site(f"{prefix}.mlp", ("moe_combine",), mlp, native="fused_gate_sigmoid_mul_add")
        )
    sites.append(_module_site("model.norm", ("residual_norm",), backbone.norm))
    sites.append(_module_site("logits_processor", ("lm_head",), model.logits_processor))
    return Discovery(model, backbone, layers, sites, problems)


def families_in(sites: Iterable[Site], *, tp: int) -> list[str]:
    present = {name for site in sites for name in site.families}
    present.add("target_logprob")
    if tp > 1:
        present.add("tp_reduction")
    return [name for name in FAMILIES if name in present]


def unbound_families(sites: Iterable[Site], *, tp: int, bind: Iterable[str]) -> dict[str, str]:
    """Families present in the model without an RL-Kernel operator, with owner and native."""

    bind = set(bind)
    out = {}
    for name in families_in(sites, tp=tp):
        if name in bind:
            continue
        family = FAMILIES[name]
        tasks = ", ".join(str(t) for t in family.tasks)
        out[name] = f"Task {tasks}; SGLang runs {family.sglang}"
    return out


def unserved_modules(modules: Iterable[str], bind: Iterable[str]) -> dict[str, str]:
    """Selected modules that would still serve SGLang's numerics, with the tasks they wait on.

    An RL-Kernel selection must change what the engine serves, or the run would be labelled
    ``P/R`` while it is ``P/P``. A module counts as served once one of its families is bound; its
    other families are listed as native fallbacks.
    """

    served = set(bind) - set(CAPTURE_FAMILIES)
    out = {}
    for module in modules:
        families = [name for name in MODULE_FAMILIES[module] if name not in CAPTURE_FAMILIES]
        if not served & set(families):
            tasks = sorted({task for name in families for task in FAMILIES[name].tasks})
            out[module] = f"{', '.join(families)}: Task {', '.join(map(str, tasks))}"
    return out


def unserved_message(unserved: Mapping[str, str]) -> str:
    return "no RL-Kernel operator would run for the selected module(s) " + "; ".join(
        f"{module} ({why})" for module, why in unserved.items()
    )


# -- RoPE binding -----------------------------------------------------------------------------


def text_rope_tables(
    *, theta: float, positions: int, rotary_dim: int = ROTARY_DIM, device: Any = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """``qwen3_6-text-rope-table-v1``: FP32 ``cos`` / ``sin`` of shape ``[positions, dim/2]``.

    ``angle[p, j] = p * theta ** (-2j / rotary_dim)`` computed in FP64 on the CPU and rounded once
    to FP32, so the table does not depend on a device's ``cos`` / ``sin``. The training side
    must build its table with this function (or the same formula) for the RoPE outputs to
    match.
    """

    half = rotary_dim // 2
    exponent = torch.arange(half, dtype=torch.float64) * 2.0 / rotary_dim
    inv_freq = torch.pow(torch.tensor(float(theta), dtype=torch.float64), -exponent)
    angles = torch.arange(positions, dtype=torch.float64)[:, None] * inv_freq[None, :]
    cos = torch.cos(angles).to(torch.float32)
    sin = torch.sin(angles).to(torch.float32)
    if device is not None:
        cos, sin = cos.to(device), sin.to(device)
    return cos, sin


def text_positions(positions: torch.Tensor) -> torch.Tensor:
    """Text positions from SGLang's ``[T]`` or M-RoPE ``[3, T]`` tensor (rows must agree)."""

    if positions.dim() == 1:
        return positions
    if positions.dim() == 2 and positions.shape[0] == 3:
        first = positions[0]
        if not (torch.equal(first, positions[1]) and torch.equal(first, positions[2])):
            raise RuntimeError(
                "Qwen3.6 SGLang rollout: M-RoPE rows differ (multimodal positions); the bound "
                "RoPE is the text contract only"
            )
        return first
    raise RuntimeError(
        f"Qwen3.6 SGLang rollout: unexpected positions shape {tuple(positions.shape)}"
    )


class _RopeTables:
    """The FP32 tables, built once per device for ``positions`` rows (``bind_rope`` checks)."""

    def __init__(self, theta: float, positions: int) -> None:
        self.theta = float(theta)
        self.positions = int(positions)
        self._tables: dict[Any, tuple[torch.Tensor, torch.Tensor]] = {}

    def get(self, device: Any) -> tuple[torch.Tensor, torch.Tensor]:
        tables = self._tables.get(device)
        if tables is None:
            tables = text_rope_tables(theta=self.theta, positions=self.positions, device=device)
            self._tables[device] = tables
        return tables


def _native_fused_prepare(layer: torch.nn.Module) -> Callable[..., Any]:
    """SGLang's own fused QK-norm/RoPE/gate kernel, called as ``forward_prepare_cuda_fused``."""

    fused = sys.modules[type(layer).__module__].fused_qk_gemma_rmsnorm_rope_gate

    def native(q_gate, k, positions):
        return fused(
            q_gate.clone(),
            k.clone(),
            layer.q_norm.weight.data,
            layer.k_norm.weight.data,
            layer.rotary_emb.cos_sin_cache,
            positions,
            layer.q_norm.variance_epsilon,
            layer.num_heads,
            layer.num_kv_heads,
            layer.head_dim,
            layer.rotary_emb.rotary_dim,
            has_gate=True,
            mrope_axis_map=(layer.rotary_emb.axis_map if positions.dim() == 2 else None),
        )

    return native


def _compare(record: dict[str, Any], key: str, ours: torch.Tensor, theirs: torch.Tensor) -> None:
    entry = record.setdefault(key, {"calls": 0, "bitwise_equal": 0, "max_abs_diff": 0.0})
    entry["calls"] += 1
    a, b = ours.reshape(ours.shape[0], -1), theirs.reshape(theirs.shape[0], -1)
    if a.shape != b.shape:
        entry["shape_mismatch"] = [list(a.shape), list(b.shape)]
    elif torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)):
        entry["bitwise_equal"] += 1
    else:
        diff = (a.float() - b.float()).abs().max().item()
        entry["max_abs_diff"] = max(entry["max_abs_diff"], diff)


def bind_rope(
    layer: torch.nn.Module,
    rope_op: Any,
    tables: _RopeTables,
    shadow: dict[str, Any] | None = None,
) -> Callable[..., Any]:
    """The bound ``forward_prepare_cuda_fused(positions, hidden_states) -> (q, k, v, gate)``.

    With ``shadow`` (a dict), SGLang's fused kernel also runs on the same ``qkv_proj`` output
    and the q / k / gate outputs are compared bit for bit (``handle.shadow``); SGLang's result
    is discarded.
    """

    num_heads, num_kv = layer.num_heads, layer.num_kv_heads
    q_size, kv_size = layer.q_size, layer.kv_size
    native = _native_fused_prepare(layer) if shadow is not None else None

    def forward_prepare(positions, hidden_states):
        qkv, _ = layer.qkv_proj(hidden_states)
        q_gate, k, v = qkv.split([q_size * 2, kv_size, kv_size], dim=-1)
        rows = q_gate.shape[0]
        heads = q_gate.view(rows, num_heads, 2 * HEAD_DIM)
        q, gate = heads[..., :HEAD_DIM], heads[..., HEAD_DIM:]
        q = layer.q_norm(q.reshape(-1, HEAD_DIM)).view(rows, num_heads, HEAD_DIM)
        k_heads = layer.k_norm(k.reshape(-1, HEAD_DIM)).view(rows, num_kv, HEAD_DIM)
        text = text_positions(positions)
        if rows and int(text.max()) >= tables.positions:
            raise RuntimeError(
                f"Qwen3.6 SGLang rollout: position {int(text.max())} beyond the RoPE table "
                f"({tables.positions} rows)"
            )
        cos, sin = tables.get(q.device)
        q = rope_op(q, cos, sin, text).view(rows, -1)
        k_out = rope_op(k_heads, cos, sin, text).view(rows, -1)
        gate = gate.reshape(rows, -1)
        if native is not None and shadow is not None:
            q_ref, k_ref, gate_ref = native(q_gate, k, positions)
            _compare(shadow, "q", q, q_ref)
            _compare(shadow, "k", k_out, k_ref)
            _compare(shadow, "gate", gate, gate_ref)
        return q, k_out, v, gate

    return forward_prepare


# -- GDN binding ------------------------------------------------------------------------------


def gdn_contract(attn: Any, ops: Any) -> Any:
    """The Task 20 contract for one TP shard of a GDN layer (heads are sharded, dims are not)."""

    return ops.GDNContract(
        num_k_heads=int(attn.num_k_heads),
        num_v_heads=int(attn.num_v_heads),
        key_dim=int(attn.head_k_dim),
        value_dim=int(attn.head_v_dim),
        scale=float(attn.head_k_dim) ** -0.5,
        use_qk_l2norm=True,
    )


def _sequence_lengths(forward_batch: Any, rows: int) -> tuple[list[int], list[int] | None]:
    """Tokens per request and, for extend, the prefix length each request resumes from."""

    mode = forward_batch.forward_mode
    if mode.is_decode():
        return [1] * rows, None
    if not mode.is_extend():
        raise RuntimeError(f"Qwen3.6 SGLang rollout: GDN forward mode {mode} is not bound")
    lengths = forward_batch.extend_seq_lens_cpu
    if lengths is None:
        lengths = forward_batch.extend_seq_lens.tolist()
    prefixes = getattr(forward_batch, "extend_prefix_lens_cpu", None)
    if prefixes is None:
        prefixes = forward_batch.extend_prefix_lens.tolist()
    return [int(n) for n in lengths], [int(p) for p in prefixes]


def bind_gdn(attn: Any, backend: Any, ops: Any) -> Callable[..., Any]:
    """The bound ``RadixLinearAttention.forward(forward_batch, mixed_qkv, a, b)``.

    SGLang's conv, gating and recurrence are replaced by the RL-Kernel conv and canonical
    recurrence. The state stays in SGLang's ``MambaPool``: the request slots
    (``forward_metadata.mamba_cache_indices``) are gathered into a compact bank, fresh requests
    (extend with no prefix) start from zero state, and the new conv / recurrent states are
    copied back into the same slots. Returns ``[1, T, HV, V]`` as SGLang's backend does.
    """

    contract = gdn_contract(attn, ops)

    @torch.no_grad()
    def forward(forward_batch, mixed_qkv, a, b, **kwargs):
        if isinstance(mixed_qkv, tuple):
            raise RuntimeError(
                "Qwen3.6 SGLang rollout: GDN got the fused projection/conv decode input; the "
                "adapter turns that path off (qwen3_5._gdn_decode_fused_proj_conv)"
            )
        rows = mixed_qkv.shape[0]
        lengths, prefixes = _sequence_lengths(forward_batch, rows)
        if sum(lengths) != rows:
            raise RuntimeError(
                f"Qwen3.6 SGLang rollout: GDN rows {rows} != scheduled tokens {sum(lengths)}"
            )
        requests = len(lengths)
        cache = backend.req_to_token_pool.mamba2_layer_cache(attn.layer_id)
        conv_bank, ssm_bank = cache.conv[0], cache.temporal
        slots = backend.forward_metadata.mamba_cache_indices[:requests].to(torch.int64)
        if requests and int(slots.min()) < 0:
            raise RuntimeError("Qwen3.6 SGLang rollout: a GDN request has no state slot")
        conv_in = conv_bank.index_select(0, slots)
        ssm_in = ssm_bank.index_select(0, slots)
        if prefixes is not None:
            fresh = torch.tensor([p == 0 for p in prefixes], device=slots.device)
            conv_in[fresh] = 0
            ssm_in[fresh] = 0
        local = torch.arange(requests, device=mixed_qkv.device, dtype=torch.int64)
        cu_seqlens = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()])
        x, conv_out = ops.causal_conv1d_sequence(
            mixed_qkv,
            attn.conv_weights,
            conv_in,
            local,
            cu_seqlens,
            bias=attn.bias,
            activation=attn.activation,
        )
        out, ssm_out = ops.gated_delta_rule_recurrent(
            x, a, b, attn.A_log, attn.dt_bias, ssm_in, local, cu_seqlens, contract=contract
        )
        conv_bank.index_copy_(0, slots, conv_out.to(conv_bank.dtype))
        ssm_bank.index_copy_(0, slots, ssm_out.to(ssm_bank.dtype))
        return out.unsqueeze(0)

    return forward


# -- handle -----------------------------------------------------------------------------------

_ABSENT = object()


@dataclass
class Qwen35MoeSGLangHandle:
    mode: str
    tp: int
    identity: dict[str, Any]
    sites: list[Site]
    unbound: dict[str, str]
    engine: dict[str, Any] = field(default_factory=dict)
    calls: Counter = field(default_factory=Counter)
    forwards: int = 0
    overrides: list[str] = field(default_factory=list)
    shadow: dict[str, dict[str, Any]] = field(default_factory=dict)
    capture: Any = None
    capture_error: str | None = None  # why an observed engine's capture stopped
    modules: tuple[str, ...] | None = None
    _restore: list[tuple[Any, str, Any]] = field(default_factory=list)

    @property
    def implementations(self) -> dict[str, str]:
        return {site.path: site.implementation for site in self.sites}

    @property
    def native_fallbacks(self) -> list[str]:
        return [site.path for site in self.sites if site.bound is None]

    def readback(self, forwards: int | None = None) -> list[str]:
        """Every site that did not run exactly once per model forward (empty: all did)."""

        forwards = self.forwards if forwards is None else forwards
        return [
            f"{site.path}: ran {self.calls[site.path]} times in {forwards} forwards"
            for site in self.sites
            if self.calls[site.path] != forwards
        ]

    def assert_ran(self, forwards: int | None = None) -> None:
        problems = self.readback(forwards)
        if problems:
            raise RuntimeError("Qwen3.6 SGLang rollout readback: " + "; ".join(problems))

    def remove(self) -> None:
        for owner, name, previous in reversed(self._restore):
            if previous is _ABSENT:
                owner.__dict__.pop(name, None)
            else:
                setattr(owner, name, previous)
        self._restore.clear()

    def _set(self, owner: Any, name: str, value: Any) -> None:
        self._restore.append((owner, name, owner.__dict__.get(name, _ABSENT)))
        setattr(owner, name, value)

    def report(self) -> dict[str, Any]:
        families: dict[str, Any] = {}
        for name in families_in(self.sites, tp=self.tp):
            family = FAMILIES[name]
            families[name] = {
                "tasks": list(family.tasks),
                "status": "bound" if name not in self.unbound else "unbound",
                "served": name not in self.unbound and name not in CAPTURE_FAMILIES,
                "rl_kernel": (
                    None
                    if name in self.unbound
                    else BOUND_FAMILIES.get(name, GDN_OPERATOR if name in GDN_FAMILIES else None)
                ),
                "sglang": family.sglang,
            }
        return {
            "contract": CONTRACT,
            "engine": ENGINE,
            "mode": self.mode,
            "modules": None if self.modules is None else list(self.modules),
            "strict": self.mode == "strict",
            "tp": self.tp,
            "sglang": self.identity,
            "engine_config": dict(self.engine),
            "families": families,
            "forwards": self.forwards,
            "sites": [
                {
                    "path": site.path,
                    "families": list(site.families),
                    "implementation": site.implementation,
                    "calls": self.calls[site.path],
                }
                for site in self.sites
            ],
            "native_fallbacks": len(self.native_fallbacks),
            "readback": self.readback(),
            "overrides": list(self.overrides),
            "shadow": dict(self.shadow),
            "target_logprob": None if self.capture is None else self.capture.report(),
            "capture_error": self.capture_error,
        }


def _counted(forward: Callable[..., Any], calls: Counter, name: str) -> Callable[..., Any]:
    def counted(*args, **kwargs):
        calls[name] += 1
        return forward(*args, **kwargs)

    return counted


def install_qwen3_5_moe_sglang(
    model: torch.nn.Module,
    *,
    mode: str = "observe",
    tp: int = 1,
    server_args: Any = None,
    allow_untested: bool = False,
    capture: Any = None,
    shadow: bool = False,
    rope_theta: float | None = None,
    rope_positions: int | None = None,
    engine: Mapping[str, Any] | None = None,
    rope_op: Any = None,
    linear_backend: Any = None,
    gdn_ops: Any = None,
    modules: Iterable[str] | None = None,
) -> Qwen35MoeSGLangHandle:
    """Install the adapter on SGLang's ``Qwen3_5MoeForConditionalGeneration`` in one TP worker.

    Every refusal is collected first and raised in one error before any forward changes.
    ``capture`` is a :class:`~.logprob_capture.TargetLogprobCapture` (or ``None``); the caller
    (``srt_plugin``) wires its sampler hook. ``modules`` limits binding to the families of those
    :data:`MODULE_FAMILIES` modules (``None``: every family); the rest stay native by plan, and
    ``strict`` refuses a limited selection. A selected module for which nothing would be bound is
    refused (:func:`unserved_modules`). The capture changes no numerics and is kept either way.
    """

    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    selected = None if modules is None else frozenset(m.strip().lower() for m in modules)
    if selected is not None:
        unknown = sorted(selected - set(MODULE_FAMILIES))
        if unknown:
            raise ValueError(
                f"unknown modules {unknown}; expected some of {sorted(MODULE_FAMILIES)}"
            )
        if mode == "strict" and selected != set(MODULE_FAMILIES):
            raise ValueError(
                f"strict mode binds every module; got modules {sorted(selected)} (use partial)"
            )
    identity = sglang_identity()
    refusals: list[str] = []
    source = source_refusal(identity)
    if source is not None and (mode == "strict" or not allow_untested):
        refusals.append(source)
    # The capture changes no numerics, so it counts as bound in every mode when it is given.
    bind = {"target_logprob"} if mode == "observe" else set(BOUND_FAMILIES)
    if capture is None:
        bind.discard("target_logprob")
    gdn_ops = GDN_OPS if gdn_ops is None else gdn_ops
    if mode != "observe" and gdn_ops is not None:
        bind |= set(GDN_FAMILIES)
    else:
        bind -= set(GDN_FAMILIES)
    planned_native: dict[str, str] = {}
    if selected is not None and selected != set(MODULE_FAMILIES):
        allowed = {name for module in selected for name in MODULE_FAMILIES[module]}
        for module in sorted(set(MODULE_FAMILIES) - selected):
            for name in MODULE_FAMILIES[module]:
                if name not in CAPTURE_FAMILIES:
                    planned_native[name] = f"native by plan ({module} rollout = production)"
        bind &= allowed | set(CAPTURE_FAMILIES)
    if selected is not None:
        unserved = unserved_modules(sorted(selected), bind)
        if unserved:
            refusals.append(unserved_message(unserved))
    if set(GDN_FAMILIES) & bind and linear_backend is None:
        refusals.append("GDN binding needs SGLang's linear-attention backend (its state pool)")
    if server_args is not None:
        refusals += check_server_args(server_args, tp=tp, bind=bind)
    found = discover(model, tp=tp, bind=bind)
    refusals += found.problems
    unbound = unbound_families(found.sites, tp=tp, bind=bind)
    unbound.update({name: why for name, why in planned_native.items() if name in unbound})
    if mode == "strict" and unbound:
        refusals.append(
            "strict mode needs an RL-Kernel operator for every family; unbound: "
            + "; ".join(f"{name} ({why})" for name, why in unbound.items())
        )
    if refusals:
        raise RuntimeError("Qwen3.6 SGLang rollout: " + " | ".join(refusals))

    handle = Qwen35MoeSGLangHandle(
        mode=mode,
        tp=tp,
        identity=identity,
        sites=found.sites,
        unbound=unbound,
        engine=dict(engine or {}),
        capture=capture,
        modules=None if selected is None else tuple(sorted(selected)),
    )
    if source is not None:
        handle.overrides.append(f"allow_untested: {source}")
    if "rope" in bind:
        if rope_op is None:
            from rl_engine.backends.shared.triton.rope.qwen3_6_partial_rope import (
                TritonQwen3_6PartialRoPEOp,
            )

            rope_op = TritonQwen3_6PartialRoPEOp()
        config = getattr(model, "config", None)
        theta = rope_theta if rope_theta is not None else _rope_theta(config)
        positions = rope_positions or int(getattr(config, "max_position_embeddings", 262144))
        tables = _RopeTables(theta, positions)
        handle.engine["rope_table"] = {
            "contract": ROPE_TABLE_CONTRACT,
            "theta": theta,
            "positions": positions,
            "rotary_dim": ROTARY_DIM,
        }
    try:
        if set(GDN_FAMILIES) <= bind:
            gdn_namespaces = {
                sys.modules[type(layer.linear_attn).__module__]
                for _, kind, layer in found.layers
                if kind == "linear"
            }
            for namespace in gdn_namespaces:
                if hasattr(namespace, "_gdn_decode_fused_proj_conv"):
                    handle._set(namespace, "_gdn_decode_fused_proj_conv", False)
                    handle.overrides.append(
                        f"{namespace.__name__}._gdn_decode_fused_proj_conv: off (the bound GDN "
                        "takes the split projection; SGLang's fused proj/conv decode is bypassed)"
                    )
        for site in found.sites:
            if set(GDN_FAMILIES) <= bind and site.families == GDN_FAMILIES:
                handle._set(site.owner, "forward", bind_gdn(site.owner, linear_backend, gdn_ops))
                site.bound = GDN_OPERATOR
            if "rope" in bind and site.families == ("rope",):
                layer = site.owner
                record = handle.shadow.setdefault(site.path, {}) if shadow else None
                handle._set(layer, site.attribute, bind_rope(layer, rope_op, tables, record))
                site.bound = BOUND_FAMILIES["rope"]
        for site in found.sites:
            current = getattr(site.owner, site.attribute)
            handle._set(site.owner, site.attribute, _counted(current, handle.calls, site.path))
    except BaseException:
        handle.remove()
        raise
    return handle


def _rope_theta(config: Any) -> float:
    params = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None)
    if isinstance(params, Mapping) and "rope_theta" in params:
        return float(params["rope_theta"])
    theta = getattr(config, "rope_theta", None)
    if theta is None:
        raise RuntimeError("Qwen3.6 SGLang rollout: the model config has no rope_theta")
    return float(theta)


def guard_model_forward(handle: Qwen35MoeSGLangHandle, model: torch.nn.Module, on_forward=None):
    """Count model forwards; outside ``observe``, assert the readback after each.

    A forward that raises is not counted, nor are the site calls it made. In ``observe`` the
    readback is only reported (``handle.report()["readback"]``): observing must not stop SGLang.
    """

    original = model.forward

    def forward(*args, **kwargs):
        before = Counter(handle.calls)
        try:
            out = original(*args, **kwargs)
        except BaseException:
            handle.calls.clear()
            handle.calls.update(before)
            raise
        handle.forwards += 1
        if on_forward is not None:
            on_forward()
        if handle.mode != "observe":
            handle.assert_ran()
        return out

    handle._set(model, "forward", forward)
    what = "reported" if handle.mode == "observe" else "asserted"
    handle.overrides.append(f"model.forward: guarded (readback {what} after every forward)")
