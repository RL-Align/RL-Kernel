# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""vLLM-Ascend Qwen3 / Qwen3.6 MoE rollout model and operator integration.

Implements issue #563 task 38 on top of PR #892's Ascend rollout hooks:
- Discovers vLLM Qwen3 / Qwen3.6 MoE block, attention, and CausalLM classes.
- Normalizes vLLM ``FusedMoE`` (``w13_weight``/``w2_weight``), PR #716 HF
  (``gate_up_proj``/``down_proj``), and per-expert module weight layouts.
- Executes deterministic TP=1/EP=1 MoE forward on Ascend using existing
  ``DetGemmAscendOp`` and ``SwiGLUAscendOp`` (or a pluggable native MoE
  backend once tasks 13-22 land), with FP32 stable tie-breaking routing,
  fixed-slot FP32 reduction, and optional gated shared expert.
- Publishes LM-head rollout context for MoE ``ForCausalLM.compute_logits`` so
  ``VllmLogpOperator`` produces complete generated-token and logprob fields.
"""

from __future__ import annotations

import importlib
import weakref
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import torch

from rl_engine.integrations.common.linear_logp import (
    clear_rollout_linear_logp_context,
    publish_rollout_linear_logp_context,
)
from rl_engine.integrations.common.operators import _require_ffn_accelerator, _weight
from rl_engine.integrations.engines.rollout.vllm.adapter import VllmIntegration
from rl_engine.reference.moe_numerical._tree import adjacent_tree
from rl_engine.runtime.plan import Implementation

ASCEND_MOE_BACKEND_ID = "rlkernel.ascend.qwen3_moe.deterministic.v1"
_MOE_PATCH_MARKER = "__rl_kernel_original_vllm_moe_forward__"
_MOE_LOGITS_PATCH_MARKER = "__rl_kernel_original_vllm_moe_compute_logits__"
_MOE_ATTN_PATCH_MARKER = "__rl_kernel_original_vllm_moe_attn_init__"
_MOE_ASCEND_ATTN_PATCH_MARKER = "__rl_kernel_original_vllm_moe_ascend_attn_init__"
_MOE_ASCEND_QK_PATCH_MARKER = "__rl_kernel_original_vllm_moe_ascend_qk_init__"
_MOE_ASCEND_ATTN_BOUND_ATTR = "_rl_kernel_ascend_attention_bound"
_MOE_ASCEND_QK_BOUND_ATTR = "_rl_kernel_ascend_qk_bound"
_MOE_ASCEND_BLOCK_NORM_BOUND_ATTR = "_rl_kernel_ascend_block_norm_bound"
_MOE_WEIGHT_CACHE_ATTR = "_rl_kernel_moe_weight_cache"
# Shared with vllm/runtime.py so marked MoE attention and LM-head projections
# always hit strict GEMM and share tied-weight guards.
STRICT_PROJECTION_MARKER = "__rl_kernel_strict_attention_projection__"
STRICT_LM_HEAD_TIED_MARKER = "_rl_kernel_lm_head_tied_weight"

# Candidate vLLM model modules for Qwen3 / Qwen3.6 MoE variants.
_MOE_BLOCK_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("vllm.model_executor.models.qwen3_moe", "Qwen3MoeSparseMoeBlock"),
    ("vllm.model_executor.models.qwen3_next", "Qwen3NextSparseMoeBlock"),
    ("vllm.model_executor.models.qwen3_5_moe", "Qwen3_5MoeSparseMoeBlock"),
    ("vllm.model_executor.models.qwen3_6_moe", "Qwen3_6MoeSparseMoeBlock"),
)

_MOE_CAUSAL_LM_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("vllm.model_executor.models.qwen3_moe", "Qwen3MoeForCausalLM"),
    ("vllm.model_executor.models.qwen3_next", "Qwen3NextForCausalLM"),
    ("vllm.model_executor.models.qwen3_5_moe", "Qwen3_5MoeForCausalLM"),
    ("vllm.model_executor.models.qwen3_6_moe", "Qwen3_6MoeForCausalLM"),
)

_MOE_ATTENTION_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("vllm.model_executor.models.qwen3_moe", "Qwen3MoeAttention"),
    ("vllm.model_executor.models.qwen3_next", "Qwen3NextAttention"),
    ("vllm.model_executor.models.qwen3_5_moe", "Qwen3_5MoeAttention"),
    ("vllm.model_executor.models.qwen3_6_moe", "Qwen3_6MoeAttention"),
)

_MOE_MODEL_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("vllm.model_executor.models.qwen3_moe", "Qwen3MoeModel"),
    ("vllm.model_executor.models.qwen3_next", "Qwen3NextModel"),
    ("vllm.model_executor.models.qwen3_5_moe", "Qwen3_5MoeModel"),
    ("vllm.model_executor.models.qwen3_6_moe", "Qwen3_6MoeModel"),
)


@dataclass(frozen=True)
class Qwen3MoeRolloutWeights:
    """Normalized weight view extracted from a vLLM MoE block."""

    layout: str
    router_weight: torch.Tensor
    num_experts: int
    top_k: int
    renormalize: bool
    scoring_func: str
    # Logical per-expert weights indexed by expert id e in [0, num_experts):
    # gate_weights[e]: [I, H], up_weights[e]: [I, H], down_weights[e]: [H, I]
    expert_gate_weights: tuple[torch.Tensor, ...]
    expert_up_weights: tuple[torch.Tensor, ...]
    expert_down_weights: tuple[torch.Tensor, ...]
    shared_gate_weight: torch.Tensor | None = None
    shared_up_weight: torch.Tensor | None = None
    shared_down_weight: torch.Tensor | None = None
    shared_expert_gate_weight: torch.Tensor | None = None


def _discover_classes(candidates: Iterable[tuple[str, str]]) -> tuple[type[Any], ...]:
    resolved: list[type[Any]] = []
    seen: set[type[Any]] = set()
    for module_name, class_name in candidates:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        cls = getattr(module, class_name, None)
        if isinstance(cls, type) and cls not in seen:
            seen.add(cls)
            resolved.append(cls)
    return tuple(resolved)


def discover_qwen_moe_block_classes() -> tuple[type[Any], ...]:
    """Return installed vLLM Qwen3 / Qwen3.6 MoE block classes."""

    return _discover_classes(_MOE_BLOCK_CANDIDATES)


def discover_qwen_moe_causal_lm_classes() -> tuple[type[Any], ...]:
    """Return installed vLLM Qwen3 / Qwen3.6 MoE CausalLM classes."""

    return _discover_classes(_MOE_CAUSAL_LM_CANDIDATES)


def discover_qwen_moe_attention_classes() -> tuple[type[Any], ...]:
    """Return installed vLLM Qwen3 / Qwen3.6 MoE attention classes."""

    return _discover_classes(_MOE_ATTENTION_CANDIDATES)


def discover_qwen_moe_model_classes() -> tuple[type[Any], ...]:
    """Return installed vLLM Qwen3 / Qwen3.6 MoE backbone model classes."""

    return _discover_classes(_MOE_MODEL_CANDIDATES)


def _patch_moe_class_attr(cls: Any, name: str, value: Any) -> None:
    """Delegate class attribute patching to runtime._patch_class_attr for undo parity."""

    from . import runtime as vllm_runtime

    vllm_runtime._patch_class_attr(cls, name, value)


def _record_hook_entries(
    integration: VllmIntegration,
    slot: str,
    hooks: Iterable[str],
) -> None:
    existing_hook = integration.readback()["installed_hooks"].get(slot, "")
    parts = [p for p in existing_hook.split(",") if p]
    for hook in hooks:
        if hook not in parts:
            parts.append(hook)
    if parts:
        integration.record_installed_hook(slot, ",".join(parts))


def _vllm_moe_parallel_world_sizes() -> tuple[int, int]:
    """Return (tp_world_size, ep_world_size) from vLLM parallel state (fail-closed)."""

    try:
        import vllm.distributed as vllm_dist

        tp_world = int(vllm_dist.get_tensor_model_parallel_world_size())
    except Exception as exc:
        raise RuntimeError(
            "strict Ascend rollout MoE failed to query vLLM TP world size"
        ) from exc

    get_ep_group = getattr(vllm_dist, "get_ep_group", None)
    if not callable(get_ep_group):
        raise RuntimeError(
            "strict Ascend rollout MoE requires vllm.distributed.get_ep_group to verify EP=1"
        )
    try:
        ep_group = get_ep_group()
        ep_world = int(ep_group.world_size)
    except Exception as exc:
        raise RuntimeError(
            "strict Ascend rollout MoE failed to query vLLM EP world size"
        ) from exc
    return tp_world, ep_world


def _split_gate_up_2d(weight: torch.Tensor, name: str) -> tuple[torch.Tensor, torch.Tensor]:
    if weight.ndim != 2 or weight.size(0) % 2 != 0:
        raise ValueError(f"{name} must be 2-D [2*I, H], got {tuple(weight.shape)}")
    gate, up = weight.chunk(2, dim=0)
    return gate.contiguous(), up.contiguous()


def _extract_shared_expert_raw_weights(
    module: Any,
) -> tuple[
    str | None,
    tuple[torch.Tensor, ...],
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Return raw shared-expert weight tensors before any chunk/contiguous copy."""

    shared = getattr(module, "shared_expert", None)
    if shared is None:
        shared = getattr(module, "shared_experts", None)
    if shared is None:
        return None, (), None, None

    gate_up_proj = getattr(shared, "gate_up_proj", None)
    if gate_up_proj is not None:
        shared_kind = "fused"
        gate_up_tensors = (_weight(gate_up_proj, "shared_expert.gate_up_proj"),)
    else:
        gate_proj = getattr(shared, "gate_proj", None)
        up_proj = getattr(shared, "up_proj", None)
        if gate_proj is None or up_proj is None:
            raise RuntimeError(
                "strict Ascend MoE shared_expert must expose gate_up_proj or gate_proj/up_proj"
            )
        shared_kind = "split"
        gate_up_tensors = (
            _weight(gate_proj, "shared_expert.gate_proj"),
            _weight(up_proj, "shared_expert.up_proj"),
        )
    down_proj = getattr(shared, "down_proj", None)
    if down_proj is None:
        raise RuntimeError("strict Ascend MoE shared_expert is missing down_proj")
    down_w = _weight(down_proj, "shared_expert.down_proj")

    shared_gate_mod = getattr(module, "shared_expert_gate", None)
    shared_gate_w = (
        _weight(shared_gate_mod, "shared_expert_gate")
        if shared_gate_mod is not None
        else None
    )
    return shared_kind, gate_up_tensors, down_w, shared_gate_w


def _resolve_moe_config(module: Any, num_experts: int) -> tuple[int, bool, str]:
    experts = getattr(module, "experts", None)
    top_k = getattr(module, "top_k", None)
    if top_k is None:
        top_k = getattr(module, "num_experts_per_tok", None)
    if top_k is None and experts is not None:
        top_k = getattr(experts, "top_k", None)
    if top_k is None:
        raise RuntimeError("strict Ascend MoE block is missing top_k / num_experts_per_tok")
    top_k_int = int(top_k)
    if top_k_int < 1 or top_k_int > num_experts:
        raise ValueError(f"invalid MoE top_k={top_k_int} for num_experts={num_experts}")

    renormalize = getattr(module, "renormalize", None)
    if renormalize is None:
        renormalize = getattr(module, "norm_topk_prob", None)
    if renormalize is None and experts is not None:
        renormalize = getattr(experts, "renormalize", None)
    if renormalize is None:
        raise RuntimeError("strict Ascend MoE block is missing renormalize / norm_topk_prob")
    if not isinstance(renormalize, bool):
        raise TypeError(
            f"strict Ascend MoE renormalize must be a bool, got {type(renormalize).__name__}"
        )

    scoring_func = getattr(module, "scoring_func", None)
    if scoring_func is None and experts is not None:
        scoring_func = getattr(experts, "scoring_func", None)
    scoring_name = "softmax" if scoring_func is None else str(scoring_func).strip().lower()
    if scoring_name != "softmax":
        raise RuntimeError(
            f"unsupported Ascend MoE scoring_func {scoring_name!r}; "
            "strict Qwen3/Qwen3.6 MoE rollout only supports 'softmax' "
            "(contract moe.softmax_fixed_tree.v1)"
        )
    return top_k_int, renormalize, scoring_name


def _tensor_cache_signature(tensor: torch.Tensor) -> tuple[Any, ...] | None:
    if tensor.is_inference():
        # PyTorch inference tensors do not track _version, so in-place writes
        # cannot be detected safely; bypass caching for them.
        return None
    return (
        int(tensor.data_ptr()),
        int(tensor._version),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        str(tensor.device),
    )


def _build_weight_cache_key(
    meta: tuple[Any, ...],
    raw_tensors: tuple[torch.Tensor, ...],
) -> tuple[Any, ...] | None:
    signatures: list[tuple[Any, ...]] = []
    for tensor in raw_tensors:
        sig = _tensor_cache_signature(tensor)
        if sig is None:
            return None
        signatures.append(sig)
    return (meta, tuple(signatures))


def _lookup_weight_cache(
    module: Any,
    cache_key: tuple[Any, ...] | None,
    raw_tensors: tuple[torch.Tensor, ...],
) -> Qwen3MoeRolloutWeights | None:
    if cache_key is None:
        return None
    cached = getattr(module, _MOE_WEIGHT_CACHE_ATTR, None)
    if not isinstance(cached, tuple) or len(cached) != 3:
        return None
    cached_key, cached_refs, cached_weights = cached
    if cached_key != cache_key or len(cached_refs) != len(raw_tensors):
        return None
    for ref, tensor in zip(cached_refs, raw_tensors, strict=True):
        if ref() is not tensor:
            return None
    return cached_weights


def _store_weight_cache(
    module: Any,
    cache_key: tuple[Any, ...] | None,
    raw_tensors: tuple[torch.Tensor, ...],
    weights: Qwen3MoeRolloutWeights,
) -> None:
    if cache_key is None:
        return
    try:
        refs = tuple(weakref.ref(tensor) for tensor in raw_tensors)
        setattr(module, _MOE_WEIGHT_CACHE_ATTR, (cache_key, refs, weights))
    except (AttributeError, TypeError):
        pass


def extract_qwen3_moe_weights(module: Any) -> Qwen3MoeRolloutWeights:
    """Extract normalized router, routed-expert, and shared-expert weights.

    Caches normalized/transposed weight views per module keyed on raw tensor
    identity (weakref), ``data_ptr()``, ``_version``, shape, stride, dtype,
    device, and MoE config so repeated forwards avoid redundant transposes
    while immediately invalidating on weight swaps or in-place updates.
    """

    gate_module = getattr(module, "gate", None)
    if gate_module is None:
        raise RuntimeError("strict Ascend MoE block is missing router gate module")
    raw_router_weight = _weight(gate_module, "gate")
    if raw_router_weight.ndim != 2:
        raise ValueError(
            f"MoE router weight must be 2-D [E, H], got {tuple(raw_router_weight.shape)}"
        )
    num_experts, hidden_size = int(raw_router_weight.size(0)), int(raw_router_weight.size(1))
    top_k, renormalize, scoring_func = _resolve_moe_config(module, num_experts)

    experts = getattr(module, "experts", None)
    if experts is None:
        raise RuntimeError("strict Ascend MoE block is missing experts container")

    w13 = getattr(experts, "w13_weight", None)
    w2 = getattr(experts, "w2_weight", None)
    hf_gate_up = getattr(experts, "gate_up_proj", None)
    hf_down = getattr(experts, "down_proj", None)

    per_expert_raw: list[tuple[str, tuple[torch.Tensor, ...], torch.Tensor]] = []
    raw_tensors_list: list[torch.Tensor] = [raw_router_weight]

    if isinstance(w13, torch.Tensor) and isinstance(w2, torch.Tensor):
        # vLLM FusedMoE layout: w13 [E, 2*I, H], w2 [E, H, I]
        if w13.ndim != 3 or w2.ndim != 3:
            raise ValueError(
                f"FusedMoE weights must be 3-D, got w13={tuple(w13.shape)} w2={tuple(w2.shape)}"
            )
        if int(w13.size(0)) != num_experts or int(w2.size(0)) != num_experts:
            raise ValueError("FusedMoE expert count does not match router gate")
        if int(w13.size(2)) != hidden_size or int(w2.size(1)) != hidden_size:
            raise ValueError("FusedMoE hidden dimension does not match router gate")
        layout = "vllm_fused_moe"
        raw_tensors_list.extend((w13, w2))
    elif isinstance(hf_gate_up, torch.Tensor) and isinstance(hf_down, torch.Tensor):
        # PR #716 / HF Qwen3.6 layout:
        # gate_up_proj [E, H, 2*I], down_proj [E, I, H]
        if hf_gate_up.ndim != 3 or hf_down.ndim != 3:
            raise ValueError(
                "HF MoE weights must be 3-D, got "
                f"gate_up_proj={tuple(hf_gate_up.shape)} down_proj={tuple(hf_down.shape)}"
            )
        if int(hf_gate_up.size(0)) != num_experts or int(hf_down.size(0)) != num_experts:
            raise ValueError("HF MoE expert count does not match router gate")
        if int(hf_gate_up.size(1)) != hidden_size or int(hf_down.size(2)) != hidden_size:
            raise ValueError("HF MoE hidden dimension does not match router gate")
        layout = "qwen36_hf_transposed"
        raw_tensors_list.extend((hf_gate_up, hf_down))
    elif isinstance(experts, Iterable):
        expert_modules = list(experts)
        if len(expert_modules) != num_experts:
            raise ValueError(
                f"MoE expert module count {len(expert_modules)} != router experts {num_experts}"
            )
        layout = "per_expert_modules"
        for idx, expert in enumerate(expert_modules):
            gate_up_mod = getattr(expert, "gate_up_proj", None)
            if gate_up_mod is not None:
                gu_w = _weight(gate_up_mod, f"experts[{idx}].gate_up_proj")
                d_w = _weight(getattr(expert, "down_proj"), f"experts[{idx}].down_proj")
                per_expert_raw.append(("fused", (gu_w,), d_w))
                raw_tensors_list.extend((gu_w, d_w))
            else:
                g_w = _weight(getattr(expert, "gate_proj"), f"experts[{idx}].gate_proj")
                u_w = _weight(getattr(expert, "up_proj"), f"experts[{idx}].up_proj")
                d_w = _weight(getattr(expert, "down_proj"), f"experts[{idx}].down_proj")
                per_expert_raw.append(("split", (g_w, u_w), d_w))
                raw_tensors_list.extend((g_w, u_w, d_w))
    else:
        raise RuntimeError(
            "unsupported vLLM MoE experts layout; expected w13_weight/w2_weight, "
            "gate_up_proj/down_proj, or iterable per-expert modules"
        )

    shared_kind, shared_gu_raw, shared_down_raw, shared_gate_raw = (
        _extract_shared_expert_raw_weights(module)
    )
    raw_tensors_list.extend(shared_gu_raw)
    if shared_down_raw is not None:
        raw_tensors_list.append(shared_down_raw)
    if shared_gate_raw is not None:
        raw_tensors_list.append(shared_gate_raw)

    raw_tensors = tuple(raw_tensors_list)
    meta = (
        layout,
        num_experts,
        top_k,
        renormalize,
        scoring_func,
        shared_kind,
        shared_gate_raw is not None,
    )
    cache_key = _build_weight_cache_key(meta, raw_tensors)
    cached_weights = _lookup_weight_cache(module, cache_key, raw_tensors)
    if cached_weights is not None:
        return cached_weights

    router_weight = raw_router_weight.contiguous()
    gate_list: list[torch.Tensor] = []
    up_list: list[torch.Tensor] = []
    down_list: list[torch.Tensor] = []

    if layout == "vllm_fused_moe":
        assert isinstance(w13, torch.Tensor) and isinstance(w2, torch.Tensor)
        for idx in range(num_experts):
            g_w, u_w = _split_gate_up_2d(w13[idx], f"experts.w13_weight[{idx}]")
            gate_list.append(g_w)
            up_list.append(u_w)
            down_list.append(w2[idx].contiguous())
    elif layout == "qwen36_hf_transposed":
        assert isinstance(hf_gate_up, torch.Tensor) and isinstance(hf_down, torch.Tensor)
        for idx in range(num_experts):
            # Transpose [H, 2*I] -> [2*I, H] and [I, H] -> [H, I] for linear().
            g_w, u_w = _split_gate_up_2d(
                hf_gate_up[idx].t().contiguous(),
                f"experts.gate_up_proj[{idx}]",
            )
            gate_list.append(g_w)
            up_list.append(u_w)
            down_list.append(hf_down[idx].t().contiguous())
    else:
        for idx, (kind, gu_tensors, d_w) in enumerate(per_expert_raw):
            if kind == "fused":
                g_w, u_w = _split_gate_up_2d(gu_tensors[0], f"experts[{idx}].gate_up_proj")
            else:
                g_w = gu_tensors[0].contiguous()
                u_w = gu_tensors[1].contiguous()
            gate_list.append(g_w)
            up_list.append(u_w)
            down_list.append(d_w.contiguous())

    shared_gate_w: torch.Tensor | None = None
    shared_up_w: torch.Tensor | None = None
    shared_down_w: torch.Tensor | None = None
    shared_expert_gate_w: torch.Tensor | None = None
    if shared_kind == "fused":
        shared_gate_w, shared_up_w = _split_gate_up_2d(
            shared_gu_raw[0], "shared_expert.gate_up_proj"
        )
        assert shared_down_raw is not None
        shared_down_w = shared_down_raw.contiguous()
    elif shared_kind == "split":
        shared_gate_w = shared_gu_raw[0].contiguous()
        shared_up_w = shared_gu_raw[1].contiguous()
        assert shared_down_raw is not None
        shared_down_w = shared_down_raw.contiguous()
    if shared_gate_raw is not None:
        shared_expert_gate_w = shared_gate_raw.contiguous()

    weights = Qwen3MoeRolloutWeights(
        layout=layout,
        router_weight=router_weight,
        num_experts=num_experts,
        top_k=top_k,
        renormalize=renormalize,
        scoring_func=scoring_func,
        expert_gate_weights=tuple(gate_list),
        expert_up_weights=tuple(up_list),
        expert_down_weights=tuple(down_list),
        shared_gate_weight=shared_gate_w,
        shared_up_weight=shared_up_w,
        shared_down_weight=shared_down_w,
        shared_expert_gate_weight=shared_expert_gate_w,
    )
    _store_weight_cache(module, cache_key, raw_tensors, weights)
    return weights


def _fixed_pairwise_row_sum(values: torch.Tensor) -> torch.Tensor:
    """Reduce ``[T, N]`` FP32 rows via the shared Task 31 ``adjacent_tree``."""

    if values.ndim != 2:
        raise ValueError(f"values must be 2-D [T, N], got {tuple(values.shape)}")
    if int(values.size(1)) < 1:
        raise ValueError("values must have at least one column")
    return adjacent_tree(values.to(dtype=torch.float32)).unsqueeze(1)


def _fixed_softmax_fp32(logits: torch.Tensor) -> torch.Tensor:
    """Row-wise FP32 softmax with explicit max, exp, and shared adjacent tree."""

    logits_fp32 = logits.to(dtype=torch.float32)
    row_max = logits_fp32.max(dim=-1, keepdim=True).values
    exp_vals = torch.exp(logits_fp32 - row_max)
    denom = _fixed_pairwise_row_sum(exp_vals)
    return exp_vals / denom


def route_tokens_deterministic(
    router_logits: torch.Tensor,
    *,
    top_k: int,
    renormalize: bool = True,
    scoring_func: str = "softmax",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute FP32 router weights and stable tie-breaking top-k indices.

    Matches Task 31 ``route_fixed_tree`` (``moe.softmax_fixed_tree.v1``):
    raw FP32 logits with stable descending ``argsort`` (smaller expert ID wins
    ties) and the shared ``adjacent_tree`` reduction for softmax and optional
    top-k renormalization.
    """

    if router_logits.ndim != 2:
        raise ValueError(f"router_logits must be 2-D [T, E], got {tuple(router_logits.shape)}")
    if scoring_func != "softmax":
        raise RuntimeError(
            f"unsupported Ascend MoE scoring_func {scoring_func!r}; "
            "strict Qwen3/Qwen3.6 MoE rollout only supports 'softmax' "
            "(contract moe.softmax_fixed_tree.v1)"
        )
    logits_fp32 = router_logits.to(dtype=torch.float32)
    probs = _fixed_softmax_fp32(logits_fp32)

    # Stable descending argsort on raw FP32 logits (before softmax rounding)
    # avoids underflow ties in probs while breaking exact ties by ascending ID.
    order = torch.argsort(logits_fp32, dim=-1, descending=True, stable=True)
    topk_indices = order[:, :top_k].contiguous()
    topk_weights = torch.gather(probs, dim=-1, index=topk_indices)
    if renormalize:
        denom = _fixed_pairwise_row_sum(topk_weights)
        topk_weights = topk_weights / denom
    return topk_weights, topk_indices


def _validate_router_outputs(
    topk_weights: Any,
    topk_indices: Any,
    *,
    router_logits: torch.Tensor,
    num_experts: int,
    top_k: int,
    check_values: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Contract validation for router outputs.

    Metadata checks (type, shape, device, dtype) always run with zero host
    synchronization. Expensive value checks (finite, bounds, uniqueness) run
    only when ``check_values=True`` (custom router backends), using a single
    combined device-side predicate so the happy path does at most one D2H sync.
    """

    if not isinstance(topk_weights, torch.Tensor) or not isinstance(topk_indices, torch.Tensor):
        raise TypeError("router_backend must return a (topk_weights, topk_indices) tensor pair")
    expected_shape = (int(router_logits.size(0)), top_k)
    if tuple(topk_weights.shape) != expected_shape or tuple(topk_indices.shape) != expected_shape:
        raise ValueError(
            f"router outputs must have shape {expected_shape}, got "
            f"weights={tuple(topk_weights.shape)} indices={tuple(topk_indices.shape)}"
        )
    if topk_weights.device != router_logits.device or topk_indices.device != router_logits.device:
        raise ValueError(
            f"router outputs must stay on {router_logits.device}, got "
            f"weights={topk_weights.device} indices={topk_indices.device}"
        )
    if topk_indices.is_floating_point() or topk_indices.dtype == torch.bool:
        raise TypeError(f"router topk_indices must be an integer tensor, got {topk_indices.dtype}")
    if topk_weights.dtype != torch.float32:
        raise TypeError(f"router topk_weights must be float32, got {topk_weights.dtype}")
    if check_values and topk_weights.numel() > 0:
        valid = torch.isfinite(topk_weights).all()
        valid = valid & (topk_indices >= 0).all() & (topk_indices < num_experts).all()
        if top_k > 1:
            sorted_ids, _ = torch.sort(topk_indices, dim=-1)
            valid = valid & ~(sorted_ids[:, 1:] == sorted_ids[:, :-1]).any()
        if not bool(valid.item()):
            if not bool(torch.isfinite(topk_weights).all().item()):
                raise ValueError("router topk_weights must be finite")
            min_id = int(topk_indices.min().item())
            max_id = int(topk_indices.max().item())
            if min_id < 0 or max_id >= num_experts:
                raise ValueError(
                    f"router topk_indices out of range [0, {num_experts}): "
                    f"min={min_id}, max={max_id}"
                )
            raise ValueError("router topk_indices must not contain duplicate experts per token")
    return topk_weights, topk_indices


def pairwise_combine_slots(weighted_slots: torch.Tensor) -> torch.Tensor:
    """Combine ``[T, K, H]`` FP32 slot contributions via Task 31 ``adjacent_tree``."""

    if weighted_slots.ndim != 3:
        raise ValueError(
            f"weighted_slots must be 3-D [T, K, H], got {tuple(weighted_slots.shape)}"
        )
    if int(weighted_slots.size(1)) < 1:
        raise ValueError("weighted_slots must have at least one slot")
    return adjacent_tree(weighted_slots.to(dtype=torch.float32))


def _is_graph_capturing() -> bool:
    """Return True when Dynamo compilation or ACL/CUDA stream graph capture is active."""

    if torch._dynamo.is_compiling():
        return True
    for backend_name in ("npu", "cuda"):
        backend = getattr(torch, backend_name, None)
        probe = getattr(backend, "is_current_stream_capturing", None)
        if callable(probe):
            try:
                if bool(probe()):
                    return True
            except Exception:
                pass
    try:
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX
    except ImportError:
        return False
    return bool(getattr(_EXTRA_CTX, "capturing", False))


def _require_eager_moe_execution() -> None:
    if _is_graph_capturing():
        raise RuntimeError(
            "deterministic Ascend MoE rollout routing does not support graph capture; "
            "enforce_eager=True is required"
        )


class VllmAscendMoEOperator:
    """Deterministic vLLM-Ascend rollout operator for Qwen3 / Qwen3.6 MoE blocks.

    Runs TP=1 / EP=1 rollout inference using ``DetGemmAscendOp`` and
    ``SwiGLUAscendOp`` (or a pluggable ``moe_backend`` callable once native
    Ascend MoE kernels from tasks 13-22 are available).
    """

    backend_id = ASCEND_MOE_BACKEND_ID
    is_batch_invariant = True

    def __init__(
        self,
        *,
        gemm_factory: Callable[[], Any] | None = None,
        swiglu_factory: Callable[[], Any] | None = None,
        moe_backend: Callable[[torch.Tensor, Qwen3MoeRolloutWeights], torch.Tensor] | None = None,
        router_backend: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> None:
        self._gemm_factory = gemm_factory
        self._swiglu_factory = swiglu_factory
        self._moe_backend = moe_backend
        self._router_backend = router_backend
        self._gemm: Any | None = None
        self._swiglu: Any | None = None
        self._last_provenance: dict[str, Any] = {}

    def _resolve_gemm(self) -> Any:
        if self._gemm is None:
            if self._gemm_factory is not None:
                self._gemm = self._gemm_factory()
            else:
                from rl_engine.backends.ascend.gemm.det_gemm import DetGemmAscendOp

                self._gemm = DetGemmAscendOp()
        return self._gemm

    def _resolve_swiglu(self) -> Any:
        if self._swiglu is None:
            if self._swiglu_factory is not None:
                self._swiglu = self._swiglu_factory()
            else:
                from rl_engine.backends.ascend.activation.swiglu import SwiGLUAscendOp

                self._swiglu = SwiGLUAscendOp()
        return self._swiglu

    def _run_per_expert_baseline(
        self,
        hidden_2d: torch.Tensor,
        weights: Qwen3MoeRolloutWeights,
    ) -> torch.Tensor:
        """Batch-invariant TP=1/EP=1 MoE forward over DetGemm + SwiGLU."""

        _require_eager_moe_execution()
        gemm = self._resolve_gemm()
        swiglu = self._resolve_swiglu()
        num_tokens, hidden_size = int(hidden_2d.size(0)), int(hidden_2d.size(1))
        if num_tokens == 0:
            return hidden_2d.clone()

        router_logits = gemm.linear(hidden_2d, weights.router_weight)
        router_fn = (
            self._router_backend
            if self._router_backend is not None
            else route_tokens_deterministic
        )
        raw_weights, raw_indices = router_fn(
            router_logits,
            top_k=weights.top_k,
            renormalize=weights.renormalize,
            scoring_func=weights.scoring_func,
        )
        check_router_values = (
            self._router_backend is not None
            and not bool(getattr(self._router_backend, "skip_runtime_value_checks", False))
        )
        topk_weights, topk_indices = _validate_router_outputs(
            raw_weights,
            raw_indices,
            router_logits=router_logits,
            num_experts=weights.num_experts,
            top_k=weights.top_k,
            check_values=check_router_values,
        )

        # Store per-slot expert outputs in [T, top_k, H], then reduce across
        # slots with Task 31's fixed pairwise FP32 tree so the result is
        # invariant to batching and expert dispatch order. Group tokens by
        # expert via a single stable argsort + bincount (one host read per
        # layer instead of E per-expert .nonzero() host syncs).
        slot_outputs = torch.zeros(
            (num_tokens, weights.top_k, hidden_size),
            dtype=torch.float32,
            device=hidden_2d.device,
        )
        flat_experts = topk_indices.reshape(-1).to(dtype=torch.int64)
        order = torch.argsort(flat_experts, stable=True)
        counts = torch.bincount(flat_experts, minlength=weights.num_experts).tolist()
        token_order = torch.div(order, weights.top_k, rounding_mode="floor")
        slot_order = order.remainder(weights.top_k)

        offset = 0
        for expert_id, count in enumerate(counts):
            if count == 0:
                continue
            next_offset = offset + count
            token_ids = token_order[offset:next_offset]
            slot_ids = slot_order[offset:next_offset]
            offset = next_offset
            expert_in = hidden_2d.index_select(0, token_ids).contiguous()
            gate_out = gemm.linear(expert_in, weights.expert_gate_weights[expert_id])
            up_out = gemm.linear(expert_in, weights.expert_up_weights[expert_id])
            activated = swiglu(gate_out, up_out)
            expert_out = gemm.linear(activated, weights.expert_down_weights[expert_id])
            slot_outputs[token_ids, slot_ids] = expert_out.to(dtype=torch.float32)

        acc = pairwise_combine_slots(slot_outputs * topk_weights.unsqueeze(-1))

        if weights.shared_gate_weight is not None:
            assert weights.shared_up_weight is not None
            assert weights.shared_down_weight is not None
            s_gate = gemm.linear(hidden_2d, weights.shared_gate_weight)
            s_up = gemm.linear(hidden_2d, weights.shared_up_weight)
            s_act = swiglu(s_gate, s_up)
            s_out = gemm.linear(s_act, weights.shared_down_weight).to(dtype=torch.float32)
            if weights.shared_expert_gate_weight is not None:
                gate_val = gemm.linear(hidden_2d, weights.shared_expert_gate_weight).to(
                    dtype=torch.float32
                )
                s_out = s_out * torch.sigmoid(gate_val)
            acc = acc + s_out

        return acc.to(dtype=hidden_2d.dtype)

    @property
    def provenance(self) -> Mapping[str, Any]:
        return {
            "interface": "vllm.moe.forward",
            "operator": self.backend_id,
            "runtime_platform": "npu",
            "fallback": False,
            "execution": dict(self._last_provenance),
        }

    def __call__(self, module: Any, hidden_states: torch.Tensor) -> torch.Tensor:
        _require_eager_moe_execution()
        platform = _require_ffn_accelerator(hidden_states)
        if platform != "npu":
            raise RuntimeError(f"VllmAscendMoEOperator requires NPU tensors, got {platform}")
        tp_world, ep_world = _vllm_moe_parallel_world_sizes()
        if tp_world != 1 or ep_world != 1:
            raise RuntimeError(
                "strict Ascend rollout MoE requires TP=1 and EP=1, "
                f"got TP={tp_world} EP={ep_world}"
            )
        weights = extract_qwen3_moe_weights(module)
        input_shape = hidden_states.shape
        hidden_2d = hidden_states.reshape(-1, input_shape[-1]).contiguous()
        if self._moe_backend is not None:
            out_2d = self._moe_backend(hidden_2d, weights)
            actual_backend = getattr(self._moe_backend, "backend_id", self.backend_id)
            gemm_backend_id = "delegated_to_moe_backend"
            router_backend_id = "delegated_to_moe_backend"
            router_cross_platform_exact_declared = False
            router_runtime_value_checks = False
            combine_order = "delegated_to_moe_backend"
        else:
            out_2d = self._run_per_expert_baseline(hidden_2d, weights)
            actual_backend = self.backend_id
            gemm_backend_id = "rlkernel.ascend.det_gemm"
            router_backend_id = (
                getattr(self._router_backend, "backend_id", "custom_router_backend")
                if self._router_backend is not None
                else "fp32_fixed_tree_stable_topk"
            )
            router_cross_platform_exact_declared = bool(
                getattr(self._router_backend, "cross_platform_exact", False)
                if self._router_backend is not None
                else False
            )
            router_runtime_value_checks = (
                self._router_backend is not None
                and not bool(getattr(self._router_backend, "skip_runtime_value_checks", False))
            )
            combine_order = "fixed_slot_pairwise_fp32"

        self._last_provenance = {
            "framework_layout": "vllm_ascend_moe",
            "weight_layout": weights.layout,
            "tp_world_size": tp_world,
            "ep_world_size": ep_world,
            "num_experts": weights.num_experts,
            "top_k": weights.top_k,
            "renormalize": weights.renormalize,
            "scoring_func": weights.scoring_func,
            "has_shared_expert": weights.shared_gate_weight is not None,
            "has_shared_expert_gate": weights.shared_expert_gate_weight is not None,
            "runtime_platform": "npu",
            "actual_backend": actual_backend,
            "gemm_backend": gemm_backend_id,
            "router_backend": router_backend_id,
            "router_cross_platform_exact_declared": router_cross_platform_exact_declared,
            "router_runtime_value_checks": router_runtime_value_checks,
            "combine_order": combine_order,
            "fallback": False,
            "triton_used": False,
        }
        return out_2d.reshape(*input_shape)


def _is_moe_module(module: Any) -> bool:
    return hasattr(module, "gate") and hasattr(module, "experts")


class _VllmAscendFFNDispatcher:
    """Route dense FFN blocks and MoE blocks under one installed ``ffn`` slot."""

    def __init__(
        self,
        *,
        dense_operator: Any | None,
        moe_operator: VllmAscendMoEOperator,
    ) -> None:
        self._dense_operator = dense_operator
        self._moe_operator = moe_operator
        self._last_selected: Any = moe_operator

    @property
    def backend_id(self) -> str:
        return str(getattr(self._last_selected, "backend_id", ASCEND_MOE_BACKEND_ID))

    @property
    def provenance(self) -> Mapping[str, Any]:
        return getattr(self._last_selected, "provenance", {})

    def bind_packed_inference(self, module: Any) -> tuple[int, int]:
        if self._dense_operator is None:
            raise RuntimeError("dense FFN operator is not installed for packed inference binding")
        return self._dense_operator.bind_packed_inference(module)

    def __call__(self, module: Any, hidden_states: torch.Tensor) -> torch.Tensor:
        if _is_moe_module(module):
            self._last_selected = self._moe_operator
            return self._moe_operator(module, hidden_states)
        if self._dense_operator is None:
            raise RuntimeError("dense FFN module executed without a dense FFN operator")
        self._last_selected = self._dense_operator
        return self._dense_operator(module, hidden_states)


def patch_qwen_moe_ffn(
    integration: VllmIntegration,
    *,
    moe_classes: Iterable[type[Any]] | None = None,
    moe_operator: VllmAscendMoEOperator | None = None,
) -> tuple[str, ...]:
    """Patch discovered Qwen3 / Qwen3.6 MoE blocks to route through ``integration``."""

    resolved = tuple(
        dict.fromkeys(
            discover_qwen_moe_block_classes() if moe_classes is None else moe_classes
        )
    )
    if not resolved:
        return ()

    if integration.plan.implementation_for("ffn", "rollout") is Implementation.RL_KERNEL:
        existing_ffn = integration._rl_kernel_operators.get("ffn")
        operator = moe_operator if moe_operator is not None else VllmAscendMoEOperator()
        if isinstance(existing_ffn, _VllmAscendFFNDispatcher):
            existing_ffn._moe_operator = operator
        else:
            dispatcher = _VllmAscendFFNDispatcher(
                dense_operator=existing_ffn,
                moe_operator=operator,
            )
            integration.install_operator("ffn", dispatcher)

    installed: list[str] = []
    for cls in resolved:
        if hasattr(cls, _MOE_PATCH_MARKER):
            continue
        original = cls.forward

        def wrapped(
            instance: Any,
            hidden_states: Any,
            *,
            _original: Any = original,
        ) -> Any:
            def native(_module: Any, value: Any) -> Any:
                return _original(instance, value)

            return integration.execute("ffn", native, instance, hidden_states)

        _patch_moe_class_attr(cls, _MOE_PATCH_MARKER, original)
        _patch_moe_class_attr(cls, "forward", wrapped)
        installed.append(f"{cls.__module__}.{cls.__name__}.forward")

    if installed:
        _record_hook_entries(integration, "ffn", installed)
    return tuple(installed)


def patch_qwen_moe_compute_logits(
    integration: VllmIntegration,
    *,
    causal_lm_classes: Iterable[type[Any]] | None = None,
    get_pp_group_fn: Callable[[], Any] | None = None,
    get_tp_group_fn: Callable[[], Any] | None = None,
) -> tuple[str, ...]:
    """Patch MoE CausalLM ``compute_logits`` to publish rollout linear-logp context.

    Mirrors ``runtime._patch_qwen_compute_logits`` Ascend LogP safety guards
    (#1375): clears stale context, rejects tied embeddings, enforces untied
    padded LM-head and TP=1, and verifies deterministic GEMM execution before
    publishing context.
    """

    resolved = tuple(
        dict.fromkeys(
            discover_qwen_moe_causal_lm_classes()
            if causal_lm_classes is None
            else causal_lm_classes
        )
    )
    if not resolved:
        return ()

    if get_pp_group_fn is None or get_tp_group_fn is None:
        from vllm.distributed import get_pp_group, get_tp_group

        if get_pp_group_fn is None:
            get_pp_group_fn = get_pp_group
        if get_tp_group_fn is None:
            get_tp_group_fn = get_tp_group

    installed: list[str] = []
    for cls in resolved:
        if hasattr(cls, _MOE_LOGITS_PATCH_MARKER):
            continue
        original = cls.compute_logits

        def wrapped(
            instance: Any,
            hidden_states: Any,
            *,
            _original: Any = original,
            _get_pp: Callable[[], Any] = get_pp_group_fn,
            _get_tp: Callable[[], Any] = get_tp_group_fn,
        ) -> Any:
            lm_head = getattr(instance, "lm_head", None)
            if lm_head is None:
                raise RuntimeError("strict Ascend MoE rollout logp requires an LM-head")
            model = getattr(instance, "model", None)
            is_npu = isinstance(hidden_states, torch.Tensor) and hidden_states.device.type == "npu"
            if is_npu:
                clear_rollout_linear_logp_context()
                # Reject aliases before marking a shared embedding as an LM-head.
                embed_tokens = getattr(model, "embed_tokens", None)
                head_weight = getattr(lm_head, "weight", None)
                if (
                    getattr(lm_head, STRICT_LM_HEAD_TIED_MARKER, False)
                    or lm_head is embed_tokens
                    or (
                        head_weight is not None
                        and head_weight is getattr(embed_tokens, "weight", None)
                    )
                ):
                    raise RuntimeError("strict Ascend LogP does not support tied embeddings")
                if getattr(lm_head, "_rl_kernel_real_vocab_size", None) is None:
                    raise RuntimeError("strict Ascend LogP requires an untied, padded LM-head")
                if _get_tp().world_size != 1 or getattr(lm_head, "tp_size", 1) != 1:
                    raise RuntimeError("strict Ascend LM-head requires TP=1")
                # Detect quantized methods and head_dtype overrides bypassing apply.
                lm_head._rl_kernel_det_projection = False
            setattr(lm_head, STRICT_PROJECTION_MARKER, "lm_head")
            logits = _original(instance, hidden_states)
            if not _get_pp().is_last_rank:
                return logits
            if is_npu and not lm_head._rl_kernel_det_projection:
                raise RuntimeError("strict Ascend LM-head bypassed deterministic GEMM")
            shard_indices = getattr(lm_head, "shard_indices", None)
            weight = getattr(lm_head, "weight", None)
            if shard_indices is None or not isinstance(weight, torch.Tensor):
                raise RuntimeError("strict Ascend MoE rollout logp requires a real LM-head shard")
            tp = _get_tp()
            publish_rollout_linear_logp_context(
                hidden_states,
                weight,
                getattr(lm_head, "bias", None),
                tp_group=tp.device_group,
                vocab_start_index=int(shard_indices.padded_org_vocab_start_index),
                global_vocab_size=int(lm_head.num_embeddings_padded),
                real_vocab_size=int(
                    getattr(lm_head, "_rl_kernel_real_vocab_size", lm_head.org_vocab_size)
                ),
            )
            return logits

        _patch_moe_class_attr(cls, _MOE_LOGITS_PATCH_MARKER, original)
        _patch_moe_class_attr(cls, "compute_logits", wrapped)
        installed.append(f"{cls.__module__}.{cls.__name__}.compute_logits")

    if installed:
        _record_hook_entries(integration, "logp", installed)
    return tuple(installed)


def patch_qwen_moe_attention_projections(
    *,
    attention_classes: Iterable[type[Any]] | None = None,
) -> tuple[str, ...]:
    """Mark Qwen3 / Qwen3.6 MoE attention QKV and O projections for strict GEMM."""

    resolved = tuple(
        dict.fromkeys(
            discover_qwen_moe_attention_classes()
            if attention_classes is None
            else attention_classes
        )
    )
    if not resolved:
        return ()

    installed: list[str] = []
    for cls in resolved:
        if hasattr(cls, _MOE_ATTN_PATCH_MARKER):
            continue
        original_init = cls.__init__

        def wrapped_init(
            instance: Any,
            *args: Any,
            _original_init: Any = original_init,
            **kwargs: Any,
        ) -> None:
            _original_init(instance, *args, **kwargs)
            qkv_proj = getattr(instance, "qkv_proj", None)
            if qkv_proj is not None:
                setattr(qkv_proj, STRICT_PROJECTION_MARKER, "qkv")
            o_proj = getattr(instance, "o_proj", None)
            if o_proj is not None:
                setattr(o_proj, STRICT_PROJECTION_MARKER, "o_proj")

        _patch_moe_class_attr(cls, _MOE_ATTN_PATCH_MARKER, original_init)
        _patch_moe_class_attr(cls, "__init__", wrapped_init)
        installed.append(f"{cls.__module__}.{cls.__name__}.__init__")
    return tuple(installed)


def install_qwen_moe_ascend_attention(
    integration: VllmIntegration,
    *,
    attention_classes: Iterable[type[Any]] | None = None,
    backend_cls: type[Any] | None = None,
    linear_classes: tuple[type[Any], ...] | None = None,
    gemm: Any | None = None,
) -> Callable[[], None]:
    """Bind Qwen3 / Qwen3.6 MoE attention layers via Task 36 instance-local hooks.

    Mirrors ``ascend_attention.install_ascend_attention`` for MoE attention
    classes (binding ``qkv_proj.forward``, ``o_proj.forward``,
    ``skip_weight_nz_conversion = True``, and ``attn.impl.forward_impl``) while
    also marking ``STRICT_PROJECTION_MARKER`` for hook-activity checks.
    """

    resolved = tuple(
        dict.fromkeys(
            discover_qwen_moe_attention_classes()
            if attention_classes is None
            else attention_classes
        )
    )
    if not resolved:
        return lambda: None

    from . import ascend_attention

    if backend_cls is None:
        from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl

        backend_cls = AscendAttentionBackendImpl
    if linear_classes is None:
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
        from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

        linear_classes = (UnquantizedLinearMethod, AscendUnquantizedLinearMethod)
    if gemm is None:
        from rl_engine.backends.ascend.gemm.det_gemm import DetGemmAscendOp

        gemm = ascend_attention._projection_gemm(DetGemmAscendOp)

    if "attention" not in integration._rl_kernel_operators:
        from rl_engine.backends.ascend.attention.deterministic_attn import (
            DeterministicAttentionAscendOp,
        )

        integration.install_operator(
            "attention",
            ascend_attention.AscendRolloutAttention(DeterministicAttentionAscendOp()),
        )

    patched: list[tuple[type[Any], Any, Any, bool]] = []
    hooks: list[str] = []

    def restore() -> None:
        for cls, wrapped_init, original_init, owned in reversed(patched):
            if cls.__init__ is wrapped_init:
                if owned:
                    cls.__init__ = original_init
                else:
                    delattr(cls, "__init__")
                if hasattr(cls, _MOE_ASCEND_ATTN_PATCH_MARKER):
                    delattr(cls, _MOE_ASCEND_ATTN_PATCH_MARKER)

    try:
        for cls in resolved:
            if hasattr(cls, _MOE_ASCEND_ATTN_PATCH_MARKER):
                raise RuntimeError(
                    "Qwen MoE Ascend attention already installed on "
                    f"{cls.__module__}.{cls.__name__}"
                )
            owned = "__init__" in vars(cls)
            original_init = cls.__init__

            def wrapped_init(
                instance: Any,
                *args: Any,
                _original_init: Any = original_init,
                _backend_cls: type[Any] = backend_cls,
                _linear_classes: tuple[type[Any], ...] = linear_classes,
                _gemm: Any = gemm,
                **kwargs: Any,
            ) -> None:
                _original_init(instance, *args, **kwargs)
                if not getattr(instance, _MOE_ASCEND_ATTN_BOUND_ATTR, False):
                    ascend_attention._bind_layer(
                        instance, _backend_cls, _linear_classes, _gemm, integration
                    )
                    setattr(instance, _MOE_ASCEND_ATTN_BOUND_ATTR, True)
                qkv_proj = getattr(instance, "qkv_proj", None)
                if qkv_proj is not None:
                    setattr(qkv_proj, STRICT_PROJECTION_MARKER, "qkv")
                o_proj = getattr(instance, "o_proj", None)
                if o_proj is not None:
                    setattr(o_proj, STRICT_PROJECTION_MARKER, "o_proj")

            setattr(cls, _MOE_ASCEND_ATTN_PATCH_MARKER, original_init)
            cls.__init__ = wrapped_init
            patched.append((cls, wrapped_init, original_init, owned))
            hooks.append(f"{cls.__module__}.{cls.__name__}.attn.impl.forward_impl")
        _record_hook_entries(integration, "attention", hooks)
    except Exception:
        restore()
        raise
    return restore


def install_qwen_moe_ascend_qk(
    integration: VllmIntegration,
    *,
    attention_classes: Iterable[type[Any]] | None = None,
    bind_fn: Callable[[Any], None] | None = None,
) -> Callable[[], None]:
    """Bind Qwen3 / Qwen3.6 MoE Q/K RMSNorm and RoPE via Task 36 ``bind_rollout_qk``."""

    resolved = tuple(
        dict.fromkeys(
            discover_qwen_moe_attention_classes()
            if attention_classes is None
            else attention_classes
        )
    )
    if not resolved:
        return lambda: None

    if bind_fn is None:
        from rl_engine.integrations.common.ascend_qk import bind_rollout_qk

        bind_fn = bind_rollout_qk

    patched: list[tuple[type[Any], Any, Any, bool]] = []
    hooks: list[str] = []

    def restore() -> None:
        for cls, wrapped_init, original_init, owned in reversed(patched):
            if cls.__init__ is wrapped_init:
                if owned:
                    cls.__init__ = original_init
                else:
                    delattr(cls, "__init__")
                if hasattr(cls, _MOE_ASCEND_QK_PATCH_MARKER):
                    delattr(cls, _MOE_ASCEND_QK_PATCH_MARKER)

    try:
        for cls in resolved:
            if hasattr(cls, _MOE_ASCEND_QK_PATCH_MARKER):
                raise RuntimeError(
                    "Qwen MoE Ascend Q/K norm and RoPE already installed on "
                    f"{cls.__module__}.{cls.__name__}"
                )
            owned = "__init__" in vars(cls)
            original_init = cls.__init__

            def wrapped_init(
                instance: Any,
                *args: Any,
                _original_init: Any = original_init,
                _bind_fn: Callable[[Any], None] = bind_fn,
                **kwargs: Any,
            ) -> None:
                _original_init(instance, *args, **kwargs)
                if not getattr(instance, _MOE_ASCEND_QK_BOUND_ATTR, False):
                    _bind_fn(instance)
                    setattr(instance, _MOE_ASCEND_QK_BOUND_ATTR, True)

            setattr(cls, _MOE_ASCEND_QK_PATCH_MARKER, original_init)
            cls.__init__ = wrapped_init
            patched.append((cls, wrapped_init, original_init, owned))
            hooks.append(f"{cls.__module__}.{cls.__name__}.q_norm,k_norm,rotary_emb")
        _record_hook_entries(integration, "attention", hooks)
    except Exception:
        restore()
        raise
    return restore


def install_qwen_moe_ascend_block_norm(
    integration: VllmIntegration,
    *,
    model_classes: Iterable[type[Any]] | None = None,
    bind_fn: Callable[[Any], None] | None = None,
) -> Callable[[], None]:
    """Bind Qwen3 / Qwen3.6 MoE decoder RMSNorm and BF16 residuals via Task 36."""

    resolved = tuple(
        dict.fromkeys(
            discover_qwen_moe_model_classes() if model_classes is None else model_classes
        )
    )
    if not resolved:
        return lambda: None

    from rl_engine.integrations.common.ascend_block_norm import bind_rollout, install

    target_bind = bind_rollout if bind_fn is None else bind_fn

    def guarded_bind(instance: Any) -> None:
        if getattr(instance, _MOE_ASCEND_BLOCK_NORM_BOUND_ATTR, False):
            return
        target_bind(instance)
        setattr(instance, _MOE_ASCEND_BLOCK_NORM_BOUND_ATTR, True)

    restorers: list[Callable[[], None]] = []
    hooks: list[str] = []

    def restore() -> None:
        for fn in reversed(restorers):
            fn()

    try:
        for cls in resolved:
            restorers.append(install(cls, guarded_bind))
            hooks.append(f"{cls.__module__}.{cls.__name__}.ascend_block_norm")
        _record_hook_entries(integration, "attention", hooks)
    except Exception:
        restore()
        raise
    return restore


def assert_qwen_moe_rollout_hooks_active(
    integration: VllmIntegration,
    *,
    model: Any | None = None,
    require_moe_ffn: bool = True,
    require_attention_projections: bool = True,
    require_lm_head: bool = True,
) -> dict[str, Any]:
    """Verify that MoE block, attention projection, and LM-head hooks actually hit.

    Prevents silent fallback when a target vLLM-Ascend build renames Qwen3.6
    model classes so dynamic discovery skips patching.
    """

    readback = integration.readback()
    failures: list[str] = []
    summary: dict[str, Any] = {
        "moe_ffn_calls": 0,
        "marked_qkv_projections": 0,
        "marked_o_projections": 0,
        "marked_lm_heads": 0,
    }

    if require_moe_ffn:
        ffn_entry = readback["operators"].get("ffn")
        if ffn_entry is None or int(ffn_entry.get("call_count", 0)) <= 0:
            failures.append("MoE FFN hook recorded zero executions")
        elif ffn_entry.get("backend_id") != ASCEND_MOE_BACKEND_ID:
            failures.append(
                f"FFN executed with unexpected backend {ffn_entry.get('backend_id')!r}, "
                f"expected {ASCEND_MOE_BACKEND_ID!r}"
            )
        else:
            summary["moe_ffn_calls"] = int(ffn_entry["call_count"])

    if require_lm_head:
        logp_hooks = readback["installed_hooks"].get("logp", "")
        if "compute_logits" not in logp_hooks:
            failures.append("no compute_logits hook installed for logp")
        if integration.plan.implementation_for("logp", "rollout") is Implementation.RL_KERNEL:
            logp_entry = readback["operators"].get("logp")
            if logp_entry is None or int(logp_entry.get("call_count", 0)) <= 0:
                failures.append("strict logp operator recorded zero executions")
            else:
                summary["logp_calls"] = int(logp_entry["call_count"])

    if (
        require_attention_projections
        and integration.plan.implementation_for("attention", "rollout")
        is Implementation.RL_KERNEL
    ):
        attn_entry = readback["operators"].get("attention")
        if attn_entry is None or int(attn_entry.get("call_count", 0)) <= 0:
            failures.append("strict attention operator recorded zero executions")
        else:
            summary["attention_calls"] = int(attn_entry["call_count"])

    if model is not None:
        modules = model.modules() if hasattr(model, "modules") else (model,)
        for sub in modules:
            marker = getattr(sub, STRICT_PROJECTION_MARKER, None)
            if marker == "qkv":
                summary["marked_qkv_projections"] += 1
            elif marker == "o_proj":
                summary["marked_o_projections"] += 1
            elif marker == "lm_head":
                summary["marked_lm_heads"] += 1
        if require_attention_projections:
            if summary["marked_qkv_projections"] == 0:
                failures.append("model has zero qkv_proj modules marked for strict GEMM")
            if summary["marked_o_projections"] == 0:
                failures.append("model has zero o_proj modules marked for strict GEMM")
        if require_lm_head and summary["marked_lm_heads"] == 0:
            failures.append("model has zero lm_head modules marked for strict GEMM")

    if failures:
        raise RuntimeError(
            "vLLM-Ascend MoE rollout hooks are incomplete: " + "; ".join(failures)
        )
    return summary


__all__ = [
    "ASCEND_MOE_BACKEND_ID",
    "STRICT_LM_HEAD_TIED_MARKER",
    "STRICT_PROJECTION_MARKER",
    "Qwen3MoeRolloutWeights",
    "VllmAscendMoEOperator",
    "assert_qwen_moe_rollout_hooks_active",
    "discover_qwen_moe_attention_classes",
    "discover_qwen_moe_block_classes",
    "discover_qwen_moe_causal_lm_classes",
    "discover_qwen_moe_model_classes",
    "extract_qwen3_moe_weights",
    "install_qwen_moe_ascend_attention",
    "install_qwen_moe_ascend_block_norm",
    "install_qwen_moe_ascend_qk",
    "pairwise_combine_slots",
    "patch_qwen_moe_attention_projections",
    "patch_qwen_moe_compute_logits",
    "patch_qwen_moe_ffn",
    "route_tokens_deterministic",
]
