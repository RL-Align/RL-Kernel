# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""vLLM plugin hooks installed without editing vLLM source files."""

from __future__ import annotations

import importlib
import math
import os
import pathlib
import re
import sys
from collections.abc import Callable, Iterable
from contextlib import ExitStack
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import wraps
from threading import Lock
from types import MethodType
from typing import Any

import torch
from torch.fx.node import has_side_effect

from rl_engine.distributed.algorithms.collectives import (
    DETERMINISTIC_ALL_REDUCE_OP,
    collective_for_group,
    deterministic_all_reduce_inplace,
    deterministic_all_reduce_staged,
    deterministic_staging_reserve,
)
from rl_engine.integrations.common.linear_logp import (
    clear_rollout_linear_logp_context,
    publish_rollout_linear_logp_context,
)
from rl_engine.integrations.common.operators import _npu_available, _strict_attention_projection_op
from rl_engine.integrations.common.patching import (
    current_patch_transaction,
    patch_transaction,
    set_patch_attribute,
    set_patch_item,
)
from rl_engine.integrations.common.rope import require_sm90_rope, sm90_rope_operator
from rl_engine.integrations.common.runtime import (
    GroupExecution,
    UnsupportedGroupPath,
    resolve_group_preflight,
)
from rl_engine.integrations.common.state import (
    clear_active_integration,
    get_active_integration,
    set_active_integration,
)
from rl_engine.integrations.engines.rollout.vllm.adapter import VllmIntegration
from rl_engine.integrations.engines.rollout.vllm.operators import (
    VllmAttentionOperator,
    VllmFFNOperator,
    VllmLogpOperator,
    _vllm_cp_world,
)
from rl_engine.reference.norm.rms_norm import strict_add_rms_norm, strict_rms_norm
from rl_engine.runtime.groups import OperatorGroup
from rl_engine.runtime.plan import (
    Implementation,
    IntegrationPlan,
    configure_integration_environment,
    integration_plan_from_environment,
)
from rl_engine.runtime.provenance.dispatch import SettledProvenance
from rl_engine.utils.eager_dispatch import register_dispatch_transparent_type

G1, G2, G3, G4, G5, _, _ = OperatorGroup

_PATCH_MARKER = "__rl_kernel_original_forward__"
_WORKER_READBACK_PATCH_MARKER = "__rl_kernel_worker_readback__"
_STRICT_MODEL_PATCH_MARKER = "__rl_kernel_original_strict_model_init__"
_STRICT_ATTENTION_LINEAR_APPLY_PATCH_MARKER = "__rl_kernel_original_strict_attention_linear_apply__"
_STRICT_PROJECTION_MARKER = "__rl_kernel_strict_attention_projection__"
_STRICT_PROJECTION_ATTN_ROLES = frozenset({"qkv", "o_proj"})
_STRICT_UNMARKED_ATTN_PROJECTION_NAMES = frozenset(
    {"qkv_proj", "q_proj", "k_proj", "v_proj", "o_proj"}
)
_PRODUCTION_ATTENTION_CLASS_SPECS: tuple[tuple[str, str], ...] = (
    ("vllm.model_executor.models.qwen3", "Qwen3Attention"),
    ("vllm.model_executor.models.qwen2", "Qwen2Attention"),
    ("vllm.model_executor.models.qwen3_moe", "Qwen3MoeAttention"),
)
_STRICT_FFN_INIT_MARKER = "__rl_kernel_original_strict_ffn_init__"
_STRICT_RMS_NORM_INIT_MARKER = "__rl_kernel_original_strict_rms_norm_init__"
_STRICT_ATTENTION_RMS_NORM_MARKER = "__rl_kernel_strict_attention_rms_norm__"
_STRICT_ROTARY_INIT_MARKER = "__rl_kernel_original_strict_rotary_init__"
_STRICT_ROCM_ROPE_PATCH_MARKER = "__rl_kernel_original_strict_rocm_rope_forward__"
_STRICT_LM_HEAD_LINEAR_PATCH_MARKER = "__rl_kernel_original_lm_head_linear_apply__"
_STRICT_LM_HEAD_PROCESS_PATCH_MARKER = "__rl_kernel_original_lm_head_process_weights__"
_STRICT_LM_HEAD_TIE_PATCH_MARKER = "__rl_kernel_original_lm_head_tie_weights__"
_STRICT_LM_HEAD_CACHE_BUFFER = "_rl_kernel_lm_head_weight_t"
_STRICT_LM_HEAD_CACHE_STATE = "_rl_kernel_lm_head_weight_cache_state"
_STRICT_LM_HEAD_CACHE_HOOK = "_rl_kernel_lm_head_weight_cache_state_dict_hook"
_STRICT_LM_HEAD_TIED = "_rl_kernel_lm_head_tied_weight"
_STRICT_O_PROJ_COLLECTIVE_MARKER = "__rl_kernel_o_proj_collective__"
_STRICT_O_PROJ_TP_GROUP = "__rl_kernel_o_proj_tp_group__"
_STRICT_O_PROJ_FUSED_ALL_REDUCE_MARKER = "__rl_kernel_o_proj_fused_all_reduce__"
_STRICT_O_PROJ_COMPILED_COLLECTIVE_SLOT = "__rl_kernel_o_proj_compiled_collective_slot__"
_STRICT_ROW_PARALLEL_PATCH_MARKER = "__rl_kernel_original_row_parallel_forward__"
_STRICT_TOKENS_LOGPROBS_PATCH_MARKER = "__rl_kernel_original_tokens_logprobs__"
_STRICT_DIRECT_STAGING_MARKER = "__rl_kernel_direct_staging_active__"
_STRICT_LAYER_DIAGNOSTIC_PATCH_MARKER = "__rl_kernel_original_layer_diagnostic_forward__"
_STRICT_WEIGHT_CACHE_REFRESH_MARKER = "__rl_kernel_original_finish_weight_update__"
_VLLM_DUMMY_RUN_ACTIVE = False
_GRAPH_PATCH_MARKER = "__rl_kernel_graph_replay__"
_GRAPH_REPLAY_STATE_MARKER = "__rl_kernel_graph_replay_state__"
_GROUP_GRAPH_CALLS = "_rl_kernel_group_calls"
_FFN_GRAPH_CALLS = "_rl_kernel_ffn_calls"
_ATTN_QKV_GRAPH_CALLS = "_rl_kernel_attn_qkv_calls"
_ATTN_O_PROJ_GRAPH_CALLS = "_rl_kernel_attn_o_proj_calls"


@dataclass
class _StrictAttentionProjectionStats:
    bound_qkv: int = 0
    bound_o_proj: int = 0
    executed_qkv: int = 0
    executed_o_proj: int = 0

    def reset(self) -> None:
        self.bound_qkv = 0
        self.bound_o_proj = 0
        self.executed_qkv = 0
        self.executed_o_proj = 0

    def snapshot(self) -> dict[str, dict[str, int]]:
        return {
            "bound_projections": {"qkv": self.bound_qkv, "o_proj": self.bound_o_proj},
            "executed_projections": {
                "qkv": self.executed_qkv,
                "o_proj": self.executed_o_proj,
            },
        }


_STRICT_PROJECTION_STATS = _StrictAttentionProjectionStats()


def strict_attention_projection_counts() -> dict[str, dict[str, int]]:
    """Return bound and executed attention projection counters for readback."""

    return _STRICT_PROJECTION_STATS.snapshot()


def _resolve_production_attention_classes() -> tuple[type[Any], ...]:
    resolved: list[type[Any]] = []
    for module_name, class_name in _PRODUCTION_ATTENTION_CLASS_SPECS:
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name and module_name.startswith(exc.name):
                continue
            raise
        cls = getattr(module, class_name, None)
        if cls is not None:
            resolved.append(cls)
    if not resolved:
        raise RuntimeError(
            "strict vLLM attention patching found no supported Qwen attention classes"
        )
    return tuple(resolved)


def _normalize_attention_classes(
    attention_cls: type[Any] | Iterable[type[Any]] | None,
    *,
    production_classes: bool,
) -> tuple[type[Any], ...]:
    if attention_cls is None:
        if not production_classes:
            raise ValueError("attention_cls must be provided when production_classes is False")
        return _resolve_production_attention_classes()
    if isinstance(attention_cls, type) or not isinstance(attention_cls, Iterable):
        return (attention_cls,)
    classes = tuple(attention_cls)
    if not classes:
        raise ValueError("attention_cls iterable must not be empty")
    return classes


def _is_unmarked_attention_projection(layer: Any) -> str | None:
    prefix = getattr(layer, "prefix", "")
    if isinstance(prefix, str) and prefix:
        leaf = prefix.rsplit(".", 1)[-1]
        if leaf in _STRICT_UNMARKED_ATTN_PROJECTION_NAMES:
            return leaf
    if type(layer).__name__ == "QKVParallelLinear":
        return "qkv_proj"
    return None


_RLK_ATTENTION_BACKEND: type[Any] | None = None
_RLK_ATTENTION_IMPL: type[Any] | None = None
_RLK_ATTENTION_BUILDER: type[Any] | None = None
_RLK_O_PROJ_COLLECTIVE_BACKEND: str | None = None
_INSTALL_LOCK = Lock()
_NATIVE_ROW_FALLBACK: ContextVar[Any] = ContextVar("vllm_native_row_fallback", default=None)
_COMPILED_NATIVE_ROW_FALLBACK = "__rl_kernel_compiled_native_row_fallback__"
_VLLM_LAYER_DIAGNOSTIC_BUFFER: dict[str, Any] | None = None
_VLLM_LAYER_DIAGNOSTIC_CALLS = 0
_VLLM_LAYER_DIAGNOSTIC_ACTIVE_LAYER: int | None = None
_ROCM_STATEFUL_GRAPH_SPLITTING_OPS = (
    DETERMINISTIC_ALL_REDUCE_OP,
    "rl_kernel::rocm_det_gemm_linear_all_reduce_inference",
    "rl_kernel::qwen3_ffn_packed_tp_inference_rocm",
    "rl_kernel::rocm_row_parallel_reduce_from_slot",
)
_ROCM_FULL_GRAPH_CACHE_NAMESPACE = "rl_kernel_rocm_full_graph_v8"
_ROCM_GRAPH_ROUTE_ENVIRONMENT = (
    "RL_KERNEL_GROUPS",
    "RL_KERNEL_ATTENTION_CASE",
    "RL_KERNEL_FFN_CASE",
    "RL_KERNEL_LOGP_CASE",
    "RL_KERNEL_ROCM_PAGED_KV_MAX_TOKENS",
    "RL_KERNEL_ROCM_FIXED_PAGED_TILE",
    "RL_KERNEL_STRICT_CANONICAL_TP",
    "RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE",
)


@dataclass
class _LmHeadWeightCacheState:
    source: torch.Tensor
    weight_t: torch.Tensor
    source_data_ptr: int
    source_shape: tuple[int, ...]
    source_stride: tuple[int, ...]
    source_dtype: torch.dtype
    source_device: torch.device
    source_version: int | None
    cache_data_ptr: int
    cache_version: int | None
    generation: int
    valid: bool
    refresh_pending: bool


def _tracked_tensor_version(value: torch.Tensor) -> int | None:
    try:
        return int(value._version)
    except RuntimeError:
        # Tensors created in inference mode do not carry a version counter.
        return None


def _invalidate_lm_head_weight_cache(weight: Any) -> None:
    state = getattr(weight, _STRICT_LM_HEAD_CACHE_STATE, None)
    if isinstance(state, _LmHeadWeightCacheState):
        state.valid = False
        state.refresh_pending = False


def _mark_lm_head_weight_cache_refreshable(weight: Any) -> None:
    state = getattr(weight, _STRICT_LM_HEAD_CACHE_STATE, None)
    if isinstance(state, _LmHeadWeightCacheState):
        state.refresh_pending = True


def _keep_lm_head_cache_non_persistent(layer: Any, *_args: Any) -> None:
    buffers = getattr(layer, "_buffers", {})
    non_persistent = getattr(layer, "_non_persistent_buffers_set", None)
    if _STRICT_LM_HEAD_CACHE_BUFFER in buffers and isinstance(non_persistent, set):
        non_persistent.add(_STRICT_LM_HEAD_CACHE_BUFFER)


def _record_lm_head_weight_cache_refresh(
    state: _LmHeadWeightCacheState,
    weight: torch.Tensor,
) -> None:
    state.source_data_ptr = int(weight.data_ptr())
    state.source_shape = tuple(int(dim) for dim in weight.shape)
    state.source_stride = tuple(int(stride) for stride in weight.stride())
    state.source_dtype = weight.dtype
    state.source_device = weight.device
    state.source_version = _tracked_tensor_version(weight)
    state.cache_data_ptr = int(state.weight_t.data_ptr())
    state.cache_version = _tracked_tensor_version(state.weight_t)
    state.generation += 1
    state.valid = True
    state.refresh_pending = False


def _refresh_lm_head_weight_cache(
    layer: Any,
    prepare_weight: Any,
) -> _LmHeadWeightCacheState:
    weight = getattr(layer, "weight", None)
    if not isinstance(weight, torch.Tensor):
        raise RuntimeError("strict ROCm LM-head cache requires a tensor weight")
    if bool(getattr(layer, _STRICT_LM_HEAD_TIED, False)):
        raise RuntimeError("strict ROCm LM-head cache does not support tied embeddings")

    state = getattr(layer, _STRICT_LM_HEAD_CACHE_STATE, None)
    if state is None:
        weight_t = prepare_weight(weight)
        register_buffer = getattr(layer, "register_buffer", None)
        if callable(register_buffer):
            register_buffer(
                _STRICT_LM_HEAD_CACHE_BUFFER,
                weight_t,
                persistent=False,
            )
        else:
            # Kept for lightweight integration adapters used outside nn.Module.
            setattr(layer, _STRICT_LM_HEAD_CACHE_BUFFER, weight_t)
        register_state_dict_pre_hook = getattr(layer, "register_state_dict_pre_hook", None)
        if callable(register_state_dict_pre_hook) and not hasattr(
            layer, _STRICT_LM_HEAD_CACHE_HOOK
        ):
            handle = register_state_dict_pre_hook(_keep_lm_head_cache_non_persistent)
            setattr(layer, _STRICT_LM_HEAD_CACHE_HOOK, handle)
        state = _LmHeadWeightCacheState(
            source=weight,
            weight_t=weight_t,
            source_data_ptr=0,
            source_shape=(),
            source_stride=(),
            source_dtype=weight.dtype,
            source_device=weight.device,
            source_version=None,
            cache_data_ptr=int(weight_t.data_ptr()),
            cache_version=None,
            generation=0,
            valid=False,
            refresh_pending=False,
        )
        setattr(layer, _STRICT_LM_HEAD_CACHE_STATE, state)
    else:
        if not isinstance(state, _LmHeadWeightCacheState):
            raise RuntimeError("strict ROCm LM-head cache state has an invalid type")
        if (
            state.source is not weight
            or getattr(layer, _STRICT_LM_HEAD_CACHE_BUFFER, None) is not state.weight_t
        ):
            # Checkpoint-format layerwise reload temporarily replaces every
            # Parameter (and may remove derived buffers) before post-load
            # processing, then copies the canonical weight back into the
            # original stable storage.  Defer the transpose until the first
            # forward observes that stable source again.  This also avoids
            # depending on vLLM copying a non-persistent derived buffer.
            state.valid = False
            state.refresh_pending = True
            return state
        state.valid = False
        state.refresh_pending = False
        if state.weight_t is None:
            raise RuntimeError("strict ROCm LM-head cache state has an invalid weight")
        cache_data_ptr = int(state.weight_t.data_ptr())
        refreshed = prepare_weight(weight, out=state.weight_t)
        if (
            refreshed is None
            or refreshed is not state.weight_t
            or int(refreshed.data_ptr()) != cache_data_ptr
        ):
            raise RuntimeError("strict ROCm LM-head refresh replaced stable cache storage")
        _record_lm_head_weight_cache_refresh(state, weight)

    if state.generation == 0:
        _record_lm_head_weight_cache_refresh(state, weight)
    setattr(weight, _STRICT_LM_HEAD_CACHE_STATE, state)
    return state


def _validated_lm_head_weight_cache(
    layer: Any,
    prepare_weight: Any | None = None,
) -> torch.Tensor:
    weight = getattr(layer, "weight", None)
    if bool(getattr(layer, _STRICT_LM_HEAD_TIED, False)):
        raise RuntimeError("strict ROCm LM-head cache does not support tied embeddings")
    _keep_lm_head_cache_non_persistent(layer)
    if not isinstance(weight, torch.Tensor):
        raise RuntimeError("strict ROCm LM-head cache was not prepared after model loading")
    state_value = getattr(layer, _STRICT_LM_HEAD_CACHE_STATE, None)
    if not isinstance(state_value, _LmHeadWeightCacheState):
        raise RuntimeError("strict ROCm LM-head cache was not prepared after model loading")
    state: _LmHeadWeightCacheState = state_value
    cached_weight = state.weight_t
    if cached_weight is None or not isinstance(cached_weight, torch.Tensor):
        raise RuntimeError("strict ROCm LM-head cache state has an invalid weight")
    if (
        state.source is not weight
        or getattr(weight, _STRICT_LM_HEAD_CACHE_STATE, None) is not state
    ):
        raise RuntimeError("strict ROCm LM-head cache is not bound to the active weight")
    if getattr(layer, _STRICT_LM_HEAD_CACHE_BUFFER, None) is not cached_weight:
        raise RuntimeError("strict ROCm LM-head cache buffer was replaced")
    assert cached_weight is not None

    current_source = (
        int(weight.data_ptr()),
        tuple(int(dim) for dim in weight.shape),
        tuple(int(stride) for stride in weight.stride()),
        weight.dtype,
        weight.device,
        _tracked_tensor_version(weight),
    )
    expected_source = (
        state.source_data_ptr,
        state.source_shape,
        state.source_stride,
        state.source_dtype,
        state.source_device,
        state.source_version,
    )
    if current_source[:-1] != expected_source[:-1]:
        state.valid = False
        state.refresh_pending = False
        raise RuntimeError("strict ROCm LM-head weight storage changed without a cache refresh")
    if not cached_weight.is_contiguous() or int(cached_weight.data_ptr()) != state.cache_data_ptr:
        state.valid = False
        state.refresh_pending = False
        raise RuntimeError("strict ROCm LM-head cache storage changed after refresh")
    if state.valid:
        if current_source[-1] != expected_source[-1]:
            state.valid = False
            state.refresh_pending = False
            raise RuntimeError("strict ROCm LM-head weight changed without a cache refresh")
        if _tracked_tensor_version(cached_weight) != state.cache_version:
            state.valid = False
            state.refresh_pending = False
            raise RuntimeError("strict ROCm LM-head cache bytes changed after refresh")
        return cached_weight

    if not state.refresh_pending or prepare_weight is None:
        raise RuntimeError("strict ROCm LM-head cache is invalid during weight update")
    cache_data_ptr = int(cached_weight.data_ptr())
    try:
        refreshed = prepare_weight(weight, out=cached_weight)
    except Exception:
        state.refresh_pending = False
        raise
    if (
        refreshed is None
        or refreshed is not cached_weight
        or int(refreshed.data_ptr()) != cache_data_ptr
    ):
        state.refresh_pending = False
        raise RuntimeError("strict ROCm LM-head refresh replaced stable cache storage")
    _record_lm_head_weight_cache_refresh(state, weight)
    return cached_weight


def _alignment_diagnostics_enabled() -> bool:
    value = os.getenv(
        "RL_KERNEL_LAYER_ALIGNMENT_DIAGNOSTICS",
        os.getenv("RL_KERNEL_ALIGNMENT_DIAGNOSTICS", ""),
    )
    return value.strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _diagnostic_rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return int(torch.distributed.get_rank())
    return int(os.getenv("RANK", "0"))


def _patch_qwen3_layer_alignment_diagnostics() -> None:
    """Record one bounded semantic decoder trace per vLLM model forward."""

    if not _alignment_diagnostics_enabled():
        return
    from vllm.model_executor.models.qwen3 import Qwen3Attention, Qwen3DecoderLayer

    from rl_engine.backends.rocm.attention.strict_runtime import StrictRocmAttentionRuntime

    if hasattr(Qwen3DecoderLayer, _STRICT_LAYER_DIAGNOSTIC_PATCH_MARKER):
        return
    original_init = Qwen3DecoderLayer.__init__
    original_forward = Qwen3DecoderLayer.forward
    original_attention_forward = Qwen3Attention.forward
    gather_paged_row_name = "_gather_paged_row"
    original_gather_paged_row = getattr(StrictRocmAttentionRuntime, gather_paged_row_name)

    def init_wrapped(instance: Any, *args: Any, **kwargs: Any) -> None:
        original_init(instance, *args, **kwargs)
        config = args[0] if args else kwargs.get("config")
        prefix = kwargs.get("prefix", args[3] if len(args) > 3 else "")
        match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", str(prefix))
        if match is None:
            raise RuntimeError(f"cannot recover Qwen3 decoder layer from prefix {prefix!r}")
        instance._rl_kernel_layer_diagnostic_index = int(match.group(1))
        if config is None:
            raise RuntimeError("Qwen3 layer diagnostics require a model configuration")
        instance._rl_kernel_layer_diagnostic_count = int(config.num_hidden_layers)

    def forward_wrapped(
        instance: Any,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        global _VLLM_LAYER_DIAGNOSTIC_BUFFER
        global _VLLM_LAYER_DIAGNOSTIC_CALLS
        global _VLLM_LAYER_DIAGNOSTIC_ACTIVE_LAYER

        layer = int(instance._rl_kernel_layer_diagnostic_index)
        layer_count = int(instance._rl_kernel_layer_diagnostic_count)
        max_rows = int(os.getenv("RL_KERNEL_ALIGNMENT_MAX_ROWS", "64"))
        if layer == 0:
            semantic_input = hidden_states if residual is None else hidden_states + residual
            if semantic_input.ndim != 2:
                raise RuntimeError("vLLM layer diagnostics require [T,H] hidden states")
            _VLLM_LAYER_DIAGNOSTIC_BUFFER = (
                {
                    "positions": positions.detach(),
                    "input": semantic_input.detach(),
                    "outputs": [],
                }
                if int(semantic_input.size(0)) <= max_rows
                else None
            )

        _VLLM_LAYER_DIAGNOSTIC_ACTIVE_LAYER = layer
        try:
            result = original_forward(instance, positions, hidden_states, residual)
        finally:
            _VLLM_LAYER_DIAGNOSTIC_ACTIVE_LAYER = None
        output, output_residual = result
        buffer = _VLLM_LAYER_DIAGNOSTIC_BUFFER
        if buffer is None:
            return result
        semantic_output = output + output_residual
        buffer["outputs"].append(semantic_output.detach())
        if layer == 0:
            layer_zero = buffer.setdefault("layer0", {})
            layer_zero["attention_residual"] = output_residual.detach()
            layer_zero["mlp_norm"] = torch.nn.functional.rms_norm(
                output_residual,
                (output_residual.shape[-1],),
                instance.post_attention_layernorm.weight,
                instance.post_attention_layernorm.variance_epsilon,
            ).detach()
            layer_zero["mlp_output"] = output.detach()
        if layer != layer_count - 1:
            return result
        if len(buffer["outputs"]) != layer_count:
            raise RuntimeError(
                "vLLM layer diagnostics did not observe every decoder layer: "
                f"{len(buffer['outputs'])} != {layer_count}"
            )
        call_index = _VLLM_LAYER_DIAGNOSTIC_CALLS
        _VLLM_LAYER_DIAGNOSTIC_CALLS += 1
        rank = _diagnostic_rank()
        payload = {
            "schema_version": "rlkernel.layer_alignment_diagnostic.v1",
            "framework": "vllm",
            "pid": os.getpid(),
            "rank": rank,
            "call_index": call_index,
            "positions": buffer["positions"].cpu(),
            "input": buffer["input"].cpu(),
            "outputs": torch.stack(buffer["outputs"]).cpu(),
        }
        if "layer0" in buffer:
            payload["layer0"] = {name: value.cpu() for name, value in buffer["layer0"].items()}
        _VLLM_LAYER_DIAGNOSTIC_BUFFER = None
        root = os.getenv("RL_KERNEL_ALIGNMENT_DIAGNOSTICS_DIR", "").strip()
        if root:
            output_dir = pathlib.Path(root) / "layers"
            output_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                payload,
                output_dir / (f"vllm-pid{os.getpid()}-rank{rank:05d}-call{call_index:08d}.pt"),
            )
        return result

    def attention_forward_wrapped(
        instance: Any,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        buffer = _VLLM_LAYER_DIAGNOSTIC_BUFFER
        if buffer is None or _VLLM_LAYER_DIAGNOSTIC_ACTIVE_LAYER != 0:
            return original_attention_forward(instance, positions, hidden_states)
        qkv, _ = instance.qkv_proj(hidden_states)
        q, k, v = qkv.split([instance.q_size, instance.kv_size, instance.kv_size], dim=-1)
        q_by_head = q.view(*q.shape[:-1], q.shape[-1] // instance.head_dim, instance.head_dim)
        q_by_head = instance.q_norm(q_by_head)
        q = q_by_head.view(q.shape)
        k_by_head = k.view(*k.shape[:-1], k.shape[-1] // instance.head_dim, instance.head_dim)
        k_by_head = instance.k_norm(k_by_head)
        k = k_by_head.view(k.shape)
        q, k = instance.rotary_emb(positions, q, k)
        attention_core = instance.attn(q, k, v)
        output, _ = instance.o_proj(attention_core)
        buffer.setdefault("layer0", {}).update(
            {
                "attention_norm": hidden_states.detach(),
                "qkv": qkv.detach(),
                "query": q.view(*q.shape[:-1], -1, instance.head_dim).detach(),
                "key": k.view(*k.shape[:-1], -1, instance.head_dim).detach(),
                "value": v.view(*v.shape[:-1], -1, instance.head_dim).detach(),
                "attention_core": attention_core.detach(),
                "attention_output": output.detach(),
            }
        )
        return output

    def gather_paged_row_wrapped(
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        page_row: torch.Tensor,
        cached_length: int,
        *,
        validate_bounds: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key, value = original_gather_paged_row(
            k_cache,
            v_cache,
            page_row,
            cached_length,
            validate_bounds=validate_bounds,
        )
        buffer = _VLLM_LAYER_DIAGNOSTIC_BUFFER
        if buffer is not None and _VLLM_LAYER_DIAGNOSTIC_ACTIVE_LAYER == 0:
            buffer.setdefault("layer0", {}).update(
                {
                    "logical_key": key.detach(),
                    "logical_value": value.detach(),
                }
            )
        return key, value

    set_patch_attribute(Qwen3DecoderLayer, _STRICT_LAYER_DIAGNOSTIC_PATCH_MARKER, original_forward)
    set_patch_attribute(Qwen3DecoderLayer, "__init__", init_wrapped)
    set_patch_attribute(Qwen3DecoderLayer, "forward", forward_wrapped)
    set_patch_attribute(
        Qwen3Attention, _STRICT_LAYER_DIAGNOSTIC_PATCH_MARKER, original_attention_forward
    )
    set_patch_attribute(Qwen3Attention, "forward", attention_forward_wrapped)
    set_patch_attribute(
        StrictRocmAttentionRuntime, gather_paged_row_name, staticmethod(gather_paged_row_wrapped)
    )


def _o_proj_collective_backend() -> str | None:
    return _RLK_O_PROJ_COLLECTIVE_BACKEND


_WORKER_SAMPLER_PROFILE_BATCH = "_rl_kernel_worker_sampler_profile_batch"


def _is_worker_sampler_profile_batch(value: Any) -> bool:
    """Return true for vLLM's KV-cache profiling dummy sampler batch."""

    if getattr(value, _WORKER_SAMPLER_PROFILE_BATCH, False) is True:
        return True
    req_ids = getattr(value, "req_ids", None)
    is_padding = getattr(value, "is_padding", None)
    if not isinstance(req_ids, list) or not req_ids:
        return False
    if not all(isinstance(item, str) and item.startswith("req_") for item in req_ids):
        return False
    if is_padding is None or not hasattr(is_padding, "all"):
        return False
    try:
        return bool(is_padding.all().item())
    except (AttributeError, RuntimeError, TypeError):
        return False


def _is_v1_sampler_profile_batch(value: Any) -> bool:
    """Identify the no-logprob dummy batch used to size vLLM's KV cache."""

    if getattr(value, "max_num_logprobs", object()) is not None:
        return False
    output_token_ids = getattr(value, "output_token_ids", None)
    spec_token_ids = getattr(value, "spec_token_ids", None)
    if not (
        isinstance(output_token_ids, list)
        and output_token_ids
        and all(isinstance(ids, list) and not ids for ids in output_token_ids)
        and isinstance(spec_token_ids, list)
        and len(spec_token_ids) == len(output_token_ids)
        and all(isinstance(ids, list) and not ids for ids in spec_token_ids)
    ):
        return False
    return (
        bool(getattr(value, "no_penalties", False))
        and getattr(value, "prompt_token_ids", None) is None
        and getattr(value, "allowed_token_ids_mask", None) is None
        and getattr(value, "bad_words_token_ids", None) == {}
        and getattr(value, "generators", None) == {}
    )


def plan_from_environment() -> IntegrationPlan:
    """Compatibility alias for the shared process plan loader."""

    return integration_plan_from_environment()


def configure_vllm_environment(plan: IntegrationPlan, *, readback_dir: str | None = None) -> None:
    """Export the plan inherited by Vime's vLLM server subprocess."""

    if plan.uses_rl_kernel(G4, module="logp", target="rollout"):
        real_vocab = os.getenv("RL_KERNEL_VLLM_REAL_VOCAB_SIZE", "").strip()
        padded_vocab = os.getenv("RL_KERNEL_VLLM_PADDED_VOCAB_SIZE", "").strip()
        if not real_vocab or not padded_vocab:
            raise RuntimeError(
                "strict rollout linear_logp requires "
                "RL_KERNEL_VLLM_REAL_VOCAB_SIZE and "
                "RL_KERNEL_VLLM_PADDED_VOCAB_SIZE"
            )
    attention_backend = "ROCM_AITER_FA" if torch.version.hip is not None else "FLASH_ATTN"
    if _npu_available():
        # vLLM-Ascend selects its own attention backend.
        pass
    elif plan.uses_rl_kernel(G3, module="attention", target="rollout"):
        os.environ["VLLM_ATTENTION_BACKEND"] = attention_backend
    elif (
        plan.uses_group_routing
        and os.getenv("VLLM_ATTENTION_BACKEND") == attention_backend
        and os.getenv("RL_KERNEL_GROUP_MODE")
    ):
        try:
            previous = integration_plan_from_environment()
        except ValueError:
            previous = None
        if previous is not None and previous.group_enabled(G3):
            os.environ.pop("VLLM_ATTENTION_BACKEND", None)
    os.environ["RL_KERNEL_VLLM_INTEGRATION"] = "1"
    configure_integration_environment(plan, readback_dir=readback_dir)


def _resolve_lm_head_classes() -> tuple[type[Any], ...]:
    """Return every LM-head class whose ``__init__`` the engine actually runs.

    vLLM-Ascend registers ``AscendParallelLMHead`` in place of upstream
    ``ParallelLMHead``, and its ``__init__`` calls
    ``AscendVocabParallelEmbedding.__init__`` directly instead of
    ``super().__init__``. Patching only the upstream base would leave the
    Megatron padded-vocab contract silently unapplied while strict LogP still
    assumed it, so the Ascend entry point must be patched as its own class.
    ``AscendParallelLMHead310`` chains through ``super().__init__`` and is
    therefore already covered by the base Ascend class.
    """

    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    classes: list[type[Any]] = [ParallelLMHead]
    if not _npu_available():
        return tuple(classes)
    try:
        from vllm_ascend.ops.vocab_parallel_embedding import AscendParallelLMHead
    except ImportError as exc:
        raise RuntimeError(
            "strict rollout linear_logp on NPU requires vllm_ascend's "
            "AscendParallelLMHead; without it the Megatron padded-vocab "
            "contract cannot be applied to the LM-head the engine builds"
        ) from exc
    # An intermediate base can supply the Ascend constructor or loader.
    if any(
        getattr(AscendParallelLMHead, name, None) is not getattr(ParallelLMHead, name, None)
        for name in ("__init__", "weight_loader", "tie_weights")
    ):
        classes.append(AscendParallelLMHead)
    return tuple(classes)


def _patch_qwen_lm_head_padding() -> None:
    """Make vLLM's TP LM-head partition identical to Megatron's padded layout."""

    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )

    # A subclass inherits the base marker, so membership must be checked on the
    # class' own namespace or the OOT Ascend head would look already patched.
    pending = [cls for cls in _resolve_lm_head_classes() if _PATCH_MARKER not in vars(cls)]
    if not pending:
        return
    real_vocab = int(os.environ["RL_KERNEL_VLLM_REAL_VOCAB_SIZE"])
    padded_vocab = int(os.environ["RL_KERNEL_VLLM_PADDED_VOCAB_SIZE"])
    if not 0 < real_vocab <= padded_vocab or padded_vocab % 2:
        raise RuntimeError(
            f"invalid strict rollout vocab contract: real={real_vocab}, padded={padded_vocab}"
        )
    original_weight_loader = VocabParallelEmbedding.weight_loader
    # Resolve overrides before replacing any inherited methods.
    loaders = [(VocabParallelEmbedding, original_weight_loader)]
    loaders.extend(
        (cls, cls.weight_loader)
        for cls in pending
        if cls.weight_loader is not original_weight_loader
    )
    ties = [(cls, getattr(cls, "tie_weights", None)) for cls in pending]
    constructors = [
        (cls, cls.__init__)
        for cls in pending
        if cls is ParallelLMHead or cls.__init__ is not ParallelLMHead.__init__
    ]

    def strict_weight_loader(
        instance: Any, param: Any, loaded_weight: torch.Tensor, *, fallback: Any
    ) -> None:
        # vLLM loaders write through ``param.data``, which does not reliably
        # advance the Parameter version counter.  Explicitly invalidate before
        # any write so a failed or incomplete hot update cannot reuse old
        # prepared LM-head bytes.
        _invalidate_lm_head_weight_cache(param)
        strict_real_vocab = getattr(instance, "_rl_kernel_real_vocab_size", None)
        output_dim = getattr(param, "output_dim", None)
        packed_dim = getattr(param, "packed_dim", None)
        if (
            strict_real_vocab is not None
            and strict_real_vocab < instance.org_vocab_size
            and output_dim is not None
            and packed_dim is None
            and loaded_weight.shape[output_dim] == int(strict_real_vocab)
        ):
            start_idx = int(instance.shard_indices.org_vocab_start_index)
            shard_size = int(instance.shard_indices.org_vocab_end_index - start_idx)
            available = max(0, min(shard_size, int(strict_real_vocab) - start_idx))
            if available:
                loaded_slice = loaded_weight.narrow(output_dim, start_idx, available)
                param[:available].data.copy_(loaded_slice)
            if available < shard_size:
                param[available:shard_size].data.fill_(0)
            if shard_size < param.shape[0]:
                param[shard_size:].data.fill_(0)
            _mark_lm_head_weight_cache_refreshable(param)
            return
        fallback(instance, param, loaded_weight)
        _mark_lm_head_weight_cache_refreshable(param)

    def make_wrapped(original: Any) -> Any:
        def wrapped(instance: Any, *args: Any, **kwargs: Any) -> None:
            # ``org_num_embeddings`` and ``padding_size`` are arguments 5 and 6
            # of every LM-head signature here. Rewriting them by keyword while
            # the caller passed them positionally would raise an opaque
            # duplicate-argument TypeError, so reject that shape explicitly.
            if len(args) > 4:
                raise RuntimeError(
                    "strict rollout LM-head padding cannot rewrite a positional "
                    "vocab contract; expected org_num_embeddings / padding_size "
                    "to be passed by keyword"
                )
            if real_vocab < padded_vocab:
                if args:
                    args = (padded_vocab, *args[1:])
                else:
                    kwargs["num_embeddings"] = padded_vocab
                # Keep Megatron's padded rows in one contiguous vLLM vocab segment.
                kwargs["org_num_embeddings"] = padded_vocab
            # vLLM rounds to a multiple, rather than adding this many rows. The
            # already padded canonical size must remain unchanged for every TP.
            kwargs["padding_size"] = padded_vocab
            original(instance, *args, **kwargs)
            instance._rl_kernel_real_vocab_size = real_vocab
            setattr(instance, _STRICT_PROJECTION_MARKER, "lm_head")
            if (
                int(getattr(instance, "org_vocab_size", -1)) != padded_vocab
                or int(getattr(instance, "num_embeddings_padded", -1)) != padded_vocab
            ):
                raise RuntimeError(
                    "strict rollout LM-head padding did not produce the Megatron "
                    f"padded vocab layout {padded_vocab}"
                )

        return wrapped

    for cls, tie in ties:
        if not callable(tie) or _STRICT_LM_HEAD_TIE_PATCH_MARKER in vars(cls):
            continue

        def strict_tie_weights(instance: Any, embed_tokens: Any, *, _tie: Any = tie) -> Any:
            result = _tie(instance, embed_tokens)
            setattr(instance, _STRICT_LM_HEAD_TIED, True)
            return result

        set_patch_attribute(cls, _STRICT_LM_HEAD_TIE_PATCH_MARKER, tie)
        set_patch_attribute(cls, "tie_weights", strict_tie_weights)

    for cls, loader in loaders:
        if "__rl_kernel_original_weight_loader__" in vars(cls):
            continue

        def load(
            instance: Any, param: Any, loaded_weight: torch.Tensor, *, _loader: Any = loader
        ) -> None:
            strict_weight_loader(instance, param, loaded_weight, fallback=_loader)

        set_patch_attribute(cls, "__rl_kernel_original_weight_loader__", loader)
        set_patch_attribute(cls, "weight_loader", load)
    for head_cls, head_original in constructors:
        set_patch_attribute(head_cls, _PATCH_MARKER, head_original)
        set_patch_attribute(head_cls, "__init__", make_wrapped(head_original))


def _patch_qwen_compute_logits(integration: VllmIntegration) -> None:
    """Publish the exact hidden and padded LM-head shard to the sampler."""

    from vllm.distributed import get_pp_group, get_tp_group
    from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

    classes = tuple(dict.fromkeys((Qwen3ForCausalLM, Qwen2ForCausalLM)))
    installed: list[str] = []
    for cls in classes:
        if hasattr(cls, _PATCH_MARKER):
            continue
        original = cls.compute_logits  # type: ignore[attr-defined]

        def wrapped(
            instance: Any,
            hidden_states: Any,
            *,
            _original: Any = original,
        ) -> Any:
            lm_head = getattr(instance, "lm_head", None)
            if lm_head is None:
                raise RuntimeError("strict rollout linear_logp requires a Qwen LM-head")
            model = getattr(instance, "model", None)
            if (
                torch.version.hip is not None
                and model is not None
                and lm_head is getattr(model, "embed_tokens", None)
            ):
                setattr(lm_head, _STRICT_LM_HEAD_TIED, True)
                raise RuntimeError("strict ROCm LM-head cache does not support tied embeddings")
            is_npu = isinstance(hidden_states, torch.Tensor) and hidden_states.device.type == "npu"
            if is_npu:
                clear_rollout_linear_logp_context()
                # Reject aliases before marking a shared embedding as an LM-head.
                embed_tokens = getattr(model, "embed_tokens", None)
                head_weight = getattr(lm_head, "weight", None)
                if (
                    getattr(lm_head, _STRICT_LM_HEAD_TIED, False)
                    or lm_head is embed_tokens
                    or (
                        head_weight is not None
                        and head_weight is getattr(embed_tokens, "weight", None)
                    )
                ):
                    raise RuntimeError("strict Ascend LogP does not support tied embeddings")
                if getattr(lm_head, "_rl_kernel_real_vocab_size", None) is None:
                    raise RuntimeError("strict Ascend LogP requires an untied, padded LM-head")
                if get_tp_group().world_size != 1 or getattr(lm_head, "tp_size", 1) != 1:
                    raise RuntimeError("strict Ascend LM-head requires TP=1")
                # Detect quantized methods and head_dtype overrides bypassing apply.
                lm_head._rl_kernel_det_projection = False
            setattr(lm_head, _STRICT_PROJECTION_MARKER, "lm_head")
            if not get_pp_group().is_last_rank:
                return _original(instance, hidden_states)
            shard_indices = getattr(lm_head, "shard_indices", None)
            weight = getattr(lm_head, "weight", None)
            if lm_head is None or shard_indices is None or not isinstance(weight, torch.Tensor):
                raise RuntimeError("strict rollout linear_logp requires a real Qwen LM-head shard")
            tied = lm_head is getattr(model, "embed_tokens", None)
            real_vocab = int(
                lm_head.org_vocab_size
                if tied
                else getattr(lm_head, "_rl_kernel_real_vocab_size", lm_head.org_vocab_size)
            )
            expected_real = os.getenv("RL_KERNEL_VLLM_REAL_VOCAB_SIZE")
            if expected_real and real_vocab != int(expected_real):
                raise RuntimeError(
                    f"strict rollout LM-head real vocabulary {real_vocab} does not match "
                    f"the expected real vocabulary {expected_real}"
                )
            padded_vocab = int(lm_head.num_embeddings_padded)
            expected_padded = os.getenv("RL_KERNEL_VLLM_PADDED_VOCAB_SIZE") or os.getenv(
                "RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE"
            )
            if expected_padded and padded_vocab != int(expected_padded):
                raise RuntimeError(
                    f"strict rollout LM-head padded vocabulary {padded_vocab} does not match "
                    f"the expected padded vocabulary {expected_padded}"
                )
            logits = _original(instance, hidden_states)
            if is_npu and not lm_head._rl_kernel_det_projection:
                raise RuntimeError("strict Ascend LM-head bypassed deterministic GEMM")
            tp = get_tp_group()
            publish_rollout_linear_logp_context(
                hidden_states,
                weight,
                getattr(lm_head, "bias", None),
                # Even TP1 has a real singleton group. None means WORLD to
                # torch.distributed and would accidentally include PCP ranks.
                tp_group=tp.device_group,
                vocab_start_index=int(shard_indices.padded_org_vocab_start_index),
                global_vocab_size=padded_vocab,
                real_vocab_size=real_vocab,
            )
            return logits

        set_patch_attribute(cls, _PATCH_MARKER, original)
        set_patch_attribute(cls, "compute_logits", wrapped)
        installed.append(f"{cls.__module__}.{cls.__name__}.compute_logits")
    if installed:
        integration.record_installed_hook("logp", ",".join(installed))


def _patch_strict_lm_head_linear(
    *,
    linear_method_cls: type[Any] | None = None,
    det_gemm: Any | None = None,
    prepare_weight: Any | None = None,
    integration: VllmIntegration | None = None,
) -> None:
    """Route vLLM's existing LM-head projection through RL-Kernel det_gemm."""

    if linear_method_cls is None:
        from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

        linear_method_cls = UnquantizedEmbeddingMethod
    if hasattr(linear_method_cls, _STRICT_LM_HEAD_LINEAR_PATCH_MARKER):
        return
    previous_apply = linear_method_cls.apply
    if det_gemm is None:
        from rl_engine.ops.gemm.det_gemm import DetGemmOp

        det_gemm = DetGemmOp()
    if torch.version.hip is not None and prepare_weight is None:
        from rl_engine.backends.rocm.gemm.det_gemm import prepare_det_gemm_linear_weight

        prepare_weight = prepare_det_gemm_linear_weight

    if not hasattr(linear_method_cls, _STRICT_LM_HEAD_PROCESS_PATCH_MARKER):
        previous_process_weights = linear_method_cls.process_weights_after_loading

        def process_weights_after_loading(
            method: Any,
            layer: Any,
        ) -> Any:
            result = previous_process_weights(method, layer)
            if (
                torch.version.hip is not None
                and getattr(layer, _STRICT_PROJECTION_MARKER, None) == "lm_head"
            ):
                if prepare_weight is None:
                    raise RuntimeError("strict ROCm LM-head weight preparation is unavailable")
                _refresh_lm_head_weight_cache(layer, prepare_weight)
            return result

        set_patch_attribute(
            linear_method_cls,
            _STRICT_LM_HEAD_PROCESS_PATCH_MARKER,
            previous_process_weights,
        )
        set_patch_attribute(
            linear_method_cls, "process_weights_after_loading", process_weights_after_loading
        )

    def selected(
        method: Any,
        layer: Any,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_2d = x.reshape(-1, x.shape[-1])
        if torch.version.hip is not None:
            linear_prepared = getattr(det_gemm, "linear_prepared", None)
            if not callable(linear_prepared):
                raise RuntimeError("strict ROCm LM-head prepared GEMM is unavailable")
            output_2d = linear_prepared(
                x_2d,
                _validated_lm_head_weight_cache(layer, prepare_weight),
            )
        else:
            if x.device.type == "npu":
                if bias is not None or getattr(layer, "bias", None) is not None:
                    raise RuntimeError("strict Ascend LM-head does not support bias")
                if x.dtype != torch.bfloat16 or layer.weight.dtype != x.dtype:
                    raise TypeError("strict Ascend LM-head requires BF16 inputs and weights")
            output_2d = det_gemm.linear(x_2d, layer.weight)
            if x.device.type == "npu":
                layer._rl_kernel_det_projection = True
        output = output_2d.reshape(*x.shape[:-1], layer.weight.size(0))
        return output if bias is None else output + bias

    def wrapped(method: Any, layer: Any, x: torch.Tensor, bias: torch.Tensor | None = None):
        if getattr(layer, _STRICT_PROJECTION_MARKER, None) != "lm_head":
            return previous_apply(method, layer, x, bias)
        if integration is None:
            return selected(method, layer, x, bias)

        def project():
            if x.ndim < 2 or x.dtype != layer.weight.dtype or x.size(-1) != layer.weight.size(-1):
                raise UnsupportedGroupPath("LM head requires matching hidden and weight dimensions")
            return selected(method, layer, x, bias)

        return integration.execute_group(
            G4,
            "lm_head",
            project,
            lambda: previous_apply(method, layer, x, bias),
            backend="rlkernel.det_gemm.lm_head.v1",
        )

    set_patch_attribute(
        linear_method_cls,
        _STRICT_LM_HEAD_LINEAR_PATCH_MARKER,
        previous_apply,
    )
    set_patch_attribute(linear_method_cls, "apply", wrapped)
    if integration is not None:
        integration.record_group_hook(G4, "lm_head", f"{linear_method_cls.__name__}.apply")


_SM90_ROPE_COS = "_rl_kernel_sm90_rope_cos_bits"
_SM90_ROPE_SIN = "_rl_kernel_sm90_rope_sin_bits"
_SM90_ROPE_VIEWS = "_rl_kernel_sm90_rope_views"
_SM90_QK_NORM_ROPE = "_rl_kernel_sm90_qk_norm_rope"
_SM90_QK_NORM_ROPE_BACKEND = "rlkernel.qk_norm_rope.fused_sm90.v1"
_SM90_QK_NORM_ROPE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _prepare_sm90_rope_table(operator: Any, instance: Any) -> None:
    """Build the FP32 table of every position once, before any graph capture.

    Instances without a table keep the per-call one, which has the same bits.

    The buffers hold the FP32 bits as INT32. ``Module.to(dtype)`` casts floating-point
    buffers, and casting back would leave rounded values. They stay buffers so that they
    move with the module and survive vLLM's sleep mode, which saves ``named_buffers()``.
    """
    cache = getattr(instance, "cos_sin_cache", None)
    head_size = getattr(instance, "head_size", 0)
    if (
        operator is None
        or not isinstance(cache, torch.Tensor)
        or not cache.is_cuda
        or torch.cuda.get_device_capability(cache.device)[0] != 9
        or getattr(instance, "rotary_dim", None) != head_size
        or not getattr(instance, "is_neox_style", True)
    ):
        return
    table = operator.position_table(
        int(instance.max_position_embeddings),
        int(head_size),
        theta=float(instance.base),
        device=cache.device,
    )
    for name, value in zip((_SM90_ROPE_COS, _SM90_ROPE_SIN), table, strict=True):
        instance.register_buffer(name, value.view(torch.int32), persistent=False)


def _sm90_rope_table(instance: Any) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The prepared FP32 cos/sin table of a rotary module, if it has one."""
    cos = getattr(instance, _SM90_ROPE_COS, None)
    if cos is None:
        return None
    # The views share the buffers' memory. They are made again if the module got new buffers.
    source, table = getattr(instance, _SM90_ROPE_VIEWS, (None, None))
    if source is not cos or torch.compiler.is_compiling():
        table = cos.view(torch.float32), getattr(instance, _SM90_ROPE_SIN).view(torch.float32)
        if not torch.compiler.is_compiling():
            setattr(instance, _SM90_ROPE_VIEWS, (cos, table))
    return table


def _sm90_rotary_embedding(
    operator: Any,
    instance: Any,
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor | None = None,
    *extra: Any,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Rotate Q and K with independent head counts and shared logical token positions."""
    op = require_sm90_rope(operator, query)
    dim = getattr(instance, "head_size", 0)
    if extra or kwargs or dim <= 0 or dim % 2 or getattr(instance, "rotary_dim", None) != dim:
        raise UnsupportedGroupPath("CUDA RoPE requires full-width even NeoX heads")
    theta = getattr(instance, "base", None)
    if not isinstance(theta, (float, int)) or theta <= 0 or not math.isfinite(theta):
        raise UnsupportedGroupPath("CUDA RoPE requires a positive rotary base")
    if (
        not isinstance(positions, torch.Tensor)
        or positions.ndim not in (1, 2)
        or positions.dtype not in (torch.int32, torch.int64)
        or query.ndim != 2
        or positions.numel() != query.size(0)
    ):
        raise UnsupportedGroupPath("CUDA RoPE requires integer positions per query row")
    # Validate both operands before launching either rotation.
    for value in (query, key):
        if value is not None and (
            value.ndim != 2
            or value.size(0) != query.size(0)
            or not value.size(1)
            or value.size(1) % dim
            or value.device != query.device
            or value.dtype != query.dtype
        ):
            raise UnsupportedGroupPath("CUDA RoPE expects [tokens, heads * head_size] Q/K")
    flat = positions.reshape(-1)
    table = _sm90_rope_table(instance)
    if key is not None and table is not None:
        return op.rotate_pair(query, key, flat.to(torch.int64), *table, head_dim=dim)

    def rotate(value: torch.Tensor) -> torch.Tensor:
        heads = value.view(value.size(0), -1, dim).transpose(0, 1)
        return op(heads, flat, theta=float(theta)).transpose(0, 1).contiguous().view_as(value)

    return rotate(query), None if key is None else rotate(key)


def _sm90_qk_norm_rope_supported(
    operator: Any, attention: Any, rms_norm_cls: type[Any], rotary_cls: type[Any] | None
) -> bool:
    """Whether Q/K norm and RoPE of this module can run as one kernel with the same bits."""
    norms = [getattr(attention, name, None) for name in ("q_norm", "k_norm")]
    dtype = getattr(getattr(norms[0], "weight", None), "dtype", None)
    rotary = getattr(attention, "rotary_emb", None)
    cos = getattr(rotary, _SM90_ROPE_COS, None)
    return (
        operator is not None
        and type(rotary) is rotary_cls
        and cos is not None
        and getattr(attention, "head_dim", None) == operator.norm_head_dim
        and dtype in _SM90_QK_NORM_ROPE_DTYPES
        and all(
            norm is not None
            and type(norm) is rms_norm_cls
            and norm.has_weight
            and norm.variance_size_override is None
            and norm.weight.dtype == dtype
            for norm in norms
        )
        and operator.norm_matches_torch(cos.device, dtype)
    )


def _patch_strict_rocm_rotary_embedding(rotary_cls: type[Any]) -> None:
    """Bind vLLM Qwen3 RotaryEmbedding to the shared ROCm RoPE kernel."""

    if torch.version.hip is None or hasattr(rotary_cls, _STRICT_ROCM_ROPE_PATCH_MARKER):
        return
    from rl_engine.backends.rocm.rope.rope import RocmDeterministicRoPEOp

    operator = RocmDeterministicRoPEOp()
    original = rotary_cls.forward_cuda

    def prepare_tables(instance: Any, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        head_size = int(getattr(instance, "head_size", 0))
        max_positions = int(getattr(instance, "max_position_embeddings", 0))
        theta = float(getattr(instance, "base", 1_000_000.0))
        key = (device.type, device.index, head_size, max_positions, theta)
        if getattr(instance, "_rl_kernel_rope_table_key", None) == key:
            cos = getattr(instance, "_rl_kernel_rope_cos_fp32", None)
            sin = getattr(instance, "_rl_kernel_rope_sin_fp32", None)
            if isinstance(cos, torch.Tensor) and isinstance(sin, torch.Tensor):
                return cos, sin
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "strict ROCm RoPE FP32 table must be initialized before HIP Graph capture"
            )
        cos, sin = operator.build_position_table(
            max_positions,
            head_size,
            device=device,
            theta=theta,
        )

        def register_table(name: str, table: torch.Tensor) -> None:
            if isinstance(instance, torch.nn.Module):
                buffers = instance._buffers
                if name in buffers:
                    buffers[name] = table
                else:
                    instance.register_buffer(name, table, persistent=False)
            else:
                setattr(instance, name, table)

        register_table("_rl_kernel_rope_cos_fp32", cos)
        register_table("_rl_kernel_rope_sin_fp32", sin)
        instance._rl_kernel_rope_table_key = key
        return cos, sin

    def strict_forward_cuda(
        instance: Any,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        head_size = int(getattr(instance, "head_size", 0))
        rotary_dim = int(getattr(instance, "rotary_dim", head_size))
        if head_size <= 0 or rotary_dim != head_size:
            raise RuntimeError(
                "strict ROCm Qwen3 RoPE requires full-dimension rotation: "
                f"rotary_dim={rotary_dim}, head_size={head_size}"
            )
        if positions.ndim not in (1, 2):
            raise RuntimeError(
                "strict ROCm vLLM RoPE positions must align with flattened query rows: "
                f"positions={tuple(positions.shape)}, query={tuple(query.shape)}"
            )
        torch._check(
            positions.numel() == query.shape[0],
            lambda: "strict ROCm vLLM RoPE positions must align with query rows",
        )
        flat_positions = positions.reshape(-1).to(device=query.device, dtype=torch.int64)
        if not flat_positions.is_contiguous():
            flat_positions = flat_positions.contiguous()
        cos, sin = prepare_tables(instance, query.device)

        def apply(value: torch.Tensor | None) -> torch.Tensor | None:
            if value is None:
                return None
            if value.ndim != 2 or value.shape[1] % head_size:
                raise RuntimeError(
                    "strict ROCm vLLM RoPE expects flattened [tokens, heads*head_dim] tensors"
                )
            return operator.forward_token_major(
                value,
                flat_positions,
                cos,
                sin,
                head_dim=head_size,
            )

        return apply(query), apply(key)

    strict_forward_cuda.__name__ = getattr(original, "__name__", "forward_cuda")
    set_patch_attribute(rotary_cls, "_rl_kernel_prepare_strict_rocm_tables", prepare_tables)
    set_patch_attribute(rotary_cls, _STRICT_ROCM_ROPE_PATCH_MARKER, original)
    set_patch_attribute(rotary_cls, "forward_cuda", strict_forward_cuda)


def _configure_strict_ffn_compilation(vllm_config: Any | None = None) -> None:
    """Keep device-sequenced TP reductions inside replayed accelerator graphs."""

    if vllm_config is None:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        raise RuntimeError("strict TP FFN initialization requires an active vLLM config")

    compilation = vllm_config.compilation_config
    splitting_ops = compilation.splitting_ops
    if splitting_ops is None:
        raise RuntimeError("vLLM splitting operators were not finalized before model init")
    if torch.version.hip is None:
        # Preserve the CUDA full-graph path introduced by PR 377.
        splitting_ops[:] = [op for op in splitting_ops if op != DETERMINISTIC_ALL_REDUCE_OP]
        return

    from vllm import envs as vllm_envs
    from vllm.config import CUDAGraphMode

    # Canonical BF16 parent sums must round at every tree level even when
    # Inductor fuses multiple local additions into one pointwise kernel.
    compilation.inductor_compile_config["emulate_precision_casts"] = True
    route_key = "_".join(
        re.sub(r"[^a-z0-9]+", "-", os.getenv(name, "unset").lower()).strip("-")
        for name in _ROCM_GRAPH_ROUTE_ENVIRONMENT
    )
    cache_namespace = f"{_ROCM_FULL_GRAPH_CACHE_NAMESPACE}_{route_key}"
    cache_root = os.path.normpath(os.fspath(vllm_envs.VLLM_CACHE_ROOT))
    if os.path.basename(cache_root) != cache_namespace:
        # vLLM's AOT key cannot see implementations behind torch custom ops.
        # AOT loading also bypasses Dynamo's environment guards. Canonical TP
        # and vocabulary change projection/reduction graphs at the same physical
        # rollout TP, so they must participate in the cache namespace.
        os.environ["VLLM_CACHE_ROOT"] = os.path.join(cache_root, cache_namespace)
    compilation.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
    # ROCm IPC generations are allocated and consumed on device. Replayed
    # reductions therefore advance their generation instead of reusing the
    # capture-time payload, so these ops can remain in the full HIP graph.
    splitting_ops[:] = [op for op in splitting_ops if op not in _ROCM_STATEFUL_GRAPH_SPLITTING_OPS]


def _patch_rocm_weight_cache_refresh() -> None:
    """Refresh stable transpose buffers after vLLM IPC weight transfer."""

    if torch.version.hip is None:
        return
    from vllm.v1.worker.gpu_worker import Worker

    from rl_engine.backends.rocm.gemm.det_gemm import refresh_cached_weight_transposes

    if hasattr(Worker, _STRICT_WEIGHT_CACHE_REFRESH_MARKER):
        return
    original_finish = Worker.finish_weight_update

    def finish_weight_update_wrapped(instance: Any) -> None:
        original_finish(instance)
        model = instance.model_runner.get_model()
        refresh_cached_weight_transposes(model.parameters())

    set_patch_attribute(Worker, _STRICT_WEIGHT_CACHE_REFRESH_MARKER, original_finish)
    set_patch_attribute(Worker, "finish_weight_update", finish_weight_update_wrapped)


def _canonical_row_weight(weight, start, width):
    part = weight.narrow(1, start, width)
    if torch.version.hip is None:
        from rl_engine.backends.cuda.gemm.det_gemm import det_gemm_backend

        if det_gemm_backend() == "cublaslt_nosplitk":
            return part
    return part.contiguous()


def _allow_vllm_parameters_on_eager_fast_path() -> bool:
    """vLLM's linear weights are ``BasevLLMParameter`` subclasses.

    Their ``__torch_function__`` only forwards to ``torch.nn.Parameter``'s
    disabled implementation, so a strict custom op sees them exactly as plain
    tensors. Registering the class (which re-checks that forwarding) keeps
    the eager fast path for the packed FFN and the strict GEMM, which receive
    these weights. A vLLM whose parameter class does not qualify keeps the
    registered ops.
    """

    try:
        from vllm.model_executor.parameter import BasevLLMParameter
    except ImportError:
        return False
    return register_dispatch_transparent_type(BasevLLMParameter)


def _is_strict_profile_forward() -> bool:
    if _VLLM_DUMMY_RUN_ACTIVE:
        return True
    forward_context = sys.modules.get("vllm.forward_context")
    return (
        forward_context is not None
        and forward_context.is_forward_context_available()
        and forward_context.get_forward_context().attn_metadata is None
    )


@dataclass
class _FfnGraphCapture:
    calls: int = 0
    qkv_calls: int = 0
    o_proj_calls: int = 0
    group_calls: list[GroupExecution] = field(default_factory=list)


_FFN_GRAPH_CAPTURE: ContextVar[_FfnGraphCapture | None] = ContextVar(
    "rl_kernel_ffn_graph_capture", default=None
)


def _filter_group_execution(event: GroupExecution) -> bool:
    # This also runs inside the host callbacks of a compiled forward. Inspect
    # the current execution, since a dummy trace can serve later real requests.
    capture = _FFN_GRAPH_CAPTURE.get()
    if capture is not None:
        capture.group_calls.append(event)
        return False
    return not _is_strict_profile_forward()


def _merge_group_calls(calls: Iterable[GroupExecution]) -> tuple[GroupExecution, ...]:
    """Merge equal consecutive evidence of each path, so a replay publishes it once per route.

    Publishing one event with the summed call count leaves the same evidence as publishing its
    parts. The paths are independent, so only the order within a path matters.
    """
    merged: list[GroupExecution] = []
    last: dict[tuple[OperatorGroup, str], int] = {}
    for event in calls:
        path = (event.group, event.subpath)
        index = last.get(path)
        if index is not None and replace(merged[index], call_count=event.call_count) == event:
            total = merged[index].call_count + event.call_count
            merged[index] = replace(merged[index], call_count=total)
            continue
        last[path] = len(merged)
        # The captured calls never change again, so their evidence is read once for all replays.
        merged.append(replace(event, provenance=SettledProvenance(event.provenance)))
    return tuple(merged)


def _count_captured_ffn() -> None:
    capture = _FFN_GRAPH_CAPTURE.get()
    if capture is not None:
        capture.calls += 1


@torch.library.custom_op("rl_kernel::vllm_ffn_capture_marker", mutates_args=())
def _compiled_ffn_capture_marker(output: torch.Tensor) -> None:
    _count_captured_ffn()


@_compiled_ffn_capture_marker.register_fake
def _compiled_ffn_capture_marker_fake(output: torch.Tensor) -> None:
    return None


def _count_strict_projection(role: str) -> None:
    capture = _FFN_GRAPH_CAPTURE.get()
    if capture is not None:
        if role == "qkv":
            capture.qkv_calls += 1
        elif role == "o_proj":
            capture.o_proj_calls += 1
        return
    if _is_strict_profile_forward():
        return
    if role == "qkv":
        _STRICT_PROJECTION_STATS.executed_qkv += 1
    elif role == "o_proj":
        _STRICT_PROJECTION_STATS.executed_o_proj += 1


@torch.library.custom_op("rl_kernel::vllm_strict_qkv_marker", mutates_args=())
def _compiled_strict_qkv_marker(output: torch.Tensor) -> None:
    _count_strict_projection("qkv")


@_compiled_strict_qkv_marker.register_fake
def _compiled_strict_qkv_marker_fake(output: torch.Tensor) -> None:
    return None


@torch.library.custom_op("rl_kernel::vllm_strict_o_proj_marker", mutates_args=())
def _compiled_strict_o_proj_marker(output: torch.Tensor) -> None:
    _count_strict_projection("o_proj")


@_compiled_strict_o_proj_marker.register_fake
def _compiled_strict_o_proj_marker_fake(output: torch.Tensor) -> None:
    return None


# The host-only markers survive Inductor and run on the actual capture/execution.
has_side_effect(torch.ops.rl_kernel.vllm_ffn_capture_marker.default)
has_side_effect(torch.ops.rl_kernel.vllm_strict_qkv_marker.default)
has_side_effect(torch.ops.rl_kernel.vllm_strict_o_proj_marker.default)


def _record_strict_projection_execution(output: torch.Tensor, role: str) -> None:
    if torch._dynamo.is_compiling():
        if role == "qkv":
            _compiled_strict_qkv_marker(output)
        elif role == "o_proj":
            _compiled_strict_o_proj_marker(output)
        return
    _count_strict_projection(role)


def _patch_graph_replay(
    integration: VllmIntegration, ffn_selected: Callable[..., Any] | None = None
) -> None:
    if integration.plan.uses_group_routing:
        set_patch_attribute(integration, "group_execution_filter", _filter_group_execution)
    graph_context: Any = torch.cuda.graph
    graph_type: Any = torch.cuda.CUDAGraph
    if getattr(graph_type, _GRAPH_PATCH_MARKER, False):
        existing_state = getattr(graph_type.replay, _GRAPH_REPLAY_STATE_MARKER, None)
        if isinstance(existing_state, dict):
            if existing_state.get("integration") is not integration:
                set_patch_item(existing_state, "integration", integration)
                set_patch_item(existing_state, "ffn_selected", ffn_selected)
            elif ffn_selected is not None:
                set_patch_item(existing_state, "ffn_selected", ffn_selected)
        return
    state: dict[str, Any] = {
        "integration": integration,
        "ffn_selected": ffn_selected,
    }
    enter, exit_, replay = graph_context.__enter__, graph_context.__exit__, graph_type.replay
    runtime_platform = "rocm" if torch.version.hip is not None else "cuda"
    execution_mode = "compiled_hip_graph" if runtime_platform == "rocm" else "compiled_cuda_graph"

    @wraps(enter)
    def capture_enter(context):
        result = enter(context)
        context._rl_kernel_capture = _FfnGraphCapture()
        context._rl_kernel_token = _FFN_GRAPH_CAPTURE.set(context._rl_kernel_capture)
        setattr(context.cuda_graph, _GROUP_GRAPH_CALLS, None)
        setattr(context.cuda_graph, _FFN_GRAPH_CALLS, 0)
        setattr(context.cuda_graph, _ATTN_QKV_GRAPH_CALLS, 0)
        setattr(context.cuda_graph, _ATTN_O_PROJ_GRAPH_CALLS, 0)
        return result

    @wraps(exit_)
    def capture_exit(context, exc_type, exc_value, traceback):
        try:
            result = exit_(context, exc_type, exc_value, traceback)
            if exc_type is None:
                if context._rl_kernel_capture.group_calls:
                    setattr(
                        context.cuda_graph,
                        _GROUP_GRAPH_CALLS,
                        (
                            state["integration"],
                            _merge_group_calls(context._rl_kernel_capture.group_calls),
                        ),
                    )
                setattr(context.cuda_graph, _FFN_GRAPH_CALLS, context._rl_kernel_capture.calls)
                setattr(
                    context.cuda_graph,
                    _ATTN_QKV_GRAPH_CALLS,
                    context._rl_kernel_capture.qkv_calls,
                )
                setattr(
                    context.cuda_graph,
                    _ATTN_O_PROJ_GRAPH_CALLS,
                    context._rl_kernel_capture.o_proj_calls,
                )
            return result
        finally:
            _FFN_GRAPH_CAPTURE.reset(context._rl_kernel_token)

    @wraps(replay)
    def replay_graph(graph, *args, **kwargs):
        result = replay(graph, *args, **kwargs)
        calls = getattr(graph, _FFN_GRAPH_CALLS, 0)
        qkv_calls = getattr(graph, _ATTN_QKV_GRAPH_CALLS, 0)
        o_proj_calls = getattr(graph, _ATTN_O_PROJ_GRAPH_CALLS, 0)
        active_integration = state["integration"]
        active_ffn = state["ffn_selected"]
        grouped = getattr(graph, _GROUP_GRAPH_CALLS, None)
        if (
            grouped is not None
            and grouped[0] is active_integration
            and not _is_strict_profile_forward()
        ):
            for event in grouped[1]:
                active_integration.publish_group_execution(event, execution_mode=execution_mode)
        if not _VLLM_DUMMY_RUN_ACTIVE:
            if qkv_calls:
                _STRICT_PROJECTION_STATS.executed_qkv += qkv_calls
            if o_proj_calls:
                _STRICT_PROJECTION_STATS.executed_o_proj += o_proj_calls
            if calls and active_ffn is not None and active_integration is not None:
                active_integration.record_execution(
                    "ffn",
                    active_ffn,
                    call_count=calls,
                    execution_mode=execution_mode,
                    execution_provenance=(
                        {"runtime_platform": runtime_platform}
                        if active_integration.plan.implementation_for("ffn", "rollout")
                        is Implementation.PRODUCTION
                        else None
                    ),
                )
        return result

    setattr(replay_graph, _GRAPH_REPLAY_STATE_MARKER, state)
    set_patch_attribute(graph_context, "__enter__", capture_enter)
    set_patch_attribute(graph_context, "__exit__", capture_exit)
    set_patch_attribute(graph_type, "replay", replay_graph)
    set_patch_attribute(graph_type, _GRAPH_PATCH_MARKER, True)


def _patch_rollout_compile_factors(plan: IntegrationPlan) -> None:
    envs: Any = importlib.import_module("vllm.envs")
    original = getattr(envs, "compile_factors", None)
    if original is None:
        return
    routes = tuple(plan.cases[module].case_id for module in ("attention", "ffn", "logp"))

    group_plan = plan.group_plan
    group_route = (
        (group_plan.mode.value, tuple(sorted(group.value for group in group_plan.enabled_groups)))
        if group_plan is not None
        else None
    )

    @wraps(original)
    def compile_factors() -> dict[str, Any]:
        # vLLM uses these factors in both its AOT and Inductor cache keys.
        return {
            **original(),
            "rl_kernel_rollout": (
                1,
                routes,
                os.getenv("RL_KERNEL_STRICT_CANONICAL_TP"),
                os.getenv("RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE"),
                os.getenv("RL_KERNEL_DET_GEMM_BACKEND"),
                os.getenv("RL_KERNEL_VLLM_STRICT_MOE"),
                group_route,
            ),
        }

    set_patch_attribute(envs, "compile_factors", compile_factors)


def _patch_qwen_ffn(integration: VllmIntegration) -> None:
    from vllm.model_executor.models.qwen2 import Qwen2MLP

    operator: VllmFFNOperator | None = None
    plan = integration.plan
    grouped = plan.uses_group_routing
    deterministic_collectives = plan.group_enabled(G5) if grouped else True
    if plan.uses_rl_kernel(G2, module="ffn", target="rollout"):
        operator = (
            VllmFFNOperator(
                deterministic_collectives=deterministic_collectives, integration=integration
            )
            if grouped
            else VllmFFNOperator()
        )
        integration.install_operator("ffn", operator)
    elif grouped:
        return
    if hasattr(Qwen2MLP, _PATCH_MARKER):
        raise RuntimeError("vLLM Qwen2MLP is already RL-Kernel patched")
    original = Qwen2MLP.forward
    selected = operator if operator is not None else original
    is_npu = _npu_available()
    if not is_npu:
        _patch_graph_replay(integration, None if grouped else selected)

    if operator is not None:
        if hasattr(Qwen2MLP, _STRICT_FFN_INIT_MARKER):
            raise RuntimeError("vLLM Qwen2MLP init is already RL-Kernel patched")
        original_init = Qwen2MLP.__init__
        compiled_evidence_armed = False

        def wrapped_init(instance: Any, *args: Any, **kwargs: Any) -> None:
            nonlocal compiled_evidence_armed
            original_init(instance, *args, **kwargs)
            if grouped and (
                operator.preflight_fatal_reason(instance) is not None
                or operator.preflight_reason(instance) is not None
            ):
                return
            _handle, tp_world_size = operator.bind_packed_inference(instance)
            if is_npu and not compiled_evidence_armed:
                # Ascend has no CUDA graph to count. A compiled custom op may run
                # during warmup or capture; its Python callback cannot prove a
                # device graph replay.
                from rl_engine.backends.ascend.ffn.ffn import register_packed_inference_observer

                register_packed_inference_observer(
                    lambda: integration.record_execution(
                        "ffn", operator, execution_mode="compiled_npu_op"
                    )
                )
                compiled_evidence_armed = True
            if deterministic_collectives and (tp_world_size > 1 or torch.version.hip is not None):
                _configure_strict_ffn_compilation()

        set_patch_attribute(Qwen2MLP, _STRICT_FFN_INIT_MARKER, original_init)
        set_patch_attribute(Qwen2MLP, "__init__", wrapped_init)

    def wrapped(instance: Any, hidden_states: torch.Tensor) -> torch.Tensor:
        if is_npu:
            # The CUDA graph markers and vLLM's profile check do not apply on Ascend.
            return integration.execute("ffn", original, instance, hidden_states)
        if grouped:
            # Group routing owns the preflight, fallback and compiled execution evidence.
            return integration.execute(
                "ffn",
                original,
                instance,
                hidden_states,
                profile_only=not torch._dynamo.is_compiling()
                and _FFN_GRAPH_CAPTURE.get() is None
                and _is_strict_profile_forward(),
            )
        if torch._dynamo.is_compiling():
            output = selected(instance, hidden_states)
            _compiled_ffn_capture_marker(output)
            return output
        if _FFN_GRAPH_CAPTURE.get() is not None:
            output = selected(instance, hidden_states)
            _count_captured_ffn()
            return output
        return integration.execute(
            "ffn", original, instance, hidden_states, profile_only=_is_strict_profile_forward()
        )

    set_patch_attribute(Qwen2MLP, _PATCH_MARKER, original)
    set_patch_attribute(Qwen2MLP, "forward", wrapped)
    integration.record_installed_hook("ffn", "vllm.model_executor.models.qwen2.Qwen2MLP.forward")
    if grouped and deterministic_collectives:
        integration.record_group_hook(G5, "ffn_collective", "vllm.Qwen2MLP.packed_tp")


def _install_flash_attn_ops_compatibility() -> None:
    """Supply the legacy rotary import tree when an FA4-only package is installed."""

    try:
        importlib.import_module("flash_attn.ops.triton.rotary")
        return
    except (ImportError, OSError, RuntimeError):
        pass

    from vllm.vllm_flash_attn import ops as bundled_ops
    from vllm.vllm_flash_attn.ops import triton as bundled_triton
    from vllm.vllm_flash_attn.ops.triton import rotary as bundled_rotary

    for name, module in (
        ("flash_attn.ops", bundled_ops),
        ("flash_attn.ops.triton", bundled_triton),
        ("flash_attn.ops.triton.rotary", bundled_rotary),
    ):
        if name not in sys.modules:
            set_patch_item(sys.modules, name, module)


def _o_proj_tp_group(module: Any) -> Any:
    group = getattr(module, _STRICT_O_PROJ_TP_GROUP, None)
    if group is not None:
        return group
    collective = getattr(module, _STRICT_O_PROJ_COLLECTIVE_MARKER, None)
    for owner, names in (
        (collective, ("process_group", "group", "_group")),
        (module, ("tp_group",)),
    ):
        for name in names:
            group = getattr(owner, name, None)
            if group is not None:
                return getattr(group, "cpu_group", None) or getattr(group, "device_group", group)
    try:
        from vllm.distributed.parallel_state import get_tp_group

        coordinator = get_tp_group()
        group = getattr(coordinator, "cpu_group", None) or getattr(
            coordinator, "device_group", None
        )
        if group is not None:
            return group
    except (ImportError, AssertionError, RuntimeError):
        pass
    if torch.distributed.get_world_size() >= int(module.tp_size):
        return None
    raise RuntimeError("vLLM o_proj preflight requires an initialized TP process group")


def _patch_qwen3_strict_model(
    *,
    rms_norm_cls: type[Any] | None = None,
    rotary_cls: type[Any] | None = None,
    linear_method_cls: type[Any] | None = None,
    attention_cls: type[Any] | Iterable[type[Any]] | None = None,
    row_parallel_cls: type[Any] | None = None,
    det_gemm: Any | None = None,
    integration: VllmIntegration | None = None,
    use_strict_norm: bool = True,
    use_strict_projections: bool = True,
    deterministic_collectives: bool = True,
) -> None:
    """Align vLLM's RMSNorm and Attention projections across Qwen model families."""

    production_classes = rms_norm_cls is None or linear_method_cls is None or attention_cls is None
    if production_classes:
        from vllm.model_executor.layers.layernorm import RMSNorm
        from vllm.model_executor.layers.linear import RowParallelLinear, UnquantizedLinearMethod
        from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding

        if rms_norm_cls is None:
            rms_norm_cls = RMSNorm
        if rotary_cls is None:
            rotary_cls = RotaryEmbedding
        if linear_method_cls is None:
            linear_method_cls = UnquantizedLinearMethod
        if row_parallel_cls is None:
            row_parallel_cls = RowParallelLinear
    active_integration = integration or get_active_integration("vllm")
    if isinstance(active_integration, VllmIntegration):
        _patch_graph_replay(active_integration)
    elif integration is not None:
        set_patch_attribute(integration, "group_execution_filter", _filter_group_execution)
    attention_classes = _normalize_attention_classes(
        attention_cls, production_classes=production_classes
    )
    assert rms_norm_cls is not None
    assert linear_method_cls is not None
    if use_strict_norm and rotary_cls is not None:
        _patch_strict_rocm_rotary_embedding(rotary_cls)
    if det_gemm is None and use_strict_projections:
        det_gemm = _strict_attention_projection_op()
    rocm_linear_all_reduce = None
    rocm_reduce_from_slot = None
    register_rocm_linear_staging = None
    if torch.version.hip is not None and deterministic_collectives:
        from rl_engine.backends.rocm.gemm.det_gemm import (
            det_gemm_linear_all_reduce_inference,
            register_det_gemm_all_reduce_staging,
            row_parallel_reduce_from_slot,
        )

        rocm_linear_all_reduce = det_gemm_linear_all_reduce_inference
        rocm_reduce_from_slot = row_parallel_reduce_from_slot
        register_rocm_linear_staging = register_det_gemm_all_reduce_staging

    unquantized_apply = linear_method_cls.apply
    original_rms_forward_native = rms_norm_cls.forward_native

    def deterministic_linear_apply(
        method: Any,
        layer: Any,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        marker = getattr(layer, _STRICT_PROJECTION_MARKER, None)
        if marker not in _STRICT_PROJECTION_ATTN_ROLES:
            unmarked_role = None if marker is not None else _is_unmarked_attention_projection(layer)
            if unmarked_role is not None:
                integration = get_active_integration("vllm")
                if torch._dynamo.is_compiling():
                    strict_attn_active = (
                        integration is None
                        or integration.plan.implementation_for("attention", "rollout")
                        is Implementation.RL_KERNEL
                    )
                    if strict_attn_active:
                        if integration is not None:
                            integration.record_fallback(
                                "attention",
                                "unpatched vLLM attention projection attempted compiled stock "
                                f"apply ({unmarked_role})",
                            )
                        raise RuntimeError(
                            "strict vLLM attention projection is unpatched under torch.compile "
                            f"({unmarked_role})"
                        )
                elif integration is not None:
                    integration.record_fallback(
                        "attention",
                        "unpatched vLLM attention projection executed stock apply "
                        f"({unmarked_role})",
                    )
            return unquantized_apply(method, layer, x, bias)
        if det_gemm is None:
            raise RuntimeError("strict attention projection requires a GEMM operator")
        x_2d = x.reshape(-1, x.shape[-1])
        linear = getattr(det_gemm, "linear", None)
        tp_world = int(getattr(layer, "tp_size", 1))
        configured_tp = (
            os.getenv("RL_KERNEL_STRICT_CANONICAL_TP") if deterministic_collectives else None
        )
        canonical_tp = tp_world if configured_tp is None else int(configured_tp)
        if canonical_tp < tp_world or canonical_tp % tp_world:
            raise RuntimeError(
                "RL_KERNEL_STRICT_CANONICAL_TP must be a positive multiple of "
                f"rollout TP={tp_world}, got {canonical_tp}"
            )
        canonical_chunks = canonical_tp // tp_world

        def project(
            input_2d: torch.Tensor,
            weight: torch.Tensor,
            projection_bias: torch.Tensor | None = None,
            *,
            out: torch.Tensor | None = None,
        ) -> torch.Tensor:
            result = (
                linear(input_2d, weight, out=out)
                if linear is not None
                else det_gemm(input_2d, weight.t().contiguous())
            )
            if projection_bias is not None:
                result = result + projection_bias
            return result

        def _compute_strict_projection() -> torch.Tensor:
            if marker == "qkv" and canonical_chunks > 1 and torch.version.hip is None:
                from rl_engine.backends.cuda.gemm.det_gemm import det_gemm_backend

                if det_gemm_backend() == "cublaslt_nosplitk":
                    # Columns are independent: grouping them changes neither K nor
                    # any accumulation/reduction tree in the no-split-K backend.
                    return project(x_2d, layer.weight, bias)

            if marker == "qkv" and canonical_chunks > 1:
                partition_sizes = tuple(int(size) for size in layer.output_partition_sizes)
                if len(partition_sizes) != 3 or sum(partition_sizes) != layer.weight.size(0):
                    raise RuntimeError("strict QKV projection has an invalid fused weight layout")
                # Functional split avoids binding Tensor.split through vLLM's
                # Parameter.__torch_function__ override during AOT tracing.
                weight_parts = torch.split(layer.weight, partition_sizes, dim=0)
                bias_parts = (
                    (None, None, None)
                    if bias is None
                    else torch.split(bias, partition_sizes, dim=0)
                )
                component_outputs: list[list[torch.Tensor]] = [[], [], []]
                for chunk in range(canonical_chunks):
                    chunk_weights = []
                    chunk_biases = []
                    chunk_sizes = []
                    for weight_part, bias_part in zip(weight_parts, bias_parts, strict=True):
                        if weight_part.size(0) % canonical_chunks:
                            raise RuntimeError(
                                "strict QKV projection cannot form canonical TP shards"
                            )
                        rows = weight_part.size(0) // canonical_chunks
                        start = chunk * rows
                        chunk_weights.append(weight_part.narrow(0, start, rows))
                        chunk_sizes.append(rows)
                        if bias_part is not None:
                            chunk_biases.append(bias_part.narrow(0, start, rows))
                    chunk_output = project(
                        x_2d,
                        torch.cat(chunk_weights, dim=0).contiguous(),
                        None if bias is None else torch.cat(chunk_biases, dim=0).contiguous(),
                    )
                    for component, value in enumerate(chunk_output.split(chunk_sizes, dim=1)):
                        component_outputs[component].append(value)
                return torch.cat(
                    [torch.cat(values, dim=1) for values in component_outputs],
                    dim=1,
                )

            collective = getattr(layer, _STRICT_O_PROJ_COLLECTIVE_MARKER, None)
            if collective is not None and torch.version.hip is not None and canonical_chunks == 1:
                if bias is not None or rocm_linear_all_reduce is None:
                    raise RuntimeError("strict ROCm o_proj fusion requires a bias-free linear")
                return rocm_linear_all_reduce(
                    x_2d,
                    layer.weight,
                    collective_handle=int(getattr(layer, _STRICT_O_PROJ_COMPILED_COLLECTIVE_SLOT)),
                )
            direct_output = None
            if (
                collective is not None
                and bias is None
                and linear is not None
                and canonical_chunks == 1
            ):
                direct_output = collective.direct_staging_view(
                    (x_2d.size(0), layer.weight.shape[0]),
                    dtype=x.dtype,
                )
                if direct_output is not None:
                    deterministic_staging_reserve(
                        direct_output,
                        collective_handle=int(collective._handle),
                    )
            if marker == "o_proj" and canonical_chunks > 1:
                if x_2d.size(1) % canonical_chunks or layer.weight.size(1) != x_2d.size(1):
                    raise RuntimeError(
                        "strict Attention output projection cannot form canonical TP shards"
                    )
                width = x_2d.size(1) // canonical_chunks
                partials = [
                    project(
                        x_2d.narrow(1, chunk * width, width).contiguous(),
                        _canonical_row_weight(layer.weight, chunk * width, width),
                    )
                    for chunk in range(canonical_chunks)
                ]
                while len(partials) > 1:
                    partials = [
                        partials[index] + partials[index + 1]
                        for index in range(0, len(partials), 2)
                    ]
                output_2d = partials[0]
                if bias is not None:
                    output_2d = output_2d + bias
            else:
                output_2d = project(
                    x_2d,
                    layer.weight,
                    bias,
                    out=direct_output,
                )
            setattr(layer, _STRICT_DIRECT_STAGING_MARKER, direct_output is not None)
            return output_2d

        output = _compute_strict_projection().reshape(*x.shape[:-1], layer.weight.shape[0])
        _record_strict_projection_execution(output, marker)
        return output

    routed_row_cls = (
        row_parallel_cls
        if use_strict_projections and (integration is not None or deterministic_collectives)
        else None
    )

    def projection_rejection(layer: Any, x: torch.Tensor, partitions: int = 1) -> str | None:
        weight = getattr(layer, "weight", None)
        if (
            not isinstance(weight, torch.Tensor)
            or weight.ndim != 2
            or x.ndim < 2
            or x.dtype != weight.dtype
            or x.size(-1) != weight.size(-1) * partitions
        ):
            return "projection requires matching hidden and weight dimensions"
        if (
            getattr(layer, _STRICT_O_PROJ_FUSED_ALL_REDUCE_MARKER, False)
            and getattr(layer, "bias", None) is not None
            and not layer.skip_bias_add
        ):
            return "strict ROCm o_proj fusion requires a bias-free linear"
        return None

    def routed_linear_apply(method: Any, layer: Any, x: torch.Tensor, bias=None):
        marker = getattr(layer, _STRICT_PROJECTION_MARKER, None)
        if integration is None or marker not in {"qkv", "o_proj"}:
            return deterministic_linear_apply(method, layer, x, bias)

        if marker == "o_proj" and routed_row_cls is not None and isinstance(layer, routed_row_cls):
            # RowParallelLinear owns routing and the collective. Its native
            # forward can be selected because a different rank rejected.
            native_fallback = (
                getattr(layer, _COMPILED_NATIVE_ROW_FALLBACK, False)
                if torch._dynamo.is_compiling()
                else _NATIVE_ROW_FALLBACK.get() is layer
            )
            if (
                not integration.plan.group_enabled(G2)
                or native_fallback
                or projection_rejection(layer, x) is not None
            ):
                return unquantized_apply(method, layer, x, bias)
            return deterministic_linear_apply(method, layer, x, bias)

        def project():
            reason = projection_rejection(layer, x)
            if reason is not None:
                raise UnsupportedGroupPath(reason)
            return deterministic_linear_apply(method, layer, x, bias)

        return integration.execute_group(
            G2,
            "qkv_proj" if marker == "qkv" else "o_proj",
            project,
            lambda: unquantized_apply(method, layer, x, bias),
            backend="rlkernel.det_gemm.projection.v1",
        )

    def strict_attention_rms_norm_forward(
        instance: Any,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        def aligned():
            if residual is not None:
                raise UnsupportedGroupPath(
                    "strict Attention Q/K RMSNorm does not accept a residual"
                )
            if instance.variance_size_override is not None:
                raise UnsupportedGroupPath(
                    "strict Attention Q/K RMSNorm requires the full head dimension"
                )
            weight = instance.weight.data if instance.has_weight else None
            if weight is None:
                raise UnsupportedGroupPath("strict Attention Q/K RMSNorm requires a weight")
            return strict_rms_norm(x, weight, eps=instance.variance_epsilon)

        if integration is None:
            return aligned()
        return integration.execute_group(
            G1,
            "rmsnorm",
            aligned,
            lambda: original_rms_forward_native(instance, x, residual),
            backend="rlkernel.rms_norm.strict.v1",
        )

    def require_rocm_graph_runtime() -> None:
        if not production_classes or torch.version.hip is None:
            return
        if (
            integration is not None
            and not integration.fail_on_fallback
            and not deterministic_collectives
        ):
            return
        from vllm.config import CompilationMode, CUDAGraphMode, get_current_vllm_config_or_none

        config = get_current_vllm_config_or_none()
        model_config = None if config is None else config.model_config
        compilation_config = None if config is None else config.compilation_config
        if (
            model_config is None
            or model_config.enforce_eager is True
            or compilation_config is None
            or compilation_config.mode == CompilationMode.NONE
            or compilation_config.cudagraph_mode == CUDAGraphMode.NONE
        ):
            raise RuntimeError(
                "strict ROCm rollout requires compilation and HIP graph capture enabled"
            )

    def bind_attention_rms_norm(attention: Any, name: str) -> None:
        norm = getattr(attention, name, None)
        if not isinstance(norm, rms_norm_cls):
            raise RuntimeError(f"strict Qwen3 Attention requires an RMSNorm {name} instance")
        if getattr(norm, _STRICT_ATTENTION_RMS_NORM_MARKER, False):
            raise RuntimeError(f"strict Qwen3 Attention {name} is already bound")
        norm._forward_method = MethodType(strict_attention_rms_norm_forward, norm)
        setattr(norm, _STRICT_ATTENTION_RMS_NORM_MARKER, True)

    def strict_rms_norm_forward_cuda(
        instance: Any,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if instance.variance_size_override is not None:
            if integration is not None:
                raise UnsupportedGroupPath("strict RMSNorm requires the full variance dimension")
            return original_rms_forward_native(instance, x, residual)
        weight = instance.weight.data if instance.has_weight else None
        if weight is None:
            if integration is not None:
                raise UnsupportedGroupPath("strict RMSNorm requires an affine weight")
            return original_rms_forward_native(instance, x, residual)
        if residual is None:
            return strict_rms_norm(
                x,
                weight,
                eps=instance.variance_epsilon,
            )
        return strict_add_rms_norm(
            x,
            residual,
            weight,
            eps=instance.variance_epsilon,
        )

    def routed_rms_norm(instance: Any, x: torch.Tensor, residual=None):
        if integration is None:
            return strict_rms_norm_forward_cuda(instance, x, residual)
        return integration.execute_group(
            G1,
            "rmsnorm",
            lambda: strict_rms_norm_forward_cuda(instance, x, residual),
            lambda: original_rms_forward_native(instance, x, residual),
            backend="rlkernel.rms_norm.strict.v1",
        )

    def bind_o_proj_collective(module: Any) -> None:
        global _RLK_O_PROJ_COLLECTIVE_BACKEND

        if int(getattr(module, "tp_size", 1)) <= 1 or not getattr(module, "reduce_results", True):
            _RLK_O_PROJ_COLLECTIVE_BACKEND = "none"
            return
        from vllm.distributed.parallel_state import get_tp_group

        coordinator = get_tp_group()
        group = getattr(coordinator, "device_group", coordinator)
        collective = collective_for_group(group)
        if collective is None:
            raise RuntimeError("strict rollout o_proj requires an initialized TP process group")
        setattr(module, _STRICT_O_PROJ_COLLECTIVE_MARKER, collective)
        setattr(module, _STRICT_O_PROJ_TP_GROUP, getattr(coordinator, "cpu_group", None) or group)
        backend_id = getattr(collective, "backend_id", None)
        if not isinstance(backend_id, str) or not backend_id.strip():
            raise RuntimeError("strict rollout o_proj collective has no backend identity")
        _RLK_O_PROJ_COLLECTIVE_BACKEND = backend_id.strip()
        max_capture = int(os.getenv("RL_KERNEL_VLLM_CUDAGRAPH_MAX_CAPTURE_SIZE", "0"))
        if max_capture <= 0:
            raise RuntimeError(
                "strict rollout direct staging requires a positive graph capture size"
            )
        collective.prepare_direct_staging_views(
            ((batch, int(module.weight.shape[0])) for batch in range(1, max_capture + 1)),
            dtype=module.weight.dtype,
        )
        if torch.version.hip is not None and production_classes:
            staging = collective.direct_staging_view(
                (max_capture, int(module.weight.shape[0])),
                dtype=module.weight.dtype,
            )
            if staging is None:
                raise RuntimeError("strict ROCm o_proj staging allocation failed")
            if register_rocm_linear_staging is None:
                raise RuntimeError("strict ROCm o_proj staging registry is unavailable")
            compiled_slot = register_rocm_linear_staging(int(collective._handle), staging)
            setattr(module, _STRICT_O_PROJ_COMPILED_COLLECTIVE_SLOT, compiled_slot)
            canonical_tp = int(os.getenv("RL_KERNEL_STRICT_CANONICAL_TP", str(module.tp_size)))
            setattr(
                module,
                _STRICT_O_PROJ_FUSED_ALL_REDUCE_MARKER,
                canonical_tp == int(module.tp_size),
            )

    if routed_row_cls is not None and not hasattr(
        routed_row_cls, _STRICT_ROW_PARALLEL_PATCH_MARKER
    ):
        row_parallel_forward = routed_row_cls.forward

        def deterministic_row_parallel_forward(instance: Any, input_: torch.Tensor) -> Any:
            collective = getattr(instance, _STRICT_O_PROJ_COLLECTIVE_MARKER, None)
            if collective is None:
                output = row_parallel_forward(instance, input_)
                if (
                    integration is not None
                    and deterministic_collectives
                    and int(instance.tp_size) == 1
                ):
                    integration.record_collective_execution(
                        "o_proj_collective",
                        tp_world=1,
                        cp_world=_vllm_cp_world(),
                        backend="none",
                        dependency=output[0] if isinstance(output, tuple) else output,
                    )
                return output

            if instance.input_is_parallel:
                input_parallel = input_
            else:
                from vllm.distributed import split_tensor_along_last_dim

                input_parallel = split_tensor_along_last_dim(
                    input_, num_partitions=instance.tp_size
                )[instance.tp_rank].contiguous()

            assert instance.quant_method is not None
            bias_ = None if (instance.tp_rank > 0 or instance.skip_bias_add) else instance.bias
            output_parallel = instance.quant_method.apply(instance, input_parallel, bias_)

            if instance.reduce_results and instance.tp_size > 1:
                if bool(getattr(instance, _STRICT_O_PROJ_FUSED_ALL_REDUCE_MARKER, False)):
                    output = output_parallel
                elif rocm_reduce_from_slot is not None:
                    output = rocm_reduce_from_slot(
                        output_parallel,
                        int(getattr(instance, _STRICT_O_PROJ_COMPILED_COLLECTIVE_SLOT)),
                    )
                elif bool(getattr(instance, _STRICT_DIRECT_STAGING_MARKER, False)):
                    output = deterministic_all_reduce_staged(
                        output_parallel,
                        collective_handle=int(collective._handle),
                    )
                else:
                    deterministic_all_reduce_inplace(
                        output_parallel,
                        collective_handle=int(collective._handle),
                    )
                    output = output_parallel
                if integration is not None:
                    integration.record_collective_execution(
                        "o_proj_collective",
                        tp_world=int(instance.tp_size),
                        cp_world=_vllm_cp_world(),
                        backend=f"rlkernel.{collective.backend_id}",
                        dependency=output,
                    )
            else:
                output = output_parallel

            if not instance.return_bias:
                return output
            output_bias = instance.bias if instance.skip_bias_add else None
            return output, output_bias

        def strict_row_parallel_forward(instance: Any, input_: torch.Tensor) -> Any:
            if getattr(instance, _STRICT_PROJECTION_MARKER, None) != "o_proj":
                return row_parallel_forward(instance, input_)
            setattr(instance, _STRICT_DIRECT_STAGING_MARKER, False)
            if integration is None:
                return deterministic_row_parallel_forward(instance, input_)

            def native():
                if torch._dynamo.is_compiling():
                    # Dynamo tracks the layer attribute within the trace.
                    previous = getattr(instance, _COMPILED_NATIVE_ROW_FALLBACK, False)
                    setattr(instance, _COMPILED_NATIVE_ROW_FALLBACK, True)
                    try:
                        return row_parallel_forward(instance, input_)
                    finally:
                        setattr(instance, _COMPILED_NATIVE_ROW_FALLBACK, previous)
                token = _NATIVE_ROW_FALLBACK.set(instance)
                try:
                    return row_parallel_forward(instance, input_)
                finally:
                    _NATIVE_ROW_FALLBACK.reset(token)

            if not integration.plan.group_enabled(G2):
                return native()
            partitions = 1 if getattr(instance, "input_is_parallel", True) else instance.tp_size
            agreed_reason = projection_rejection(instance, input_, partitions)
            method = getattr(instance, "quant_method", None)
            if agreed_reason is None and (
                type(method) is not linear_method_cls
                or getattr(type(method), "apply", None) is not routed_linear_apply
                or "apply" in getattr(method, "__dict__", {})
            ):
                agreed_reason = "o_proj requires the patched unquantized linear method"
            if (
                int(instance.tp_size) > 1
                and instance.reduce_results
                and torch.distributed.is_available()
                and torch.distributed.is_initialized()
            ):
                if (
                    agreed_reason is None
                    and deterministic_collectives
                    and getattr(instance, _STRICT_O_PROJ_COLLECTIVE_MARKER, None) is None
                ):
                    agreed_reason = "strict rollout o_proj requires a bound TP collective"
                agreed_reason = resolve_group_preflight(
                    agreed_reason, _o_proj_tp_group(instance), int(instance.tp_size)
                )

            def selected():
                if agreed_reason is not None:
                    raise UnsupportedGroupPath(agreed_reason)
                return deterministic_row_parallel_forward(instance, input_)

            return integration.execute_group(
                G2,
                "o_proj",
                selected,
                native if agreed_reason is not None else None,
                backend="rlkernel.det_gemm.projection.v1",
                coupled_collective="o_proj_collective",
            )

        set_patch_attribute(routed_row_cls, _STRICT_ROW_PARALLEL_PATCH_MARKER, row_parallel_forward)
        set_patch_attribute(routed_row_cls, "forward", strict_row_parallel_forward)

    if use_strict_norm and not hasattr(rms_norm_cls, _STRICT_RMS_NORM_INIT_MARKER):
        rms_norm_init = rms_norm_cls.__init__

        def rms_norm_init_wrapped(instance: Any, *args: Any, **kwargs: Any) -> None:
            rms_norm_init(instance, *args, **kwargs)
            instance._forward_method = instance.forward_cuda

        set_patch_attribute(rms_norm_cls, _STRICT_RMS_NORM_INIT_MARKER, rms_norm_init)
        set_patch_attribute(rms_norm_cls, "__init__", rms_norm_init_wrapped)
        set_patch_attribute(rms_norm_cls, "forward_cuda", routed_rms_norm)
        if integration is not None:
            integration.record_group_hook(G1, "rmsnorm", "vllm.RMSNorm.forward_cuda")

    cuda_rope: Any = None
    if (
        use_strict_norm
        and rotary_cls is not None
        and not hasattr(rotary_cls, _STRICT_ROTARY_INIT_MARKER)
    ):
        rotary_init = rotary_cls.__init__
        rotary_forward = rotary_cls.forward_cuda
        original_rotary = getattr(rotary_cls, _STRICT_ROCM_ROPE_PATCH_MARKER, None)

        if integration is not None:
            cuda_rope = sm90_rope_operator()

        def routed_rotary(instance: Any, *args: Any, **kwargs: Any):
            assert integration is not None

            def native():
                forward = original_rotary if original_rotary is not None else rotary_forward
                return forward(instance, *args, **kwargs)

            def aligned():
                if not getattr(instance, "is_neox_style", True):
                    raise UnsupportedGroupPath("aligned RoPE requires the NeoX rotary layout")
                if original_rotary is None:
                    if type(instance) is not rotary_cls:
                        raise UnsupportedGroupPath("CUDA RoPE requires standard RotaryEmbedding")
                    return _sm90_rotary_embedding(cuda_rope, instance, *args, **kwargs)
                return rotary_forward(instance, *args, **kwargs)

            return integration.execute_group(
                G1, "rope", aligned, native, backend="rlkernel.rope.aligned.v1"
            )

        def rotary_init_wrapped(instance: Any, *args: Any, **kwargs: Any) -> None:
            rotary_init(instance, *args, **kwargs)
            instance._forward_method = instance.forward_cuda
            cache = getattr(instance, "cos_sin_cache", None)
            prepare = getattr(instance, "_rl_kernel_prepare_strict_rocm_tables", None)
            if isinstance(cache, torch.Tensor) and cache.is_cuda and callable(prepare):
                prepare(cache.device)
            if original_rotary is None and type(instance) is rotary_cls:
                _prepare_sm90_rope_table(cuda_rope, instance)

        set_patch_attribute(rotary_cls, _STRICT_ROTARY_INIT_MARKER, rotary_init)
        if integration is not None:
            set_patch_attribute(rotary_cls, "forward_cuda", routed_rotary)
            integration.record_group_hook(G1, "rope", "vllm.RotaryEmbedding.forward_cuda")
        set_patch_attribute(rotary_cls, "__init__", rotary_init_wrapped)

    if use_strict_projections and not hasattr(
        linear_method_cls, _STRICT_ATTENTION_LINEAR_APPLY_PATCH_MARKER
    ):
        set_patch_attribute(
            linear_method_cls, _STRICT_ATTENTION_LINEAR_APPLY_PATCH_MARKER, unquantized_apply
        )
        set_patch_attribute(linear_method_cls, "apply", routed_linear_apply)
        if integration is not None:
            integration.record_group_hook(G2, "qkv_proj", "vllm.UnquantizedLinearMethod.apply")
            integration.record_group_hook(
                G2,
                "o_proj",
                (
                    "vllm.RowParallelLinear.forward"
                    if routed_row_cls is not None
                    else "vllm.UnquantizedLinearMethod.apply"
                ),
            )
            if deterministic_collectives:
                integration.record_group_hook(
                    G5, "o_proj_collective", "vllm.RowParallelLinear.forward"
                )

    def patch_attention_class(target_cls: type[Any]) -> None:
        if hasattr(target_cls, _STRICT_MODEL_PATCH_MARKER):
            return
        attention_init = target_cls.__init__
        attention_forward = getattr(target_cls, "forward", None)

        def strict_attention_forward(instance, positions, hidden_states):
            from rl_engine.backends.rocm.rope.qk_norm_rope import strict_qk_norm_rope

            q_norm = getattr(instance, "q_norm", None)
            k_norm = getattr(instance, "k_norm", None)
            rotary = instance.rotary_emb
            cosine = getattr(rotary, "_rl_kernel_rope_cos_fp32", None)
            sine = getattr(rotary, "_rl_kernel_rope_sin_fp32", None)
            if (
                q_norm is None
                or k_norm is None
                or instance.head_dim != 128
                or cosine is None
                or sine is None
                or q_norm.variance_size_override is not None
                or k_norm.variance_size_override is not None
                or not q_norm.has_weight
                or not k_norm.has_weight
            ):
                return attention_forward(instance, positions, hidden_states)
            qkv, _ = instance.qkv_proj(hidden_states)
            q, k, v = qkv.split([instance.q_size, instance.kv_size, instance.kv_size], dim=-1)
            query, key = strict_qk_norm_rope(
                q.view(-1, instance.num_heads, instance.head_dim),
                k.view(-1, instance.num_kv_heads, instance.head_dim),
                q_norm.weight,
                k_norm.weight,
                positions,
                cosine,
                sine,
                q_norm.variance_epsilon,
                k_norm.variance_epsilon,
            )
            if integration is not None:
                integration.record_group_execution(
                    G1, "rmsnorm", "rlkernel.rms_norm.strict.v1", dependency=query
                )
                integration.record_group_execution(
                    G1, "rope", "rlkernel.rope.aligned.v1", dependency=key
                )
            output, _ = instance.o_proj(
                instance.attn(query.reshape(q.shape), key.reshape(k.shape), v)
            )
            return output

        def sm90_attention_forward(instance, positions, hidden_states):
            assert integration is not None
            if (
                # The dtype whose bits were compared with F.rms_norm; None: no fused path.
                getattr(instance, _SM90_QK_NORM_ROPE, None) != hidden_states.dtype
                or positions.ndim != 1
                or hidden_states.ndim != 2
                or hidden_states.dtype != instance.q_norm.weight.dtype
                or hidden_states.dtype != instance.k_norm.weight.dtype
            ):
                return attention_forward(instance, positions, hidden_states)
            qkv, _ = instance.qkv_proj(hidden_states)
            q, k, v = qkv.split([instance.q_size, instance.kv_size, instance.kv_size], dim=-1)
            query, key = cuda_rope.normalize_and_rotate_pair(
                q,
                k,
                instance.q_norm.weight,
                instance.k_norm.weight,
                positions.to(torch.int64),
                *_sm90_rope_table(instance.rotary_emb),
                query_eps=instance.q_norm.variance_epsilon,
                key_eps=instance.k_norm.variance_epsilon,
            )
            # The "rmsnorm" record is shared with the hidden-size norms of the layer, which are
            # separate operators, so the "rope" record names the fused kernel.
            integration.record_group_execution(
                G1, "rmsnorm", "rlkernel.rms_norm.strict.v1", dependency=query
            )
            integration.record_group_execution(
                G1, "rope", _SM90_QK_NORM_ROPE_BACKEND, dependency=key
            )
            output, _ = instance.o_proj(instance.attn(query, key, v))
            return output

        def attention_init_wrapped(instance: Any, *args: Any, **kwargs: Any) -> None:
            require_rocm_graph_runtime()
            attention_init(instance, *args, **kwargs)
            if cuda_rope is not None and _sm90_qk_norm_rope_supported(
                cuda_rope, instance, rms_norm_cls, rotary_cls
            ):
                setattr(instance, _SM90_QK_NORM_ROPE, instance.q_norm.weight.dtype)
            if use_strict_projections:
                if getattr(instance.qkv_proj, _STRICT_PROJECTION_MARKER, None) != "qkv":
                    setattr(instance.qkv_proj, _STRICT_PROJECTION_MARKER, "qkv")
                    _STRICT_PROJECTION_STATS.bound_qkv += 1
                if getattr(instance.o_proj, _STRICT_PROJECTION_MARKER, None) != "o_proj":
                    setattr(instance.o_proj, _STRICT_PROJECTION_MARKER, "o_proj")
                    _STRICT_PROJECTION_STATS.bound_o_proj += 1
            if use_strict_norm and torch.version.hip is not None and production_classes:
                q_norm = getattr(instance, "q_norm", None)
                k_norm = getattr(instance, "k_norm", None)
                if (q_norm is None) != (k_norm is None):
                    raise RuntimeError(
                        "strict Attention requires both q_norm and k_norm when QK norm is enabled"
                    )
                if q_norm is not None and k_norm is not None:
                    bind_attention_rms_norm(instance, "q_norm")
                    bind_attention_rms_norm(instance, "k_norm")
            if (
                use_strict_projections
                and deterministic_collectives
                and getattr(instance.o_proj, _STRICT_O_PROJ_COLLECTIVE_MARKER, None) is None
            ):
                bind_o_proj_collective(instance.o_proj)

        set_patch_attribute(target_cls, _STRICT_MODEL_PATCH_MARKER, attention_init)
        set_patch_attribute(target_cls, "__init__", attention_init_wrapped)
        if (
            use_strict_norm
            and torch.version.hip is not None
            and production_classes
            and attention_forward is not None
        ):
            set_patch_attribute(target_cls, "forward", strict_attention_forward)
        elif cuda_rope is not None and attention_forward is not None:
            set_patch_attribute(target_cls, "forward", sm90_attention_forward)

    for target_cls in attention_classes:
        patch_attention_class(target_cls)


def _patch_rocm_top_p_scan(integration: VllmIntegration) -> None:
    # The exact scan mirrors the validated ATen version's reduction tree.
    if not torch.__version__.split("+")[0].startswith("2.12."):
        return
    from vllm.v1.sample.ops import topk_topp_sampler

    from rl_engine.backends.rocm.sampling.top_p_scan import apply_top_k_top_p

    original = topk_topp_sampler.apply_top_k_top_p_pytorch
    if hasattr(original, _PATCH_MARKER):
        return

    def wrapped(logits, k, p, allow_cpu_sync=False):
        # Single-row CUB and large-batch vLLM Triton scans have different
        # arithmetic contracts. Keep those native routes intact.
        if (
            p is None
            or not logits.is_cuda
            or logits.dtype != torch.float32
            or not 2 <= logits.size(0) < 8
            or logits.size(1) < 4096
            or not str(torch.cuda.get_device_properties(logits.device).gcnArchName).startswith(
                "gfx942"
            )
        ):
            return original(logits, k, p, allow_cpu_sync=allow_cpu_sync)
        return apply_top_k_top_p(logits, k, p)

    setattr(wrapped, _PATCH_MARKER, original)
    set_patch_attribute(topk_topp_sampler, "apply_top_k_top_p_pytorch", wrapped)
    integration.record_installed_hook(
        "logp", "vllm.v1.sample.ops.topk_topp_sampler.apply_top_k_top_p_pytorch"
    )


def _patch_sampler(
    integration: VllmIntegration,
    *,
    strict_linear_logp: bool,
) -> None:
    from vllm.v1.sample.sampler import Sampler

    if hasattr(Sampler, _PATCH_MARKER):
        raise RuntimeError("vLLM Sampler is already RL-Kernel patched")
    original = Sampler.forward
    grouped = integration.plan.uses_group_routing
    operator = None
    if strict_linear_logp:
        operator = VllmLogpOperator(
            original,
            strict_linear_logp=True,
            deterministic_collectives=integration.plan.group_enabled(G5) if grouped else True,
            integration=integration if grouped else None,
        )
        integration.install_operator("logp", operator)

    def wrapped(instance: Any, *args: Any, **kwargs: Any) -> Any:
        sampling_metadata = kwargs.get("sampling_metadata")
        if sampling_metadata is None and len(args) >= 2:
            sampling_metadata = args[1]
        if _is_v1_sampler_profile_batch(sampling_metadata):
            return _run_sampler_profile(integration, original, instance, *args, **kwargs)

        def native(_sampler: Any, *call_args: Any, **call_kwargs: Any) -> Any:
            return original(instance, *call_args, **call_kwargs)

        if grouped:
            assert operator is not None
            return operator(instance, *args, **kwargs)
        result = integration.execute("logp", native, instance, *args, **kwargs)
        return result

    set_patch_attribute(Sampler, _PATCH_MARKER, original)
    set_patch_attribute(Sampler, "forward", wrapped)
    hook = "vllm.v1.sample.sampler.Sampler.forward"
    if strict_linear_logp and _npu_available():
        projection = integration.readback()["installed_hooks"].get("logp")
        if projection:
            hook = f"{projection},{hook}"
    integration.record_installed_hook("logp", hook)


def _patch_worker_sampler(
    integration: VllmIntegration,
    *,
    strict_linear_logp: bool,
) -> None:
    """Patch the CUDA worker sampler used by vLLM 0.27's V1 runner.

    vLLM has two sampler implementations: the graph-friendly
    ``vllm.v1.sample.Sampler`` and the CUDA worker sampler used by the
    production GPU runner. Qwen3 rollout on vLLM 0.27 uses the latter.
    """

    try:
        sampler_module = importlib.import_module("vllm.v1.worker.gpu.sample.sampler")
    except ImportError:
        return

    Sampler = sampler_module.Sampler
    if hasattr(Sampler, _PATCH_MARKER):
        raise RuntimeError("vLLM GPU worker Sampler is already RL-Kernel patched")
    batch_class = getattr(sampler_module, "InputBatch", None)
    make_dummy = getattr(getattr(batch_class, "make_dummy", None), "__func__", None)
    if batch_class is not None and make_dummy is not None:

        @wraps(make_dummy)
        def make_profile_batch(cls: type[Any], *args: Any, **kwargs: Any) -> Any:
            batch = make_dummy(cls, *args, **kwargs)
            setattr(batch, _WORKER_SAMPLER_PROFILE_BATCH, True)
            return batch

        set_patch_attribute(batch_class, "make_dummy", classmethod(make_profile_batch))
    original = Sampler.__call__
    grouped = integration.plan.uses_group_routing
    operator = VllmLogpOperator(
        original,
        worker_sampler=True,
        strict_linear_logp=strict_linear_logp,
        deterministic_collectives=integration.plan.group_enabled(G5) if grouped else True,
        integration=integration if grouped else None,
    )
    integration.install_operator("logp", operator)

    def wrapped(instance: Any, *args: Any, **kwargs: Any) -> Any:

        def native(_sampler: Any, *call_args: Any, **call_kwargs: Any) -> Any:
            return original(instance, *call_args, **call_kwargs)

        input_batch = kwargs.get("input_batch")
        if input_batch is None and len(args) >= 2:
            input_batch = args[1]
        if _is_worker_sampler_profile_batch(input_batch):
            return _run_sampler_profile(integration, original, instance, *args, **kwargs)
        if grouped:
            return operator(instance, *args, **kwargs)
        result = integration.execute("logp", native, instance, *args, **kwargs)
        return result

    set_patch_attribute(Sampler, _PATCH_MARKER, original)
    set_patch_attribute(Sampler, "__call__", wrapped)
    integration.record_installed_hook("logp", "vllm.v1.worker.gpu.sample.sampler.Sampler.__call__")


def _run_sampler_profile(
    integration: VllmIntegration, original: Any, *args: Any, **kwargs: Any
) -> Any:
    try:
        result = original(*args, **kwargs)
        if not torch._dynamo.is_compiling():
            integration.record_profile_call("logp")
        return result
    finally:
        clear_rollout_linear_logp_context()


def _patch_tokens_api_top_logprobs() -> None:
    """Preserve token IDs on tokens-only API top-logprob entries."""

    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionLogProb

    try:
        from vllm.entrypoints.serve.disagg.serving import ServingTokens
    except ModuleNotFoundError as exc:
        if not exc.name or not "vllm.entrypoints.serve.disagg".startswith(exc.name):
            raise
        # The pinned vLLM 0.26 token-in/token-out endpoint already emits
        # token_id:<id> entries. Keep its historical native serializer;
        # rebuilding every returned entry here duplicates CPU work.
        return

    if hasattr(ServingTokens, _STRICT_TOKENS_LOGPROBS_PATCH_MARKER):
        return
    original = ServingTokens._create_tokens_logprobs

    def wrapped(
        instance: Any,
        token_ids: Any,
        top_logprobs: Any,
        num_output_top_logprobs: int | None = None,
    ) -> Any:
        result = original(
            instance,
            token_ids,
            top_logprobs,
            num_output_top_logprobs,
        )
        if num_output_top_logprobs is None:
            return result
        limit = max(int(num_output_top_logprobs), 1)
        for content, step in zip(result.content, top_logprobs, strict=True):
            if step is None:
                continue
            content.top_logprobs = [
                ChatCompletionLogProb(
                    token=f"token_id:{int(token_id)}",
                    logprob=max(float(logprob.logprob), -9999.0),
                )
                for index, (token_id, logprob) in enumerate(step.items())
                if index < limit
            ]
        return result

    set_patch_attribute(ServingTokens, _STRICT_TOKENS_LOGPROBS_PATCH_MARKER, original)
    set_patch_attribute(ServingTokens, "_create_tokens_logprobs", wrapped)


def _register_attention_backend(integration: VllmIntegration) -> None:
    plan = integration.plan
    attention_enabled = plan.uses_rl_kernel(G3, module="attention", target="rollout")
    if plan.uses_group_routing and not attention_enabled:
        return

    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

    if torch.version.hip is not None:
        from vllm.v1.attention.backends.rocm_aiter_fa import (
            AiterFlashAttentionBackend as PlatformAttentionBackend,
        )
        from vllm.v1.attention.backends.rocm_aiter_fa import (
            AiterFlashAttentionImpl as PlatformAttentionImpl,
        )
        from vllm.v1.attention.backends.rocm_aiter_fa import (
            AiterFlashAttentionMetadataBuilder as PlatformAttentionMetadataBuilder,
        )

        selected_backend = AttentionBackendEnum.ROCM_AITER_FA
    else:
        from vllm.v1.attention.backends.flash_attn import (
            FlashAttentionBackend as PlatformAttentionBackend,
        )
        from vllm.v1.attention.backends.flash_attn import (
            FlashAttentionImpl as PlatformAttentionImpl,
        )
        from vllm.v1.attention.backends.flash_attn import (
            FlashAttentionMetadataBuilder as PlatformAttentionMetadataBuilder,
        )

        selected_backend = AttentionBackendEnum.FLASH_ATTN

    operator: VllmAttentionOperator | None = None
    if attention_enabled:
        operator = VllmAttentionOperator(
            projection_collective_backend=_o_proj_collective_backend,
            projection_stats=strict_attention_projection_counts,
        )
        integration.install_operator("attention", operator)

    class RlKernelAttentionImpl(PlatformAttentionImpl):
        supports_pcp = operator is not None

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            if operator is not None:
                operator.bind_inference()
                from vllm.config import get_current_vllm_config

                config = get_current_vllm_config()
                requested_cp = int(
                    getattr(config.parallel_config, "prefill_context_parallel_size", 1)
                )
                if requested_cp > 1 and operator._pcp is None:
                    from vllm.distributed import get_dcp_group, get_pcp_group

                    pcp = get_pcp_group()
                    if pcp.world_size != requested_cp:
                        raise ValueError("strict PCP process group differs from configuration")
                    if get_dcp_group().world_size != 1:
                        raise ValueError("strict PCP currently requires decode CP=1")
                    from rl_engine.integrations.engines.rollout.vllm.parallel import (
                        PagedContextParallel,
                    )

                    operator._pcp = PagedContextParallel(
                        pcp,
                        config.parallel_config.cp_kv_cache_interleave_size,
                        deterministic_collectives=not plan.uses_group_routing
                        or plan.group_enabled(G5),
                    )
                    block = int(config.cache_config.block_size)
                    capacity = (
                        (config.model_config.max_model_len + pcp.world_size * block - 1)
                        // (pcp.world_size * block)
                    ) * block
                    requests = min(
                        config.scheduler_config.max_num_seqs,
                        int(
                            os.getenv(
                                "RL_KERNEL_VLLM_CUDAGRAPH_MAX_CAPTURE_SIZE",
                                str(config.scheduler_config.max_num_seqs),
                            )
                        ),
                    )
                    element_size = torch.empty((), dtype=config.model_config.dtype).element_size()
                    payload = (
                        2
                        * requests
                        * capacity
                        * int(self.num_kv_heads)
                        * int(self.head_size)
                        * element_size
                    )
                    operator._pcp.bind(payload)
            if torch.version.hip is not None and operator is not None:
                from vllm.config import get_current_vllm_config_or_none

                config = get_current_vllm_config_or_none()
                model_config = None if config is None else config.model_config
                dtype = None if model_config is None else model_config.dtype
                if dtype in (torch.float16, torch.bfloat16):
                    operator.warmup_rocm_decode(self, dtype=dtype)

        def _split_kv_cache(self, kv_cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            if torch.version.hip is not None and operator is not None:
                if (
                    kv_cache.ndim != 4
                    or kv_cache.size(2) != int(self.num_kv_heads)
                    or kv_cache.size(-1) != 2 * int(self.head_size)
                ):
                    raise RuntimeError(
                        "RL-Kernel ROCm KV cache must use [blocks, block, heads, 2 * head_size]"
                    )
                return kv_cache.split(int(self.head_size), dim=-1)
            return super()._split_kv_cache(kv_cache)

        def forward(self, *args: Any, **kwargs: Any) -> Any:
            active = get_active_integration("vllm")
            if active is not integration:
                raise RuntimeError("vLLM Attention executed without its installed integration")

            def native(_impl: Any, *call_args: Any, **call_kwargs: Any) -> Any:
                return PlatformAttentionImpl.forward(self, *call_args, **call_kwargs)

            attn_metadata = kwargs["attn_metadata"] if "attn_metadata" in kwargs else args[5]
            return integration.execute(
                "attention", native, self, *args, profile_only=attn_metadata is None, **kwargs
            )

    class RlKernelAttentionMetadataBuilder(PlatformAttentionMetadataBuilder):
        def build(
            self,
            common_prefix_len: int,
            common_attn_metadata: Any,
            fast_build: bool = False,
        ) -> Any:
            metadata = super().build(
                common_prefix_len,
                common_attn_metadata,
                fast_build=fast_build,
            )
            # The ROCm RL-Kernel adapter can reuse vLLM's exact CPU snapshot
            # for pure decode scheduling. Keep this private metadata on the
            # adapter-owned object; native vLLM code remains untouched.
            if torch.version.hip is not None:
                # attn_utils reconstructs CommonAttentionMetadata without the
                # deprecated private CPU cache. Its upper-bound snapshot is
                # exact for prefill, which is the only path consuming it here.
                host_lengths = getattr(common_attn_metadata, "seq_lens_cpu_upper_bound", None)
                if isinstance(host_lengths, torch.Tensor) and host_lengths.device.type == "cpu":
                    metadata._rlk_seq_lens_cpu = host_lengths
                starts = getattr(common_attn_metadata, "query_start_loc_cpu", None)
                if isinstance(starts, torch.Tensor) and starts.device.type == "cpu":
                    metadata._rlk_query_start_loc_cpu = starts
            return metadata

    class RlKernelAttentionBackend(PlatformAttentionBackend):
        @staticmethod
        def get_kv_cache_shape(
            num_blocks: int,
            block_size: int,
            num_kv_heads: int,
            head_size: int,
            cache_dtype_str: str = "auto",
        ) -> tuple[int, ...]:
            if torch.version.hip is not None and operator is not None:
                if block_size % 16 != 0:
                    raise ValueError("Block size must be a multiple of 16.")
                # Token-major pages let AITER mha_batch_prefill consume K/V
                # directly.  The inherited cache-update methods call the
                # adapter-owned _split_kv_cache above, so no vLLM source or
                # cache-update kernel needs to change.
                return (num_blocks, block_size, num_kv_heads, 2 * head_size)
            return PlatformAttentionBackend.get_kv_cache_shape(
                num_blocks,
                block_size,
                num_kv_heads,
                head_size,
                cache_dtype_str,
            )

        @staticmethod
        def get_impl_cls() -> type[Any]:
            return RlKernelAttentionImpl

        @staticmethod
        def get_builder_cls() -> type[Any]:
            return RlKernelAttentionMetadataBuilder

    RlKernelAttentionImpl.__module__ = __name__
    RlKernelAttentionImpl.__qualname__ = "RlKernelAttentionImpl"
    RlKernelAttentionMetadataBuilder.__module__ = __name__
    RlKernelAttentionMetadataBuilder.__qualname__ = "RlKernelAttentionMetadataBuilder"
    RlKernelAttentionBackend.__module__ = __name__
    RlKernelAttentionBackend.__qualname__ = "RlKernelAttentionBackend"
    for name, value in (
        ("_RLK_ATTENTION_IMPL", RlKernelAttentionImpl),
        ("_RLK_ATTENTION_BUILDER", RlKernelAttentionMetadataBuilder),
        ("_RLK_ATTENTION_BACKEND", RlKernelAttentionBackend),
        ("RlKernelAttentionImpl", RlKernelAttentionImpl),
        ("RlKernelAttentionMetadataBuilder", RlKernelAttentionMetadataBuilder),
        ("RlKernelAttentionBackend", RlKernelAttentionBackend),
    ):
        set_patch_item(globals(), name, value)
    # Override the platform-selected enum so vLLM keeps its native metadata and
    # cache update path while RL-Kernel owns the attention arithmetic call.
    rollback = current_patch_transaction()
    if rollback is not None:
        if selected_backend.is_overridden():
            rollback.callback(register_backend, selected_backend, selected_backend.get_path())
        else:
            rollback.callback(selected_backend.clear_override)
    register_backend(
        selected_backend,
        f"{__name__}.RlKernelAttentionBackend",
    )
    integration.record_installed_hook("attention", f"{__name__}.RlKernelAttentionBackend")


def _patch_ffn_dummy_run(worker: Any) -> None:
    runner = getattr(worker, "model_runner", None)
    if runner is None:
        return
    original = getattr(runner, "_dummy_run", None)
    if original is None or hasattr(original, _PATCH_MARKER):
        return

    @wraps(original)
    def run_dummy(*args: Any, **kwargs: Any) -> Any:
        global _VLLM_DUMMY_RUN_ACTIVE
        # FULL CUDA graph warmup and capture can carry attention metadata.
        previous = _VLLM_DUMMY_RUN_ACTIVE
        _VLLM_DUMMY_RUN_ACTIVE = True
        try:
            return original(*args, **kwargs)
        finally:
            _VLLM_DUMMY_RUN_ACTIVE = previous

    setattr(run_dummy, _PATCH_MARKER, original)
    runner._dummy_run = run_dummy


def _patch_worker_readback() -> None:
    from vllm.v1.worker.gpu_worker import Worker

    original = Worker.load_model
    if getattr(original, _WORKER_READBACK_PATCH_MARKER, False):
        return

    @wraps(original)
    def load_model(worker: Any, *args: Any, **kwargs: Any) -> Any:
        integration = get_active_integration("vllm")
        if integration is not None:
            integration.activate_persistence()
            _patch_ffn_dummy_run(worker)
        return original(worker, *args, **kwargs)

    setattr(load_model, _WORKER_READBACK_PATCH_MARKER, True)
    set_patch_attribute(Worker, "load_model", load_model)


def install_vllm_integration(plan: IntegrationPlan) -> VllmIntegration:
    """Install vLLM paged Attention, Qwen dense FFN and sampler Logp routes."""

    npu = _npu_available()
    with _INSTALL_LOCK, patch_transaction() as rollback:
        existing = get_active_integration("vllm")
        if existing is not None:
            if not isinstance(existing, VllmIntegration):
                raise RuntimeError("active vLLM integration has an unexpected type")
            if existing.plan != plan:
                raise RuntimeError("vLLM integration is already installed with another plan")
            return existing
        if npu and plan.uses_group_routing:
            raise RuntimeError("per-group RL-Kernel routing is not supported on Ascend")
        _STRICT_PROJECTION_STATS.reset()
        # vLLM-Ascend runs its own worker class, so the Worker.load_model hook that
        # activates deferred persistence never fires there.
        integration = VllmIntegration(plan, rl_kernel_operators={}, defer_persist=not npu)
        rollback.callback(integration.disarm)
        if npu:
            _install_ascend_patches(integration, rollback)
        else:
            _install_vllm_patches(integration)
            _allow_vllm_parameters_on_eager_fast_path()
        set_active_integration("vllm", integration)
        rollback.callback(clear_active_integration, "vllm", expected=integration)
        return integration


def _install_ascend_patches(integration: VllmIntegration, rollback: ExitStack) -> None:
    plan = integration.plan
    attention_r = plan.implementation_for("attention", "rollout") is Implementation.RL_KERNEL
    ffn_r = plan.implementation_for("ffn", "rollout") is Implementation.RL_KERNEL
    if attention_r:
        from .ascend_attention import install_ascend_attention
        from .ascend_qk import install_ascend_qk

        rollback.callback(install_ascend_attention(integration))
        rollback.callback(install_ascend_qk(integration))
        if ffn_r:
            from .ascend_block_norm import install_ascend_block_norm

            rollback.callback(install_ascend_block_norm(integration))
    if plan.implementation_for("logp", "rollout") is Implementation.RL_KERNEL:
        from rl_engine.backends.ascend.gemm.det_gemm import DetGemmAscendOp

        gemm = DetGemmAscendOp()
        _patch_qwen_lm_head_padding()
        _patch_strict_lm_head_linear(det_gemm=gemm)
        _patch_qwen_compute_logits(integration)
        _patch_sampler(integration, strict_linear_logp=True)
    if ffn_r:
        _patch_qwen_ffn(integration)


def _install_vllm_patches(integration: VllmIntegration) -> None:
    plan = integration.plan
    _patch_rollout_compile_factors(plan)
    # vLLM imports this legacy rotary path even when every operator is routed
    # to production. FA4-only installations need the bundled compatibility
    # namespace before any attention backend is imported.
    if torch.version.hip is None:
        _install_flash_attn_ops_compatibility()
    grouped = plan.uses_group_routing
    strict_linear_logp = plan.uses_rl_kernel(G4, module="logp", target="rollout")
    strict_attention = plan.uses_rl_kernel(G3, module="attention", target="rollout")
    use_norm = plan.group_enabled(G1) if grouped else strict_attention
    use_projections = plan.group_enabled(G2) if grouped else strict_attention
    collectives = plan.group_enabled(G5) if grouped else True
    if torch.version.hip is None:
        from rl_engine.integrations.engines.rollout.vllm.memory import (
            patch_weight_pool,
            prepare_worker_ipc,
        )

        prepare_ipc = (
            collectives
            if grouped
            else any(
                plan.implementation_for(module, "rollout") is Implementation.RL_KERNEL
                for module in ("attention", "ffn", "logp")
            )
        )
        patch_weight_pool(prepare=prepare_worker_ipc if prepare_ipc else None)
    if use_norm or use_projections:
        if grouped:
            _patch_qwen3_strict_model(
                integration=integration,
                use_strict_norm=use_norm,
                use_strict_projections=use_projections,
                deterministic_collectives=collectives,
            )
        else:
            _patch_qwen3_strict_model()
        _patch_rocm_weight_cache_refresh()
    elif grouped:
        # Attention-only and logp-only plans do not install the model wrappers.
        _patch_graph_replay(integration)
    _patch_qwen3_layer_alignment_diagnostics()
    if strict_linear_logp:
        if torch.version.hip is not None:
            _patch_rocm_top_p_scan(integration)
        else:
            from rl_engine.integrations.engines.rollout.vllm.sampling_support import install_capture

            install_capture()
        _patch_tokens_api_top_logprobs()
        _patch_qwen_lm_head_padding()
        if grouped:
            _patch_strict_lm_head_linear(integration=integration)
            if collectives:
                integration.record_group_hook(
                    G5, "logp_collective", "vllm.Sampler.vocab_collective"
                )
        else:
            _patch_strict_lm_head_linear()
        _patch_qwen_compute_logits(integration)

    # Patch every boundary so P/R cases also produce production readback. The
    # integration object chooses native versus RL-Kernel per module.
    _register_attention_backend(integration)
    _patch_qwen_ffn(integration)
    if strict_linear_logp or not grouped:
        if torch.version.hip is not None:
            # Current ROCm deployments use vLLM's V2 runner and its worker sampler.
            _patch_worker_sampler(integration, strict_linear_logp=strict_linear_logp)
        else:
            _patch_sampler(integration, strict_linear_logp=strict_linear_logp)
    if strict_linear_logp and not grouped:
        sampler_hook = (
            "vllm.v1.worker.gpu.sample.sampler.Sampler.__call__"
            if torch.version.hip is not None
            else "vllm.v1.sample.sampler.Sampler.forward"
        )
        integration.record_installed_hook(
            "logp",
            f"vllm.model_executor.models.qwen3.Qwen3ForCausalLM.compute_logits,{sampler_hook}",
        )
    _patch_worker_readback()


def register_vllm_plugin() -> None:
    """vLLM general-plugin entry point; inactive unless Vime exported a plan or one of
    these flags is set.

    ``RL_KERNEL_VLLM_STRICT_MOE=1`` installs the strict Qwen3-MoE layer (``moe.py``) on its
    own; it is not part of the attention/FFN/logp integration plan yet.
    ``RL_KERNEL_DSV4_ROLLOUT=1`` / ``RL_KERNEL_DSV41_ROLLOUT=1`` register the DeepSeek-V4 /
    V4.1 rollout model.
    """

    if os.getenv("RL_KERNEL_VLLM_STRICT_MOE", "").strip() in {"1", "true", "True"}:
        from rl_engine.integrations.engines.rollout.vllm.moe import patch_qwen3_moe_strict

        patch_qwen3_moe_strict()
    if os.getenv("RL_KERNEL_DSV4_ROLLOUT", "").strip() in {"1", "true", "True"}:
        from rl_engine.integrations.dsv4.vllm_model import register

        register()
    if os.getenv("RL_KERNEL_DSV41_ROLLOUT", "").strip() in {"1", "true", "True"}:
        from rl_engine.integrations.dsv41.vllm_model import register as register_v41

        register_v41()
    if os.getenv("RL_KERNEL_VLLM_INTEGRATION", "").strip() not in {"1", "true", "True"}:
        return
    install_vllm_integration(plan_from_environment())


__all__ = [
    "configure_vllm_environment",
    "install_vllm_integration",
    "plan_from_environment",
    "register_vllm_plugin",
]
