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
import math
import sys
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass
from types import MethodType
from typing import Any

import torch

from rl_engine.integrations.common.linear_logp import (
    clear_rollout_linear_logp_context,
    publish_rollout_linear_logp_context,
)
from rl_engine.integrations.common.operators import _require_ffn_accelerator, _weight
from rl_engine.integrations.common.state import get_active_integration
from rl_engine.integrations.engines.rollout.vllm.adapter import (
    BestEffortUndoStack,
    VllmIntegration,
    _attach_cleanup_errors,
    patch_class_attr_transactional,
)
from rl_engine.ops.rope.rope import build_rope_cos_sin, resolve_rotary_dim
from rl_engine.reference.moe_numerical._tree import adjacent_tree
from rl_engine.reference.norm.rms_norm import shape_invariant_rstd
from rl_engine.runtime.plan import Implementation

ASCEND_MOE_BACKEND_ID = "rlkernel.ascend.qwen3_moe.deterministic.v1"
_ACL_FORMAT_ND = 2
_MOE_SUPPORTED_HEAD_DIMS = (128, 256)
_MOE_PATCH_MARKER = "__rl_kernel_original_vllm_moe_forward__"
_MOE_INIT_PATCH_MARKER = "__rl_kernel_original_vllm_moe_init__"
_MOE_PROCESS_WEIGHTS_PATCH_MARKER = "__rl_kernel_original_vllm_moe_process_weights__"
_MOE_LOGITS_PATCH_MARKER = "__rl_kernel_original_vllm_moe_compute_logits__"
_MOE_ATTN_PATCH_MARKER = "__rl_kernel_original_vllm_moe_attn_init__"
_MOE_ASCEND_ATTN_PATCH_MARKER = "__rl_kernel_original_vllm_moe_ascend_attn_init__"
_MOE_ASCEND_QK_PATCH_MARKER = "__rl_kernel_original_vllm_moe_ascend_qk_init__"
_MOE_MODEL_FWD_PATCH_MARKER = "__rl_kernel_original_vllm_moe_model_forward__"
_MOE_GDN_GUARD_INIT_MARKER = "__rl_kernel_original_vllm_moe_gdn_guard_init__"
_MOE_GDN_GUARD_FWD_MARKER = "__rl_kernel_original_vllm_moe_gdn_guard_forward__"
_MOE_ASCEND_ATTN_BOUND_ATTR = "_rl_kernel_ascend_attention_bound"
_MOE_ASCEND_QK_BOUND_ATTR = "_rl_kernel_ascend_qk_bound"
_MOE_ASCEND_BLOCK_NORM_BOUND_ATTR = "_rl_kernel_ascend_block_norm_bound"
_MOE_LAYER_BINDING_ATTR = "_rl_kernel_moe_layer_binding"
_MOE_GDN_BOUND_ATTR = "_rl_kernel_gdn_bound"
_MOE_WEIGHT_CACHE_ATTR = "_rl_kernel_moe_weight_cache"
_IN_MOE_COMPUTE_LOGITS: ContextVar[bool] = ContextVar(
    "_rl_kernel_in_moe_compute_logits", default=False
)
_IN_MOE_FFN_INSTANCE_ID: ContextVar[int | None] = ContextVar(
    "_rl_kernel_in_moe_ffn_instance_id", default=None
)
# Shared with vllm/runtime.py so marked MoE attention and LM-head projections
# always hit strict GEMM and share tied-weight guards.
STRICT_PROJECTION_MARKER = "__rl_kernel_strict_attention_projection__"
STRICT_LM_HEAD_TIED_MARKER = "_rl_kernel_lm_head_tied_weight"

_MOE_QUANT_METHOD_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("vllm_ascend.ops.fused_moe.routed_experts", "AscendUnquantizedFusedMoEMethod"),
    ("vllm_ascend.ops.fused_moe.fused_moe", "AscendUnquantizedFusedMoEMethod"),
    ("vllm_ascend.ops.fused_moe", "AscendUnquantizedFusedMoEMethod"),
    ("vllm_ascend.quantization.methods.unquantized", "AscendUnquantizedFusedMoEMethod"),
)

# Candidate vLLM model modules for Qwen3 / Qwen3.5 / Qwen3.6 MoE variants
# (including real vLLM 0.18.0 qwen3_5.py class names).
_MOE_BLOCK_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("vllm.model_executor.models.qwen3_moe", "Qwen3MoeSparseMoeBlock"),
    ("vllm.model_executor.models.qwen3_next", "Qwen3NextSparseMoeBlock"),
    ("vllm.model_executor.models.qwen3_5", "Qwen3_5SparseMoeBlock"),
    ("vllm.model_executor.models.qwen3_5", "Qwen3_5MoeSparseMoeBlock"),
    ("vllm.model_executor.models.qwen3_5_moe", "Qwen3_5MoeSparseMoeBlock"),
    ("vllm.model_executor.models.qwen3_6_moe", "Qwen3_6MoeSparseMoeBlock"),
)

_MOE_CAUSAL_LM_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("vllm.model_executor.models.qwen3_moe", "Qwen3MoeForCausalLM"),
    ("vllm.model_executor.models.qwen3_next", "Qwen3NextForCausalLM"),
    ("vllm.model_executor.models.qwen3_5", "Qwen3_5ForCausalLM"),
    ("vllm.model_executor.models.qwen3_5", "Qwen3_5MoeForCausalLM"),
    ("vllm.model_executor.models.qwen3_5", "Qwen3_5MoeForConditionalGeneration"),
    ("vllm.model_executor.models.qwen3_5_moe", "Qwen3_5MoeForCausalLM"),
    ("vllm.model_executor.models.qwen3_5_moe", "Qwen3_5MoeForConditionalGeneration"),
    ("vllm.model_executor.models.qwen3_6_moe", "Qwen3_6MoeForCausalLM"),
)

_MOE_ATTENTION_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("vllm.model_executor.models.qwen3_moe", "Qwen3MoeAttention"),
    ("vllm.model_executor.models.qwen3_next", "Qwen3NextAttention"),
    ("vllm.model_executor.models.qwen3_5", "Qwen3_5Attention"),
    ("vllm.model_executor.models.qwen3_5", "Qwen3_5MoeAttention"),
    ("vllm.model_executor.models.qwen3_5_moe", "Qwen3_5MoeAttention"),
    ("vllm.model_executor.models.qwen3_6_moe", "Qwen3_6MoeAttention"),
)

_MOE_MODEL_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("vllm.model_executor.models.qwen3_moe", "Qwen3MoeModel"),
    ("vllm.model_executor.models.qwen3_next", "Qwen3NextModel"),
    ("vllm.model_executor.models.qwen3_5", "Qwen3_5Model"),
    ("vllm.model_executor.models.qwen3_5", "Qwen3_5MoeModel"),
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


def _parent_package_stubbed(module_name: str) -> bool:
    """Return True when a parent package in sys.modules was replaced by a non-package stub."""

    parts = module_name.split(".")
    for idx in range(1, len(parts)):
        parent_name = ".".join(parts[:idx])
        if parent_name not in sys.modules:
            continue
        parent = sys.modules[parent_name]
        if parent is None:
            return True
        if not hasattr(parent, "__path__"):
            child_name = parts[idx]
            child_full = ".".join(parts[: idx + 1])
            cached_child = sys.modules.get(child_full)
            if cached_child is None or getattr(parent, child_name, None) is not cached_child:
                return True
    return False


def _discover_classes(candidates: Iterable[tuple[str, str]]) -> tuple[type[Any], ...]:
    resolved: list[type[Any]] = []
    seen: set[type[Any]] = set()
    for module_name, class_name in candidates:
        if _parent_package_stubbed(module_name):
            continue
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


def discover_qwen_moe_quant_method_classes() -> tuple[type[Any], ...]:
    """Return installed vLLM-Ascend unquantized FusedMoE method classes."""

    return _discover_classes(_MOE_QUANT_METHOD_CANDIDATES)


@contextmanager
def _moe_patch_transaction(label: str) -> Iterator[BestEffortUndoStack]:
    """Ensure multi-class/multi-method MoE patch helpers roll back atomically."""

    from . import runtime as vllm_runtime

    outer = vllm_runtime._install_undo.get()
    with BestEffortUndoStack(label=label) as tx:
        yield tx
        if outer is not None:
            tx.transfer_to(outer)
        else:
            tx.pop_all()


def _patch_moe_class_attr(cls: Any, name: str, value: Any) -> None:
    """Delegate class attribute patching to runtime._patch_class_attr for undo parity."""

    from . import runtime as vllm_runtime

    vllm_runtime._patch_class_attr(cls, name, value)


def _patch_moe_class_method(
    cls: Any,
    attr: str,
    wrapped: Any,
    marker: str,
    original: Any,
) -> None:
    """Delegate transactional wrapper-then-marker patching to runtime._patch_class_method."""

    from . import runtime as vllm_runtime

    vllm_runtime._patch_class_method(cls, attr, wrapped, marker, original)


_UNSET_FORWARD_CONTEXT_MESSAGES: frozenset[str] = frozenset(
    {
        "forward context is not set",
        (
            "forward context is not set. "
            "please use `set_forward_context` to set the forward context"
        ),
        (
            "forward context is not set. "
            "please use set_forward_context to set the forward context"
        ),
    }
)


def _is_unset_forward_context_assertion(exc: AssertionError) -> bool:
    normalized = " ".join(str(exc).strip().rstrip(".").lower().split())
    return normalized in _UNSET_FORWARD_CONTEXT_MESSAGES


def _has_contiguous_tokens(parts: list[str], tokens: list[str]) -> bool:
    n = len(tokens)
    if n == 0 or n > len(parts):
        return False
    return any(parts[idx : idx + n] == tokens for idx in range(len(parts) - n + 1))


def _record_hook_entries(
    integration: VllmIntegration,
    slot: str,
    hooks: Iterable[str],
    *,
    undo: BestEffortUndoStack | None = None,
) -> None:
    normalized = slot.strip().lower()
    lock = getattr(integration, "_lock", None)
    raw_hooks = getattr(integration, "_installed_hooks", None)
    if lock is not None and isinstance(raw_hooks, dict):
        with lock:
            had_prev = normalized in raw_hooks
            existing_hook = raw_hooks.get(normalized, "")
    else:
        existing_hook = integration.readback()["installed_hooks"].get(normalized, "")
        had_prev = bool(existing_hook)
    parts = [p for p in existing_hook.split(",") if p]
    changed = False
    for hook in hooks:
        tokens = [p for p in hook.split(",") if p]
        if not tokens or _has_contiguous_tokens(parts, tokens):
            continue
        parts.extend(tokens)
        changed = True
    if not changed or not parts:
        return
    new_hook = ",".join(parts)
    if undo is not None and lock is not None and isinstance(raw_hooks, dict):

        def _restore_hook(
            _integration: VllmIntegration = integration,
            _slot: str = normalized,
            _installed: str = new_hook,
            _had_prev: bool = had_prev,
            _prev_val: str = existing_hook,
        ) -> None:
            with _integration._lock:
                if _integration._installed_hooks.get(_slot) != _installed:
                    return
                if _had_prev:
                    _integration._installed_hooks[_slot] = _prev_val
                else:
                    _integration._installed_hooks.pop(_slot, None)

        undo.callback(_restore_hook)
    integration.record_installed_hook(slot, new_hook)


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
    return gate, up


def _resolve_torch_npu(tensor: torch.Tensor) -> Any | None:
    torch_npu = sys.modules.get("torch_npu")
    if torch_npu is None and tensor.device.type == "npu":
        try:
            torch_npu = importlib.import_module("torch_npu")
        except ImportError:
            return None
    return torch_npu


def _query_npu_format(tensor: torch.Tensor, name: str) -> int | str | None:
    """Query NPU storage format, failing closed if an NPU tensor is unqueryable."""

    if bool(getattr(tensor, "_is_fractal_nz", False)):
        return "FRACTAL_NZ"
    explicit = getattr(tensor, "_npu_format", None)
    if explicit is not None:
        return explicit

    is_npu = tensor.device.type == "npu"
    torch_npu = _resolve_torch_npu(tensor)
    test_hook = bool(getattr(torch_npu, "_rl_kernel_test_hook", False))
    if not is_npu and not test_hook:
        return None

    get_fmt = getattr(torch_npu, "get_npu_format", None)
    if not callable(get_fmt):
        raise RuntimeError(
            f"strict Ascend MoE cannot verify canonical ND weight format for {name}: "
            "torch_npu.get_npu_format is unavailable"
        )
    try:
        fmt = get_fmt(tensor)
    except Exception as exc:
        raise RuntimeError(
            f"strict Ascend MoE failed to query NPU weight format for {name}: {exc}"
        ) from exc
    if isinstance(fmt, bool) or not isinstance(fmt, int):
        raise RuntimeError(
            f"strict Ascend MoE received invalid NPU format {fmt!r} for {name}; "
            f"expected integer ACL_FORMAT_ND ({_ACL_FORMAT_ND})"
        )
    return int(fmt)


def _is_verified_nd_format(fmt: int | str | None) -> bool:
    return fmt in (_ACL_FORMAT_ND, "ND", "ACL_FORMAT_ND")


def _require_nd_npu_format(tensor: torch.Tensor, name: str) -> None:
    """Fail closed unless ``tensor`` is verified canonical ND (or non-NPU CPU test)."""

    fmt = _query_npu_format(tensor, name)
    if fmt is None:
        return
    if _is_verified_nd_format(fmt):
        return
    raise RuntimeError(
        f"strict Ascend MoE requires canonical ND weight format for {name}, "
        f"got NPU format {fmt!r} (FRACTAL_NZ / non-ND weights are unsupported)"
    )


def _reject_megamoe_weight_lists(container: Any, *, context: str) -> None:
    """Fail closed when vllm-ascend megamoe / FUSED_MC2 unbound weights into *_weight_list."""

    has_w13 = isinstance(getattr(container, "w13_weight", None), torch.Tensor)
    has_w2 = isinstance(getattr(container, "w2_weight", None), torch.Tensor)
    if has_w13 and has_w2:
        return
    present_lists = [
        attr
        for attr in ("w13_weight_list", "w2_weight_list")
        if getattr(container, attr, None) is not None
    ]
    if present_lists:
        attrs = "/".join(present_lists)
        raise RuntimeError(
            f"strict Ascend MoE rollout ({context}) does not support vllm-ascend megamoe "
            f"{attrs} unbound expert weights (w13_weight/w2_weight removed); "
            "enable_fused_mc2=False / non-megamoe configuration is required"
        )


def _ensure_moe_layer_nd_after_loading(layer: Any, method: Any = None) -> None:
    """Convert any FRACTAL_NZ MoE weights back to verified ACL_FORMAT_ND right after load."""

    weight_attrs = ("w13_weight", "w2_weight", "gate_up_proj", "down_proj")
    try:
        _reject_megamoe_weight_lists(layer, context="weight loading")
        for attr in weight_attrs:
            tensor = getattr(layer, attr, None)
            if not isinstance(tensor, torch.Tensor):
                continue
            fmt = _query_npu_format(tensor, f"layer.{attr}")
            if fmt is not None and not _is_verified_nd_format(fmt):
                torch_npu = _resolve_torch_npu(tensor)
                format_cast = getattr(torch_npu, "npu_format_cast", None)
                if not callable(format_cast):
                    raise RuntimeError(
                        f"strict Ascend MoE cannot convert {attr} from non-ND format {fmt!r} "
                        "to ACL_FORMAT_ND: torch_npu.npu_format_cast is unavailable"
                    )
                is_param = isinstance(tensor, torch.nn.Parameter)
                raw_data = tensor.data if is_param else tensor
                try:
                    casted = format_cast(raw_data, _ACL_FORMAT_ND)
                except Exception as exc:
                    raise RuntimeError(
                        f"strict Ascend MoE failed to cast {attr} from format {fmt!r} to "
                        f"ACL_FORMAT_ND: {exc}"
                    ) from exc
                if not isinstance(casted, torch.Tensor):
                    raise RuntimeError(
                        f"torch_npu.npu_format_cast returned non-tensor {type(casted).__name__} "
                        f"for {attr}"
                    )
                nd_tensor = casted.contiguous()
                for stale_attr in ("_is_fractal_nz", "_npu_format"):
                    if hasattr(nd_tensor, stale_attr):
                        try:
                            delattr(nd_tensor, stale_attr)
                        except (AttributeError, TypeError):
                            pass
                if is_param:
                    updated: torch.Tensor = torch.nn.Parameter(
                        nd_tensor, requires_grad=tensor.requires_grad
                    )
                else:
                    updated = nd_tensor
                setattr(layer, attr, updated)
                tensor = updated
            _require_nd_npu_format(tensor, f"layer.{attr}")

        for target in (layer, method):
            if target is None:
                continue
            for flag in ("is_nz_format", "enable_nz", "use_nz"):
                if bool(getattr(target, flag, False)):
                    try:
                        setattr(target, flag, False)
                    except (AttributeError, TypeError):
                        pass
    finally:
        # Always evict both inner experts layer and any outer MoE block caches
        # immediately so stale outer-block entries never survive weight loading.
        invalidate_qwen_moe_weight_cache(layer)


def patch_qwen_moe_weight_loading(
    *,
    quant_method_classes: Iterable[type[Any]] | None = None,
) -> tuple[str, ...]:
    """Wrap vLLM-Ascend FusedMoE ``process_weights_after_loading`` to enforce ND weights.

    Hooks ``AscendUnquantizedFusedMoEMethod.process_weights_after_loading`` (via
    ``runtime._patch_class_attr`` for clean ``_install_undo`` rollback) so even
    under ``VLLM_ASCEND_ENABLE_NZ=2`` or ``FUSED_MC2`` MoE weights are converted
    back to verified ``ACL_FORMAT_ND`` immediately at load time.
    """

    resolved = tuple(
        dict.fromkeys(
            discover_qwen_moe_quant_method_classes()
            if quant_method_classes is None
            else quant_method_classes
        )
    )
    if not resolved:
        return ()

    installed: list[str] = []
    with _moe_patch_transaction("Qwen MoE weight-loading rollback") as tx:
        for cls in resolved:
            if _MOE_PROCESS_WEIGHTS_PATCH_MARKER in vars(cls) or getattr(
                vars(cls).get("process_weights_after_loading"), "_rlk_moe_process_weights", False
            ):
                continue
            previous = getattr(cls, "process_weights_after_loading", None)
            if not callable(previous):
                continue
            if "process_weights_after_loading" not in vars(cls) and getattr(
                previous, "_rlk_moe_process_weights", False
            ):
                continue

            def wrapped(
                method: Any,
                *args: Any,
                _previous: Callable[..., Any] = previous,
                **kwargs: Any,
            ) -> Any:
                layer = args[0] if args else kwargs.get("layer")
                try:
                    result = _previous(method, *args, **kwargs)
                    if layer is not None:
                        _ensure_moe_layer_nd_after_loading(layer, method)
                    return result
                finally:
                    if layer is not None:
                        invalidate_qwen_moe_weight_cache(layer)

            wrapped._rlk_moe_process_weights = True  # type: ignore[attr-defined]
            patch_class_attr_transactional(
                tx,
                cls,
                "process_weights_after_loading",
                wrapped,
                marker=_MOE_PROCESS_WEIGHTS_PATCH_MARKER,
                marker_value=previous,
            )
            installed.append(f"{cls.__module__}.{cls.__name__}.process_weights_after_loading")
    return tuple(installed)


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


def _tensor_view_signature(tensor: torch.Tensor) -> tuple[Any, ...]:
    """Identify raw tensor storage/geometry without relying on ``_version``.

    All extracted weights are zero-copy views over the raw source tensors, so
    in-place ``param.data.add_()`` / ``.copy_()`` under ``inference_mode()``
    propagates through the views automatically, while storage reassignment
    (``param.data = new_t``), attribute swaps, or shape/stride/dtype changes
    invalidate the cached view descriptor via ``data_ptr`` + ``weakref``.
    """

    return (
        int(tensor.data_ptr()),
        int(tensor.storage_offset()),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        str(tensor.device),
    )


def _build_weight_cache_key(
    meta: tuple[Any, ...],
    raw_tensors: tuple[torch.Tensor, ...],
) -> tuple[Any, ...]:
    return (meta, tuple(_tensor_view_signature(tensor) for tensor in raw_tensors))


_MOE_OUTER_REFS: dict[int, Any] = {}
_MOE_OUTER_TO_EXPERTS: dict[int, int] = {}
_MOE_EXPERTS_TO_OUTERS: dict[int, set[int]] = {}
_MOE_EXPERTS_REFS: dict[int, Any] = {}


def _resolve_cache_ref(ref: Any) -> Any:
    return ref() if isinstance(ref, weakref.ReferenceType) else ref


def _make_readonly_ref(obj: Any) -> Any:
    try:
        return weakref.ref(obj)
    except TypeError:
        return obj


def _clear_cache_attr(obj: Any) -> None:
    if obj is not None and hasattr(obj, _MOE_WEIGHT_CACHE_ATTR):
        try:
            delattr(obj, _MOE_WEIGHT_CACHE_ATTR)
        except (AttributeError, TypeError):
            pass


def _evict_outer_cache_id(outer_id: int) -> None:
    ref = _MOE_OUTER_REFS.pop(outer_id, None)
    outer_obj = _resolve_cache_ref(ref)
    _clear_cache_attr(outer_obj)
    experts_id = _MOE_OUTER_TO_EXPERTS.pop(outer_id, None)
    if experts_id is not None:
        linked_outers = _MOE_EXPERTS_TO_OUTERS.get(experts_id)
        if linked_outers is not None:
            linked_outers.discard(outer_id)
            if not linked_outers:
                _MOE_EXPERTS_TO_OUTERS.pop(experts_id, None)
                exp_ref = _MOE_EXPERTS_REFS.pop(experts_id, None)
                _clear_cache_attr(_resolve_cache_ref(exp_ref))


def _evict_experts_cache_id(experts_id: int) -> None:
    outer_ids = tuple(_MOE_EXPERTS_TO_OUTERS.pop(experts_id, ()))
    exp_ref = _MOE_EXPERTS_REFS.pop(experts_id, None)
    exp_obj = _resolve_cache_ref(exp_ref)
    _clear_cache_attr(exp_obj)
    for outer_id in outer_ids:
        _evict_outer_cache_id(outer_id)


def _make_cache_ref(obj: Any, on_gc: Callable[[int], None]) -> Any:
    obj_id = id(obj)
    try:
        return weakref.ref(obj, lambda _ref, _id=obj_id: on_gc(_id))
    except TypeError:
        return obj


def invalidate_qwen_moe_weight_cache(module: Any | None = None) -> None:
    """Clear cached zero-copy MoE weight views across outer-block and inner-experts links.

    - ``module is None``: clears ALL cached outer MoE blocks and reverse links.
    - ``module`` is an inner ``experts`` layer: immediately evicts every outer
      MoE block referencing ``module`` (both registered and live ``outer.experts``
      swaps) as well as ``module`` itself and any stale old experts link.
    - ``module`` is an outer MoE block: immediately evicts ``module`` and its
      linked ``experts`` entry.
    """

    if module is None:
        for outer_id in list(_MOE_OUTER_REFS.keys()):
            _evict_outer_cache_id(outer_id)
        for experts_id in list(_MOE_EXPERTS_REFS.keys()):
            _evict_experts_cache_id(experts_id)
        _MOE_OUTER_REFS.clear()
        _MOE_OUTER_TO_EXPERTS.clear()
        _MOE_EXPERTS_TO_OUTERS.clear()
        _MOE_EXPERTS_REFS.clear()
        return

    _clear_cache_attr(module)
    target_id = id(module)
    if target_id in _MOE_EXPERTS_TO_OUTERS or target_id in _MOE_EXPERTS_REFS:
        exp_obj = _resolve_cache_ref(_MOE_EXPERTS_REFS.get(target_id))
        if exp_obj is module or exp_obj is None:
            _evict_experts_cache_id(target_id)
    for outer_id, outer_ref in list(_MOE_OUTER_REFS.items()):
        outer_obj = _resolve_cache_ref(outer_ref)
        if outer_obj is None:
            _evict_outer_cache_id(outer_id)
            continue
        if getattr(outer_obj, "experts", None) is module:
            _evict_outer_cache_id(outer_id)
    if target_id in _MOE_OUTER_REFS or target_id in _MOE_OUTER_TO_EXPERTS:
        outer_obj = _resolve_cache_ref(_MOE_OUTER_REFS.get(target_id))
        if outer_obj is module or outer_obj is None:
            linked_experts_id = _MOE_OUTER_TO_EXPERTS.get(target_id)
            _evict_outer_cache_id(target_id)
            if linked_experts_id is not None:
                exp_obj = _resolve_cache_ref(_MOE_EXPERTS_REFS.get(linked_experts_id))
                _clear_cache_attr(exp_obj)
    inner_experts = getattr(module, "experts", None)
    if inner_experts is not None:
        _clear_cache_attr(inner_experts)


def _lookup_weight_cache(
    module: Any,
    experts: Any,
    cache_key: tuple[Any, ...],
    raw_tensors: tuple[torch.Tensor, ...],
) -> Qwen3MoeRolloutWeights | None:
    cached = getattr(module, _MOE_WEIGHT_CACHE_ATTR, None)
    if cached is None:
        return None
    if not isinstance(cached, tuple) or len(cached) != 4:
        invalidate_qwen_moe_weight_cache(module)
        return None
    cached_key, cached_refs, cached_experts_ref, cached_weights = cached
    recorded_experts = _resolve_cache_ref(cached_experts_ref)
    if recorded_experts is not experts:
        invalidate_qwen_moe_weight_cache(module)
        return None
    outer_id = id(module)
    if _resolve_cache_ref(_MOE_OUTER_REFS.get(outer_id)) is not module:
        invalidate_qwen_moe_weight_cache(module)
        return None
    if experts is not None:
        experts_id = id(experts)
        if (
            _MOE_OUTER_TO_EXPERTS.get(outer_id) != experts_id
            or _resolve_cache_ref(_MOE_EXPERTS_REFS.get(experts_id)) is not experts
            or outer_id not in _MOE_EXPERTS_TO_OUTERS.get(experts_id, ())
        ):
            invalidate_qwen_moe_weight_cache(module)
            return None
    if cached_key != cache_key or len(cached_refs) != len(raw_tensors):
        invalidate_qwen_moe_weight_cache(module)
        return None
    for ref, tensor in zip(cached_refs, raw_tensors, strict=True):
        if ref() is not tensor:
            invalidate_qwen_moe_weight_cache(module)
            return None
    return cached_weights


def _store_weight_cache(
    module: Any,
    experts: Any,
    cache_key: tuple[Any, ...],
    raw_tensors: tuple[torch.Tensor, ...],
    weights: Qwen3MoeRolloutWeights,
) -> None:
    outer_id = id(module)
    _evict_outer_cache_id(outer_id)
    try:
        refs = tuple(weakref.ref(tensor) for tensor in raw_tensors)
        experts_ref = _make_readonly_ref(experts) if experts is not None else None
        setattr(module, _MOE_WEIGHT_CACHE_ATTR, (cache_key, refs, experts_ref, weights))
    except (AttributeError, TypeError):
        return
    _MOE_OUTER_REFS[outer_id] = _make_cache_ref(module, _evict_outer_cache_id)
    if experts is not None:
        experts_id = id(experts)
        _MOE_OUTER_TO_EXPERTS[outer_id] = experts_id
        _MOE_EXPERTS_TO_OUTERS.setdefault(experts_id, set()).add(outer_id)
        if experts_id not in _MOE_EXPERTS_REFS:
            _MOE_EXPERTS_REFS[experts_id] = _make_cache_ref(experts, _evict_experts_cache_id)


def _resolve_fused_moe_w13_w2_layout(
    module: Any,
    experts: Any,
    w13: torch.Tensor,
    w2: torch.Tensor,
    *,
    num_experts: int,
    hidden_size: int,
) -> str:
    """Disambiguate canonical ``[E, 2I, H]/[E, H, I]`` vs transposed ``[E, H, 2I]/[E, I, H]``."""

    if w13.ndim != 3 or w2.ndim != 3:
        raise ValueError(
            f"FusedMoE weights must be 3-D, got w13={tuple(w13.shape)} w2={tuple(w2.shape)}"
        )
    if int(w13.size(0)) != num_experts or int(w2.size(0)) != num_experts:
        raise ValueError("FusedMoE expert count does not match router gate")

    is_canonical = (
        int(w13.size(2)) == hidden_size
        and int(w13.size(1)) % 2 == 0
        and int(w13.size(1)) > 0
        and int(w2.size(1)) == hidden_size
        and int(w2.size(2)) == int(w13.size(1)) // 2
    )
    is_transposed = (
        int(w13.size(1)) == hidden_size
        and int(w13.size(2)) % 2 == 0
        and int(w13.size(2)) > 0
        and int(w2.size(2)) == hidden_size
        and int(w2.size(1)) == int(w13.size(2)) // 2
    )

    explicit_layout = getattr(
        experts,
        "_rl_kernel_w13_layout",
        getattr(experts, "w13_weight_layout", None),
    )
    if explicit_layout is not None:
        norm_layout = str(explicit_layout).strip().lower()
        if norm_layout in {"canonical", "vllm_fused_moe", "e_2i_h"}:
            if not is_canonical:
                raise ValueError(
                    f"explicit canonical layout mismatches w13={tuple(w13.shape)} "
                    f"w2={tuple(w2.shape)} for hidden_size={hidden_size}"
                )
            is_transposed = False
        elif norm_layout in {
            "transposed",
            "ascend_transposed",
            "vllm_ascend_fused_moe_transposed",
            "e_h_2i",
        }:
            if not is_transposed:
                raise ValueError(
                    f"explicit transposed layout mismatches w13={tuple(w13.shape)} "
                    f"w2={tuple(w2.shape)} for hidden_size={hidden_size}"
                )
            is_canonical = False
        else:
            raise ValueError(f"unsupported explicit FusedMoE layout {explicit_layout!r}")

    expected_inter = (
        getattr(experts, "intermediate_size_per_partition", None)
        or getattr(experts, "moe_intermediate_size", None)
        or getattr(module, "moe_intermediate_size", None)
        or getattr(module, "intermediate_size", None)
    )
    if expected_inter is not None:
        inter_int = int(expected_inter)
        if is_canonical and int(w2.size(2)) != inter_int:
            is_canonical = False
        if is_transposed and int(w2.size(1)) != inter_int:
            is_transposed = False

    if is_canonical and is_transposed:
        raise ValueError(
            f"ambiguous FusedMoE w13/w2 orientation: w13={tuple(w13.shape)} "
            f"w2={tuple(w2.shape)} hidden_size={hidden_size}; specify "
            "experts._rl_kernel_w13_layout explicitly"
        )
    if is_canonical:
        return "vllm_fused_moe"
    if is_transposed:
        return "vllm_ascend_fused_moe_transposed"
    raise ValueError(
        f"FusedMoE hidden/intermediate dimensions do not match router gate "
        f"(hidden_size={hidden_size}, w13={tuple(w13.shape)}, w2={tuple(w2.shape)})"
    )


def extract_qwen3_moe_weights(module: Any) -> Qwen3MoeRolloutWeights:
    """Extract normalized zero-copy views for router, routed, and shared weights.

    Supports canonical vLLM ``FusedMoE`` (``[E, 2I, H]``/``[E, H, I]``),
    ``AscendUnquantizedFusedMoEMethod`` post-load transposed ``w13``/``w2``
    (``[E, H, 2I]``/``[E, I, H]``), PR #716 HF transposed tensors, and
    per-expert modules. All returned weight slices are zero-copy views backed
    by the source tensors so in-place ``param.data`` updates under
    ``torch.inference_mode()`` take effect immediately without upfront
    all-expert transpositions.
    """

    try:
        return _extract_qwen3_moe_weights_impl(module)
    except Exception:
        # Never leave a stale outer-block cache entry behind if validation or
        # extraction fails (e.g., bad weight shape or FRACTAL_NZ mutation).
        invalidate_qwen_moe_weight_cache(module)
        raise


def _extract_qwen3_moe_weights_impl(module: Any) -> Qwen3MoeRolloutWeights:

    gate_module = getattr(module, "gate", None)
    if gate_module is None:
        raise RuntimeError("strict Ascend MoE block is missing router gate module")
    raw_router_weight = _weight(gate_module, "gate")
    if raw_router_weight.ndim != 2:
        raise ValueError(
            f"MoE router weight must be 2-D [E, H], got {tuple(raw_router_weight.shape)}"
        )
    _require_nd_npu_format(raw_router_weight, "gate.weight")
    num_experts, hidden_size = int(raw_router_weight.size(0)), int(raw_router_weight.size(1))
    top_k, renormalize, scoring_func = _resolve_moe_config(module, num_experts)

    experts = getattr(module, "experts", None)
    if experts is None:
        raise RuntimeError("strict Ascend MoE block is missing experts container")
    if (
        bool(getattr(experts, "is_nz_format", False))
        or bool(getattr(experts, "enable_nz", False))
        or bool(getattr(getattr(experts, "quant_method", None), "use_nz", False))
    ):
        raise RuntimeError(
            "strict Ascend MoE requires canonical ND expert weights; "
            "FRACTAL_NZ / enable_nz weights are unsupported"
        )
    _reject_megamoe_weight_lists(experts, context="weight extraction")

    w13 = getattr(experts, "w13_weight", None)
    w2 = getattr(experts, "w2_weight", None)
    hf_gate_up = getattr(experts, "gate_up_proj", None)
    hf_down = getattr(experts, "down_proj", None)

    per_expert_raw: list[tuple[str, tuple[torch.Tensor, ...], torch.Tensor]] = []
    raw_tensors_list: list[torch.Tensor] = [raw_router_weight]

    if isinstance(w13, torch.Tensor) and isinstance(w2, torch.Tensor):
        _require_nd_npu_format(w13, "experts.w13_weight")
        _require_nd_npu_format(w2, "experts.w2_weight")
        layout = _resolve_fused_moe_w13_w2_layout(
            module,
            experts,
            w13,
            w2,
            num_experts=num_experts,
            hidden_size=hidden_size,
        )
        raw_tensors_list.extend((w13, w2))
    elif isinstance(hf_gate_up, torch.Tensor) and isinstance(hf_down, torch.Tensor):
        # PR #716 / HF Qwen3.6 layout:
        # gate_up_proj [E, H, 2*I], down_proj [E, I, H]
        _require_nd_npu_format(hf_gate_up, "experts.gate_up_proj")
        _require_nd_npu_format(hf_down, "experts.down_proj")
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
                _require_nd_npu_format(gu_w, f"experts[{idx}].gate_up_proj")
                _require_nd_npu_format(d_w, f"experts[{idx}].down_proj")
                per_expert_raw.append(("fused", (gu_w,), d_w))
                raw_tensors_list.extend((gu_w, d_w))
            else:
                g_w = _weight(getattr(expert, "gate_proj"), f"experts[{idx}].gate_proj")
                u_w = _weight(getattr(expert, "up_proj"), f"experts[{idx}].up_proj")
                d_w = _weight(getattr(expert, "down_proj"), f"experts[{idx}].down_proj")
                _require_nd_npu_format(g_w, f"experts[{idx}].gate_proj")
                _require_nd_npu_format(u_w, f"experts[{idx}].up_proj")
                _require_nd_npu_format(d_w, f"experts[{idx}].down_proj")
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
    for idx, t in enumerate(shared_gu_raw):
        _require_nd_npu_format(t, f"shared_expert.gate_up[{idx}]")
    if shared_down_raw is not None:
        _require_nd_npu_format(shared_down_raw, "shared_expert.down_proj")
    if shared_gate_raw is not None:
        _require_nd_npu_format(shared_gate_raw, "shared_expert_gate")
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
    cached_weights = _lookup_weight_cache(module, experts, cache_key, raw_tensors)
    if cached_weights is not None:
        return cached_weights

    # Build zero-copy views only; active expert slices are materialized lazily
    # during execution so in-place param.data mutations always stay fresh and
    # inactive experts incur zero memory/copy overhead.
    gate_list: list[torch.Tensor] = []
    up_list: list[torch.Tensor] = []
    down_list: list[torch.Tensor] = []

    if layout == "vllm_fused_moe":
        assert isinstance(w13, torch.Tensor) and isinstance(w2, torch.Tensor)
        for idx in range(num_experts):
            g_w, u_w = _split_gate_up_2d(w13[idx], f"experts.w13_weight[{idx}]")
            gate_list.append(g_w)
            up_list.append(u_w)
            down_list.append(w2[idx])
    elif layout == "vllm_ascend_fused_moe_transposed":
        assert isinstance(w13, torch.Tensor) and isinstance(w2, torch.Tensor)
        for idx in range(num_experts):
            # Zero-copy transposed views: [H, 2*I].t() -> [2*I, H], [I, H].t() -> [H, I].
            g_w, u_w = _split_gate_up_2d(w13[idx].t(), f"experts.w13_weight[{idx}]")
            gate_list.append(g_w)
            up_list.append(u_w)
            down_list.append(w2[idx].t())
    elif layout == "qwen36_hf_transposed":
        assert isinstance(hf_gate_up, torch.Tensor) and isinstance(hf_down, torch.Tensor)
        for idx in range(num_experts):
            g_w, u_w = _split_gate_up_2d(hf_gate_up[idx].t(), f"experts.gate_up_proj[{idx}]")
            gate_list.append(g_w)
            up_list.append(u_w)
            down_list.append(hf_down[idx].t())
    else:
        for idx, (kind, gu_tensors, d_w) in enumerate(per_expert_raw):
            if kind == "fused":
                g_w, u_w = _split_gate_up_2d(gu_tensors[0], f"experts[{idx}].gate_up_proj")
            else:
                g_w = gu_tensors[0]
                u_w = gu_tensors[1]
            gate_list.append(g_w)
            up_list.append(u_w)
            down_list.append(d_w)

    shared_gate_w: torch.Tensor | None = None
    shared_up_w: torch.Tensor | None = None
    shared_down_w: torch.Tensor | None = None
    shared_expert_gate_w: torch.Tensor | None = None
    if shared_kind == "fused":
        shared_gate_w, shared_up_w = _split_gate_up_2d(
            shared_gu_raw[0], "shared_expert.gate_up_proj"
        )
        shared_down_w = shared_down_raw
    elif shared_kind == "split":
        shared_gate_w = shared_gu_raw[0]
        shared_up_w = shared_gu_raw[1]
        shared_down_w = shared_down_raw
    if shared_gate_raw is not None:
        shared_expert_gate_w = shared_gate_raw

    weights = Qwen3MoeRolloutWeights(
        layout=layout,
        router_weight=raw_router_weight,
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
    _store_weight_cache(module, experts, cache_key, raw_tensors, weights)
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


def _should_probe_stream_capture(backend_name: str, backend: Any, device_type: str | None) -> bool:
    if backend is None or not callable(getattr(backend, "is_current_stream_capturing", None)):
        return False
    if device_type == backend_name:
        return True
    is_available = getattr(backend, "is_available", None)
    if callable(is_available):
        try:
            return bool(is_available())
        except Exception as exc:
            raise RuntimeError(
                f"failed to query {backend_name}.is_available() while verifying "
                "graph-capture state; deterministic Ascend MoE rollout requires "
                "enforce_eager=True"
            ) from exc
    # A lightweight/mocked backend (e.g. torch.npu without is_available) exposing
    # is_current_stream_capturing must be probed and fail closed on error.
    return backend_name == "npu"


def _is_graph_capturing(*, device_type: str | None = None) -> bool:
    """Return True when Dynamo compilation or ACL/CUDA stream graph capture is active.

    Never swallows errors from an active backend's stream-capture probe: if
    stream-capture state cannot be verified, raises ``RuntimeError`` (fail closed).
    """

    if torch._dynamo.is_compiling():
        return True
    for backend_name in ("npu", "cuda"):
        backend = getattr(torch, backend_name, None)
        if not _should_probe_stream_capture(backend_name, backend, device_type):
            continue
        probe = getattr(backend, "is_current_stream_capturing")
        try:
            if bool(probe()):
                return True
        except Exception as exc:
            raise RuntimeError(
                f"failed to verify {backend_name} stream graph-capture state; "
                "deterministic Ascend MoE rollout requires enforce_eager=True"
            ) from exc
    try:
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX
    except ImportError:
        return False
    try:
        from vllm.forward_context import is_forward_context_available
    except ImportError:
        is_forward_context_available = None
    fwd_ctx_known_available = False
    if callable(is_forward_context_available):
        try:
            if not bool(is_forward_context_available()):
                return False
            fwd_ctx_known_available = True
        except Exception as exc:
            raise RuntimeError(
                "failed to verify vllm forward-context availability; "
                "deterministic Ascend MoE rollout requires enforce_eager=True"
            ) from exc
    try:
        return bool(getattr(_EXTRA_CTX, "capturing", False))
    except AssertionError as exc:
        if not fwd_ctx_known_available and _is_unset_forward_context_assertion(exc):
            return False
        raise RuntimeError(
            "failed to verify vllm_ascend graph-capture state; "
            "deterministic Ascend MoE rollout requires enforce_eager=True"
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            "failed to verify vllm_ascend graph-capture state; "
            "deterministic Ascend MoE rollout requires enforce_eager=True"
        ) from exc


def _check_vllm_config_enforce_eager(config: Any) -> None:
    if config is None:
        return
    model_cfg = getattr(config, "model_config", None)
    enforce_eager = getattr(model_cfg, "enforce_eager", None)
    if enforce_eager is False:
        raise RuntimeError(
            "deterministic Ascend MoE rollout requires enforce_eager=True "
            "(got enforce_eager=False)"
        )
    comp_cfg = getattr(config, "compilation_config", None)
    if comp_cfg is not None:
        mode = getattr(comp_cfg, "cudagraph_mode", None)
        mode_name = getattr(mode, "name", mode)
        if mode_name not in (None, "", "NONE", "none", 0):
            raise RuntimeError(
                "deterministic Ascend MoE rollout requires enforce_eager=True "
                f"and no graph capture (got cudagraph_mode={mode_name!r})"
            )


def _require_eager_vllm_config(target: Any = None) -> None:
    """Fail closed when any visible vLLM config disables ``enforce_eager``."""

    candidates: list[Any] = []
    if target is not None:
        if hasattr(target, "model_config") or hasattr(target, "compilation_config"):
            candidates.append(target)
        cfg = getattr(target, "vllm_config", None)
        if cfg is not None:
            candidates.append(cfg)
        experts = getattr(target, "experts", None)
        exp_cfg = getattr(experts, "vllm_config", None)
        if exp_cfg is not None:
            candidates.append(exp_cfg)
    vllm_cfg_mod = sys.modules.get("vllm.config")
    get_curr = getattr(vllm_cfg_mod, "get_current_vllm_config", None)
    if callable(get_curr):
        try:
            curr_cfg = get_curr()
        except Exception:
            curr_cfg = None
        if curr_cfg is not None:
            candidates.append(curr_cfg)
    for cfg in candidates:
        _check_vllm_config_enforce_eager(cfg)


def _require_eager_moe_execution(
    target: Any = None, *, device_type: str | None = None
) -> None:
    _require_eager_vllm_config(target)
    if _is_graph_capturing(device_type=device_type):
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

        _require_eager_moe_execution(device_type=hidden_2d.device.type)
        gemm = self._resolve_gemm()
        swiglu = self._resolve_swiglu()
        num_tokens, hidden_size = int(hidden_2d.size(0)), int(hidden_2d.size(1))
        if num_tokens == 0:
            return hidden_2d.clone()

        router_logits = gemm.linear(hidden_2d, weights.router_weight.contiguous())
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
            gate_out = gemm.linear(
                expert_in, weights.expert_gate_weights[expert_id].contiguous()
            )
            up_out = gemm.linear(
                expert_in, weights.expert_up_weights[expert_id].contiguous()
            )
            activated = swiglu(gate_out, up_out)
            expert_out = gemm.linear(
                activated, weights.expert_down_weights[expert_id].contiguous()
            )
            slot_outputs[token_ids, slot_ids] = expert_out.to(dtype=torch.float32)

        acc = pairwise_combine_slots(slot_outputs * topk_weights.unsqueeze(-1))

        if weights.shared_gate_weight is not None:
            assert weights.shared_up_weight is not None
            assert weights.shared_down_weight is not None
            s_gate = gemm.linear(hidden_2d, weights.shared_gate_weight.contiguous())
            s_up = gemm.linear(hidden_2d, weights.shared_up_weight.contiguous())
            s_act = swiglu(s_gate, s_up)
            s_out = gemm.linear(s_act, weights.shared_down_weight.contiguous()).to(
                dtype=torch.float32
            )
            if weights.shared_expert_gate_weight is not None:
                gate_val = gemm.linear(
                    hidden_2d, weights.shared_expert_gate_weight.contiguous()
                ).to(dtype=torch.float32)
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
        _require_eager_moe_execution(module, device_type=hidden_states.device.type)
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

    def matches_operator(self, operator: Any) -> bool:
        return (
            operator is self
            or (self._dense_operator is not None and operator is self._dense_operator)
            or operator is self._moe_operator
        )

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

    strict_ffn = integration.plan.implementation_for("ffn", "rollout") is Implementation.RL_KERNEL
    installed: list[str] = []
    with _moe_patch_transaction("Qwen MoE FFN rollback") as tx:
        if strict_ffn:
            had_ffn = "ffn" in integration._rl_kernel_operators
            existing_ffn = integration._rl_kernel_operators.get("ffn")
            if isinstance(existing_ffn, _VllmAscendFFNDispatcher):
                if moe_operator is not None and moe_operator is not existing_ffn._moe_operator:
                    prev_moe_op = existing_ffn._moe_operator

                    def _restore_dispatcher_moe(
                        _disp: _VllmAscendFFNDispatcher = existing_ffn,
                        _new_op: Any = moe_operator,
                        _prev_op: Any = prev_moe_op,
                    ) -> None:
                        if _disp._moe_operator is _new_op:
                            _disp._moe_operator = _prev_op

                    tx.callback(_restore_dispatcher_moe)
                    existing_ffn._moe_operator = moe_operator
            else:
                operator = moe_operator if moe_operator is not None else VllmAscendMoEOperator()
                dispatcher = _VllmAscendFFNDispatcher(
                    dense_operator=existing_ffn,
                    moe_operator=operator,
                )

                def _restore_ffn_operator(
                    _integration: VllmIntegration = integration,
                    _installed_disp: _VllmAscendFFNDispatcher = dispatcher,
                    _had_prev: bool = had_ffn,
                    _prev_op: Any = existing_ffn,
                ) -> None:
                    with _integration._lock:
                        if _integration._rl_kernel_operators.get("ffn") is not _installed_disp:
                            return
                        if _had_prev and _prev_op is not None:
                            _integration._rl_kernel_operators["ffn"] = _prev_op
                        else:
                            _integration._rl_kernel_operators.pop("ffn", None)

                tx.callback(_restore_ffn_operator)
                integration.install_operator("ffn", dispatcher)
        for cls in resolved:
            init_already_owned = _MOE_INIT_PATCH_MARKER in vars(cls) or getattr(
                vars(cls).get("__init__"), "_rlk_moe_ffn_init", False
            )
            init_inherited_wrapped = "__init__" not in vars(cls) and getattr(
                cls.__init__, "_rlk_moe_ffn_init", False
            )
            if strict_ffn and not init_already_owned and not init_inherited_wrapped:
                original_init = cls.__init__

                def wrapped_init(
                    instance: Any,
                    *args: Any,
                    _original_init: Any = original_init,
                    **kwargs: Any,
                ) -> None:
                    _original_init(instance, *args, **kwargs)
                    _require_eager_vllm_config(instance)
                    experts = getattr(instance, "experts", None)
                    quant_method = getattr(experts, "quant_method", None)
                    qm_cls = type(quant_method) if quant_method is not None else None
                    if (
                        qm_cls is not None
                        and callable(getattr(qm_cls, "process_weights_after_loading", None))
                        and _MOE_PROCESS_WEIGHTS_PATCH_MARKER not in vars(qm_cls)
                        and not (
                            "process_weights_after_loading" not in vars(qm_cls)
                            and getattr(
                                getattr(qm_cls, "process_weights_after_loading", None),
                                "_rlk_moe_process_weights",
                                False,
                            )
                        )
                    ):
                        from . import runtime as vllm_runtime

                        if vllm_runtime._install_undo.get() is not None:
                            patch_qwen_moe_weight_loading(quant_method_classes=(qm_cls,))
                        else:
                            with BestEffortUndoStack(
                                label="Qwen MoE dynamic weight-loader rollback"
                            ) as dyn_undo:
                                tok = vllm_runtime._install_undo.set(dyn_undo)
                                try:
                                    patch_qwen_moe_weight_loading(quant_method_classes=(qm_cls,))
                                finally:
                                    vllm_runtime._install_undo.reset(tok)
                                if hasattr(integration, "register_uninstall"):
                                    dyn_undo.transfer_to_registrar(integration.register_uninstall)
                                else:
                                    dyn_undo.pop_all()

                wrapped_init._rlk_moe_ffn_init = True  # type: ignore[attr-defined]
                patch_class_attr_transactional(
                    tx,
                    cls,
                    "__init__",
                    wrapped_init,
                    marker=_MOE_INIT_PATCH_MARKER,
                    marker_value=original_init,
                )
            if _MOE_PATCH_MARKER in vars(cls) or getattr(
                vars(cls).get("forward"), "_rlk_moe_ffn_forward", False
            ):
                continue
            original = cls.forward
            if "forward" not in vars(cls) and getattr(original, "_rlk_moe_ffn_forward", False):
                continue

            def wrapped(
                instance: Any,
                hidden_states: Any,
                *,
                _original: Any = original,
            ) -> Any:
                if _IN_MOE_FFN_INSTANCE_ID.get() == id(instance):
                    return _original(instance, hidden_states)

                def native(_module: Any, value: Any) -> Any:
                    return _original(instance, value)

                token = _IN_MOE_FFN_INSTANCE_ID.set(id(instance))
                try:
                    return integration.execute("ffn", native, instance, hidden_states)
                finally:
                    _IN_MOE_FFN_INSTANCE_ID.reset(token)

            wrapped._rlk_moe_ffn_forward = True  # type: ignore[attr-defined]
            patch_class_attr_transactional(
                tx,
                cls,
                "forward",
                wrapped,
                marker=_MOE_PATCH_MARKER,
                marker_value=original,
            )
            installed.append(f"{cls.__module__}.{cls.__name__}.forward")
        if installed:
            _record_hook_entries(integration, "ffn", installed, undo=tx)
    return tuple(installed)


def _resolve_moe_backbone(model: Any) -> Any:
    """Unwrap composite CausalLM / ConditionalGeneration wrappers to the backbone model."""

    cur = model
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if getattr(cur, "layers", None) is not None:
            return cur
        lang = getattr(cur, "language_model", None)
        if lang is not None:
            cur = lang
            continue
        inner = getattr(cur, "model", None)
        if inner is not None and inner is not cur:
            cur = inner
            continue
        break
    return cur


def _resolve_lm_head_and_model(instance: Any) -> tuple[Any, Any | None, Any | None]:
    """Resolve ``(owner, lm_head, backbone_model)`` across CausalLM and VL wrappers."""

    cur = instance
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        lm_head = getattr(cur, "lm_head", None)
        if lm_head is not None:
            return cur, lm_head, _resolve_moe_backbone(cur)
        lang = getattr(cur, "language_model", None)
        if lang is not None:
            cur = lang
            continue
        break
    return instance, None, _resolve_moe_backbone(instance)


def _find_unbound_linear_attention_layers(model: Any) -> tuple[int, ...]:
    """Return indices of hybrid linear-attention (GDN) layers lacking strict binding."""

    backbone = _resolve_moe_backbone(model)
    layers = getattr(backbone, "layers", None)
    unbound: list[int] = []
    if layers is not None:
        for idx, layer in enumerate(layers):
            if _classify_moe_decoder_layer(layer) == "linear_attention":
                linear_mod = getattr(layer, "linear_attn", layer)
                if not getattr(linear_mod, _MOE_GDN_BOUND_ATTR, False):
                    unbound.append(idx)
        return tuple(unbound)
    binding = getattr(backbone, _MOE_LAYER_BINDING_ATTR, None)
    if isinstance(binding, Mapping):
        return tuple(int(i) for i in binding.get("linear_attention_layers", ()))
    return ()


def _require_no_unbound_linear_attention(
    model: Any,
    *,
    allow_unbound_linear_attention: bool = False,
) -> tuple[int, ...]:
    """Fail closed when a hybrid model exposes unbound linear-attention (GDN) layers."""

    unbound = _find_unbound_linear_attention_layers(model)
    if unbound and not allow_unbound_linear_attention:
        raise RuntimeError(
            f"strict Ascend MoE rollout cannot run hybrid model with {len(unbound)} "
            f"unbound linear_attention_layers {unbound}; strict GDN hooks are not "
            "installed (pass allow_unbound_linear_attention=True only for selective "
            "full-attention/MoE diagnostics)"
        )
    return unbound


def patch_qwen_moe_compute_logits(
    integration: VllmIntegration,
    *,
    causal_lm_classes: Iterable[type[Any]] | None = None,
    get_pp_group_fn: Callable[[], Any] | None = None,
    get_tp_group_fn: Callable[[], Any] | None = None,
    allow_unbound_linear_attention: bool = False,
) -> tuple[str, ...]:
    """Patch MoE CausalLM / ConditionalGeneration ``compute_logits`` for rollout logp.

    Mirrors ``runtime._patch_qwen_compute_logits`` Ascend LogP safety guards
    (#1375), resolves ``language_model.lm_head`` on composite wrappers such as
    ``Qwen3_5MoeForConditionalGeneration`` without double-wrapping, and fails
    closed on unbound hybrid linear-attention (GDN) layers unless opted in.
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
    with _moe_patch_transaction("Qwen MoE compute_logits rollback") as tx:
        for cls in resolved:
            if _MOE_LOGITS_PATCH_MARKER in vars(cls) or getattr(
                vars(cls).get("compute_logits"), "_rlk_moe_compute_logits", False
            ):
                continue
            original = cls.compute_logits
            if "compute_logits" not in vars(cls) and getattr(
                original, "_rlk_moe_compute_logits", False
            ):
                continue

            def wrapped(
                instance: Any,
                hidden_states: Any,
                *,
                _original: Any = original,
                _get_pp: Callable[[], Any] = get_pp_group_fn,
                _get_tp: Callable[[], Any] = get_tp_group_fn,
                _allow_unbound_linear: bool = allow_unbound_linear_attention,
            ) -> Any:
                if _IN_MOE_COMPUTE_LOGITS.get():
                    # Avoid double-wrapping when an outer wrapper (e.g.
                    # Qwen3_5MoeForConditionalGeneration) delegates to a patched
                    # inner language_model (Qwen3_5MoeForCausalLM).
                    return _original(instance, hidden_states)

                _owner, lm_head, model = _resolve_lm_head_and_model(instance)
                if lm_head is None:
                    raise RuntimeError("strict Ascend MoE rollout logp requires an LM-head")
                _require_no_unbound_linear_attention(
                    instance, allow_unbound_linear_attention=_allow_unbound_linear
                )
                is_npu = (
                    isinstance(hidden_states, torch.Tensor)
                    and hidden_states.device.type == "npu"
                )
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
                token = _IN_MOE_COMPUTE_LOGITS.set(True)
                try:
                    logits = _original(instance, hidden_states)
                finally:
                    _IN_MOE_COMPUTE_LOGITS.reset(token)
                if not _get_pp().is_last_rank:
                    return logits
                if is_npu and not lm_head._rl_kernel_det_projection:
                    raise RuntimeError("strict Ascend LM-head bypassed deterministic GEMM")
                shard_indices = getattr(lm_head, "shard_indices", None)
                weight = getattr(lm_head, "weight", None)
                if shard_indices is None or not isinstance(weight, torch.Tensor):
                    raise RuntimeError(
                        "strict Ascend MoE rollout logp requires a real LM-head shard"
                    )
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

            wrapped._rlk_moe_compute_logits = True  # type: ignore[attr-defined]
            patch_class_attr_transactional(
                tx,
                cls,
                "compute_logits",
                wrapped,
                marker=_MOE_LOGITS_PATCH_MARKER,
                marker_value=original,
            )
            installed.append(f"{cls.__module__}.{cls.__name__}.compute_logits")
        if installed:
            _record_hook_entries(integration, "logp", installed, undo=tx)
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
    with _moe_patch_transaction("Qwen MoE attention projections rollback") as tx:
        for cls in resolved:
            if _MOE_ATTN_PATCH_MARKER in vars(cls) or getattr(
                vars(cls).get("__init__"), "_rlk_moe_attn_proj_init", False
            ):
                continue
            original_init = cls.__init__
            if "__init__" not in vars(cls) and getattr(
                original_init, "_rlk_moe_attn_proj_init", False
            ):
                continue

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

            wrapped_init._rlk_moe_attn_proj_init = True  # type: ignore[attr-defined]
            patch_class_attr_transactional(
                tx,
                cls,
                "__init__",
                wrapped_init,
                marker=_MOE_ATTN_PATCH_MARKER,
                marker_value=original_init,
            )
            installed.append(f"{cls.__module__}.{cls.__name__}.__init__")
    return tuple(installed)


def _is_unit_offset_rmsnorm(module: Any) -> bool:
    """Return True for Gemma-style ``1 + weight`` RMSNorm (used by Qwen3.5/Qwen3.6)."""

    if bool(getattr(module, "zero_centered_gamma", False)) or bool(
        getattr(module, "add_unit_offset", False)
    ):
        return True
    return "gemma" in type(module).__name__.lower()


def _apply_moe_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float,
    unit_offset: bool,
    rms_op: Any,
) -> torch.Tensor:
    """Apply standard RMSNorm via ``rms_op`` or FP32 Gemma ``1 + w`` RMSNorm.

    Upstream Qwen3.5/Qwen3.6 Gemma RMSNorm computes ``(x_norm_fp32 * (1.0 +
    weight.float())).to(x.dtype)`` in FP32 and must never round ``1.0 + w`` to
    BF16 before multiplication.
    """

    if not unit_offset:
        return rms_op(x, weight, eps=eps)
    x_f = x.float()
    rstd = shape_invariant_rstd(x_f, eps).unsqueeze(-1)
    return ((x_f * rstd) * (1.0 + weight.float())).to(dtype=x.dtype)


def _validate_moe_attention_impl(impl: Any, backend_cls: type[Any]) -> None:
    if type(impl) is not backend_cls or not callable(getattr(impl, "forward_impl", None)):
        raise RuntimeError(
            "strict Ascend MoE attention requires the dense AscendAttentionBackendImpl"
        )
    config = getattr(impl, "vllm_config", None)
    if config is None:
        raise RuntimeError("strict Ascend MoE attention requires vllm_config on impl")
    if not getattr(getattr(config, "model_config", None), "enforce_eager", False):
        raise RuntimeError(
            "deterministic Ascend MoE rollout requires enforce_eager=True "
            "(graph capture is unsupported for MoE attention)"
        )
    _check_vllm_config_enforce_eager(config)
    if getattr(config, "kv_transfer_config", None) is not None:
        raise RuntimeError("strict Ascend MoE attention does not support disaggregated KV transfer")
    if getattr(config, "speculative_config", None) is not None:
        raise RuntimeError("strict Ascend MoE attention does not support speculative decoding")
    parallel = config.parallel_config
    if any(
        getattr(parallel, field, 1) != 1
        for field in (
            "tensor_parallel_size",
            "prefill_context_parallel_size",
            "decode_context_parallel_size",
        )
    ):
        raise RuntimeError("strict Ascend MoE attention requires TP=1, PCP=1 and DCP=1")
    head_size = getattr(impl, "head_size", None)
    if head_size not in _MOE_SUPPORTED_HEAD_DIMS or getattr(
        impl, "kv_cache_dtype", None
    ) != torch.bfloat16:
        raise RuntimeError(
            "strict Ascend MoE attention requires BF16 KV and head_size in "
            f"{_MOE_SUPPORTED_HEAD_DIMS}, got head_size={head_size!r}"
        )
    if any(
        getattr(impl, field, None) is not None
        for field in ("sliding_window", "alibi_slopes", "sinks", "kv_sharing_target_layer_name")
    ):
        raise RuntimeError("strict Ascend MoE attention requires standard dense causal GQA")


def _moe_attention_projections(layer: Any) -> tuple[tuple[Any, str], ...]:
    o_proj = getattr(layer, "o_proj", None)
    if o_proj is None:
        raise RuntimeError("strict Ascend MoE attention requires o_proj")
    qkv_proj = getattr(layer, "qkv_proj", None)
    if qkv_proj is not None:
        return ((qkv_proj, "qkv"), (o_proj, "o_proj"))
    q_proj = getattr(layer, "q_proj", None)
    k_proj = getattr(layer, "k_proj", None)
    v_proj = getattr(layer, "v_proj", None)
    if q_proj is not None and k_proj is not None and v_proj is not None:
        return ((q_proj, "qkv"), (k_proj, "qkv"), (v_proj, "qkv"), (o_proj, "o_proj"))
    raise RuntimeError(
        "strict Ascend MoE attention requires qkv_proj or q_proj/k_proj/v_proj"
    )


def _bind_moe_attention_layer(
    layer: Any,
    backend_cls: type[Any],
    linear_classes: tuple[type[Any], ...],
    gemm: Any,
    integration: VllmIntegration,
) -> None:
    if hasattr(layer, "linear_attn") or getattr(layer, "attn", None) is None:
        raise RuntimeError(
            "strict Ascend MoE full-attention hook cannot bind a hybrid linear-attention "
            "(GDN) layer"
        )
    impl = layer.attn.impl
    _validate_moe_attention_impl(impl, backend_cls)
    if getattr(layer, "dual_chunk_attention_config", None) is not None:
        raise RuntimeError("dual chunk attention is unsupported")
    projections = _moe_attention_projections(layer)
    for projection, _marker in projections:
        if (
            type(projection.quant_method) not in linear_classes
            or projection.weight.dtype != torch.bfloat16
        ):
            raise RuntimeError("strict Ascend projections require unquantized BF16 weights")
        if projection.tp_size != 1 or getattr(projection, "skip_bias_add", False):
            raise RuntimeError("strict Ascend projections require TP=1 and inline bias")

    def project(module: Any, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        _require_eager_moe_execution(device_type=x.device.type)
        rows = x.reshape(-1, x.shape[-1])
        if rows.size(0) == 0:
            y = rows.new_empty((0, module.weight.size(0)))
        else:
            y = gemm.linear(rows, module.weight)
        if module.bias is not None:
            y = y + module.bias
        return y.reshape(*x.shape[:-1], module.weight.size(0)), None

    project._rlk_moe_attn_proj_bound = True  # type: ignore[attr-defined]

    def compute(instance: Any, *args: Any, **kwargs: Any) -> Any:
        return integration.attention(backend_cls.forward_impl, instance, *args, **kwargs)

    compute._rlk_moe_attn_impl_bound = True  # type: ignore[attr-defined]

    for projection, marker in projections:
        existing_proj_fwd = getattr(projection, "forward", None)
        if not getattr(existing_proj_fwd, "_rlk_moe_attn_proj_bound", False):
            projection.skip_weight_nz_conversion = True
            projection.forward = MethodType(project, projection)
        setattr(projection, STRICT_PROJECTION_MARKER, marker)
    existing_impl_fwd = getattr(impl, "forward_impl", None)
    if not getattr(existing_impl_fwd, "_rlk_moe_attn_impl_bound", False):
        impl._rl_decode_graph = False
        impl.forward_impl = MethodType(compute, impl)


def _assemble_mrope_cos_sin(
    positions: torch.Tensor,
    *,
    head_dim: int,
    rotary_dim: int,
    theta: float,
    mrope_section: tuple[int, ...] | None,
    mrope_interleaved: bool,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble ``[T, rotary_dim // 2]`` FP32 cos/sin from ``[3, T]`` MRoPE positions."""

    if positions.ndim != 2 or int(positions.size(0)) != 3:
        raise RuntimeError(
            "Ascend MoE MRoPE expects [T] or [3, T] integer positions, "
            f"got {tuple(positions.shape)}"
        )
    half = rotary_dim // 2
    cos_axes: list[torch.Tensor] = []
    sin_axes: list[torch.Tensor] = []
    for axis in range(3):
        c, s = build_rope_cos_sin(
            positions[axis],
            head_dim,
            theta=theta,
            rotary_dim=rotary_dim,
            device=device,
        )
        cos_axes.append(c)
        sin_axes.append(s)

    if mrope_section is None:
        if torch.equal(positions[0], positions[1]) and torch.equal(positions[0], positions[2]):
            return cos_axes[0], sin_axes[0]
        raise RuntimeError(
            "non-uniform [3, T] MRoPE positions require an explicit 3-tuple mrope_section"
        )
    if len(mrope_section) != 3 or sum(mrope_section) != half:
        raise ValueError(
            f"mrope_section {mrope_section!r} must have 3 entries summing to {half}"
        )
    if mrope_interleaved:
        cos_out = cos_axes[0].clone()
        sin_out = sin_axes[0].clone()
        for dim, offset in enumerate((1, 2), start=1):
            length = mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            cos_out[:, idx] = cos_axes[dim][:, idx]
            sin_out[:, idx] = sin_axes[dim][:, idx]
        return cos_out.contiguous(), sin_out.contiguous()

    s0, s1, _s2 = mrope_section
    cos_out = torch.cat(
        (cos_axes[0][:, :s0], cos_axes[1][:, s0 : s0 + s1], cos_axes[2][:, s0 + s1 :]),
        dim=-1,
    )
    sin_out = torch.cat(
        (sin_axes[0][:, :s0], sin_axes[1][:, s0 : s0 + s1], sin_axes[2][:, s0 + s1 :]),
        dim=-1,
    )
    return cos_out.contiguous(), sin_out.contiguous()


def bind_moe_rollout_qk(
    layer: Any,
    *,
    norm_op: Any | None = None,
    rope_op: Any | None = None,
) -> None:
    """Bind MoE Q/K RMSNorm (standard or Gemma ``1+w``) and RoPE / partial MRoPE.

    Supports both Qwen3-MoE (``head_dim=128``, full RoPE, ``theta=1e6``) and
    Qwen3.5/Qwen3.6-MoE (``head_dim=256``, ``rotary_dim=64`` partial MRoPE,
    ``theta=1e7``, Gemma ``1+w`` RMSNorm).
    """

    if hasattr(layer, "linear_attn") or getattr(layer, "rotary_emb", None) is None:
        raise RuntimeError(
            "strict Ascend MoE QK/RoPE hook cannot bind a hybrid linear-attention (GDN) layer"
        )
    rotary = copy(layer.rotary_emb)
    raw_head_size = getattr(rotary, "head_size", None)
    if isinstance(raw_head_size, bool) or not isinstance(raw_head_size, int):
        raise RuntimeError(
            f"Ascend MoE QK/RoPE requires integer head_size, got {raw_head_size!r}"
        )
    head_dim = int(raw_head_size)
    if head_dim not in _MOE_SUPPORTED_HEAD_DIMS:
        raise RuntimeError(
            f"Ascend MoE QK/RoPE requires head_size in {_MOE_SUPPORTED_HEAD_DIMS}, "
            f"got {head_dim}"
        )
    raw_rotary_dim = getattr(rotary, "rotary_dim", None)
    if raw_rotary_dim is not None and (
        isinstance(raw_rotary_dim, bool) or not isinstance(raw_rotary_dim, int)
    ):
        raise RuntimeError(
            f"Ascend MoE RoPE rotary_dim must be an int or None, got {raw_rotary_dim!r}"
        )
    partial_factor = getattr(rotary, "partial_rotary_factor", None)
    if partial_factor is not None and (
        isinstance(partial_factor, bool) or not isinstance(partial_factor, (int, float))
    ):
        raise RuntimeError(
            "Ascend MoE RoPE partial_rotary_factor must be a float or None, "
            f"got {partial_factor!r}"
        )
    rotary_dim = resolve_rotary_dim(
        head_dim,
        rotary_dim=int(raw_rotary_dim) if raw_rotary_dim is not None else None,
        partial_rotary_factor=float(partial_factor) if partial_factor is not None else None,
    )
    if getattr(rotary, "is_neox_style", None) is not True:
        raise RuntimeError("Ascend MoE RoPE requires GPT-NeoX rotate-half style")
    raw_base = getattr(rotary, "base", None)
    if raw_base is None:
        raw_base = getattr(rotary, "rope_theta", None)
    if isinstance(raw_base, bool) or not isinstance(raw_base, (int, float)):
        raise RuntimeError(
            f"Ascend MoE RoPE requires positive finite base/rope_theta, got {raw_base!r}"
        )
    theta = float(raw_base)
    if not math.isfinite(theta) or theta <= 0.0:
        raise RuntimeError(f"Ascend MoE RoPE requires positive finite base, got {theta!r}")
    raw_scaling = getattr(rotary, "scaling_factor", None)
    if raw_scaling is not None:
        if isinstance(raw_scaling, bool) or not isinstance(raw_scaling, (int, float)):
            raise RuntimeError(
                "Ascend MoE RoPE requires unscaled scaling_factor=1.0 or None, "
                f"got {raw_scaling!r}"
            )
        if float(raw_scaling) != 1.0:
            raise RuntimeError(
                "Ascend MoE RoPE requires unscaled scaling_factor=1.0 or None, "
                f"got {raw_scaling!r}"
            )

    raw_section = getattr(rotary, "mrope_section", None)
    if raw_section is None:
        mrope_section: tuple[int, ...] | None = None
    else:
        if isinstance(raw_section, (str, bytes)) or not isinstance(raw_section, Iterable):
            raise RuntimeError(
                f"Ascend MoE RoPE mrope_section must be a 3-int sequence, got {raw_section!r}"
            )
        section_items = list(raw_section)
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in section_items):
            raise RuntimeError(
                f"Ascend MoE RoPE mrope_section entries must be positive ints, got {raw_section!r}"
            )
        mrope_section = tuple(int(v) for v in section_items)
    raw_interleaved = getattr(rotary, "mrope_interleaved", None)
    if raw_interleaved is not None and not isinstance(raw_interleaved, bool):
        raise RuntimeError(
            "Ascend MoE RoPE mrope_interleaved must be a bool or None, "
            f"got {raw_interleaved!r}"
        )
    mrope_interleaved = bool(raw_interleaved) if raw_interleaved is not None else False

    explicit_norm_op = norm_op is not None
    explicit_rope_op = rope_op is not None
    if norm_op is None or rope_op is None:
        from rl_engine.integrations.common.ascend_qk import _ops

        default_norm, default_rope = _ops()
        if norm_op is None:
            norm_op = default_norm
        if rope_op is None:
            rope_op = default_rope

    norm_pair = (getattr(layer, "q_norm", None), getattr(layer, "k_norm", None))
    bound_norms: list[tuple[Any, Any]] = []
    for norm in norm_pair:
        if norm is None or getattr(norm, "weight", None) is None:
            raise RuntimeError("Ascend MoE QK requires both q_norm and k_norm weights")
        if (
            getattr(norm, "bias", None) is not None
            or getattr(norm, "variance_size_override", None) is not None
        ):
            raise RuntimeError("unsupported Ascend MoE QK RMSNorm variant")
        eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", None))
        if eps is None or float(eps) <= 0.0:
            raise RuntimeError("Ascend MoE QK RMSNorm requires a positive epsilon")
        unit_offset = _is_unit_offset_rmsnorm(norm)
        eps_val = float(eps)

        def _norm_fwd(
            module: Any,
            x: torch.Tensor,
            *,
            _op: Any = norm_op,
            _eps: float = eps_val,
            _unit_offset: bool = unit_offset,
            _head_dim: int = head_dim,
        ) -> torch.Tensor:
            weight = module.weight
            if x.shape[-1] != _head_dim or weight.shape != (_head_dim,):
                raise RuntimeError(f"Ascend MoE QK norm requires {_head_dim} channels per head")
            if x.dtype != torch.bfloat16 or weight.dtype != x.dtype or weight.device != x.device:
                raise RuntimeError("Ascend MoE QK norm requires colocated BF16 input and weight")
            if not x.numel():
                return x
            return _apply_moe_rmsnorm(
                x, weight, eps=_eps, unit_offset=_unit_offset, rms_op=_op
            )

        _norm_fwd._rlk_moe_qk_norm_bound = True  # type: ignore[attr-defined]
        _norm_fwd._rlk_moe_qk_norm_op = norm_op  # type: ignore[attr-defined]
        bound_norms.append((norm, MethodType(_norm_fwd, norm)))

    def _rotary_fwd(
        _module: Any,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if positions.dtype not in (torch.int32, torch.int64):
            raise RuntimeError(
                f"Ascend MoE RoPE expects int32/int64 positions, got {positions.dtype}"
            )
        if query.ndim != 2 or key.ndim != 2 or query.shape[0] != key.shape[0]:
            raise RuntimeError("Ascend MoE RoPE expects flattened 2-D Q/K rows")
        pos_i64 = positions.to(dtype=torch.int64)
        cos_t: torch.Tensor | None = None
        sin_t: torch.Tensor | None = None
        if pos_i64.ndim == 2:
            if int(pos_i64.size(1)) != int(query.size(0)):
                raise RuntimeError("Ascend MoE MRoPE positions length must match token count")
            cos_t, sin_t = _assemble_mrope_cos_sin(
                pos_i64,
                head_dim=head_dim,
                rotary_dim=rotary_dim,
                theta=theta,
                mrope_section=mrope_section,
                mrope_interleaved=mrope_interleaved,
                device=query.device,
            )
        elif pos_i64.ndim != 1 or int(pos_i64.size(0)) != int(query.size(0)):
            raise RuntimeError("Ascend MoE RoPE expects 1-D [T] or 2-D [3, T] positions")

        def _apply(x: torch.Tensor) -> torch.Tensor:
            if not x.numel():
                return x
            rows = x.unflatten(-1, (-1, head_dim))
            if cos_t is not None and sin_t is not None:
                out = rope_op(
                    rows,
                    None,
                    theta=theta,
                    layout="thd",
                    rotary_dim=rotary_dim,
                    cos=cos_t,
                    sin=sin_t,
                )
            else:
                out = rope_op(
                    rows,
                    pos_i64,
                    theta=theta,
                    layout="thd",
                    rotary_dim=rotary_dim,
                )
            return out.flatten(1)

        return _apply(query), _apply(key)

    _rotary_fwd._rlk_moe_qk_rope_bound = True  # type: ignore[attr-defined]
    _rotary_fwd._rlk_moe_qk_rope_op = rope_op  # type: ignore[attr-defined]

    for norm, method in bound_norms:
        existing_norm_fwd = getattr(norm, "forward", None)
        if getattr(existing_norm_fwd, "_rlk_moe_qk_norm_bound", False) and (
            not explicit_norm_op
            or getattr(existing_norm_fwd, "_rlk_moe_qk_norm_op", None) is norm_op
        ):
            continue
        norm.forward = method
    existing_rope_fwd = getattr(layer.rotary_emb, "forward", None)
    if not (
        getattr(existing_rope_fwd, "_rlk_moe_qk_rope_bound", False)
        and (
            not explicit_rope_op
            or getattr(existing_rope_fwd, "_rlk_moe_qk_rope_op", None) is rope_op
        )
    ):
        rotary.forward = MethodType(_rotary_fwd, rotary)
        layer.rotary_emb = rotary


def _classify_moe_decoder_layer(layer: Any) -> str:
    layer_type = getattr(layer, "layer_type", None)
    if layer_type in ("linear_attention", "full_attention"):
        return str(layer_type)
    if getattr(layer, "linear_attn", None) is not None:
        return "linear_attention"
    return "full_attention"


def _bind_moe_rmsnorm(module: Any, *, rms_op: Any, explicit_op: bool = True) -> None:
    existing_fwd = getattr(module, "forward", None)
    if getattr(existing_fwd, "_rlk_moe_rmsnorm_bound", False) and (
        not explicit_op or getattr(existing_fwd, "_rlk_moe_rmsnorm_op", None) is rms_op
    ):
        return
    if (
        getattr(module, "weight", None) is None
        or getattr(module, "bias", None) is not None
        or getattr(module, "variance_size_override", None) is not None
        or getattr(module, "return_layernorm_output", False)
    ):
        raise RuntimeError("Ascend MoE block requires a standalone bias-free RMSNorm")
    eps = getattr(module, "variance_epsilon", getattr(module, "eps", None))
    if eps is None or float(eps) <= 0.0:
        raise RuntimeError("invalid RMSNorm epsilon")
    eps_val = float(eps)
    unit_offset = _is_unit_offset_rmsnorm(module)

    def forward(
        instance: Any, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        weight = instance.weight
        if (
            x.ndim < 2
            or x.dtype != torch.bfloat16
            or weight.dtype != x.dtype
            or weight.device != x.device
            or weight.shape != (x.shape[-1],)
        ):
            raise RuntimeError("Ascend MoE block RMSNorm requires matching BF16 input and weight")
        if residual is None:
            if not x.numel():
                return x.clone()
            return _apply_moe_rmsnorm(
                x, weight, eps=eps_val, unit_offset=unit_offset, rms_op=rms_op
            )
        if (
            x.shape != residual.shape
            or x.device != residual.device
            or residual.dtype != torch.bfloat16
        ):
            raise RuntimeError("Ascend residual requires matching BF16 tensors")
        updated = x + residual
        if not updated.numel():
            return updated.clone(), updated
        return (
            _apply_moe_rmsnorm(
                updated, weight, eps=eps_val, unit_offset=unit_offset, rms_op=rms_op
            ),
            updated,
        )

    forward._rlk_moe_rmsnorm_bound = True  # type: ignore[attr-defined]
    forward._rlk_moe_rmsnorm_op = rms_op  # type: ignore[attr-defined]
    module.forward = MethodType(forward, module)


def bind_moe_rollout_block_norm(
    model: Any,
    *,
    rms_op: Any | None = None,
    allow_unbound_linear_attention: bool = False,
) -> None:
    """Bind MoE decoder RMSNorms (standard or Gemma ``1+w``) and guard hybrid layers.

    Explicitly classifies hybrid ``full_attention`` vs ``linear_attention``
    (GDN) layers on ``backbone._rl_kernel_moe_layer_binding`` and fails closed
    when unbound linear-attention layers are present unless
    ``allow_unbound_linear_attention=True`` is explicitly passed.
    """

    backbone = _resolve_moe_backbone(model)
    layers = getattr(backbone, "layers", None)
    if layers is None:
        raise RuntimeError("Ascend MoE block norms require a backbone model exposing layers")
    if getattr(backbone, "start_layer", 0) != 0 or getattr(
        backbone, "end_layer", len(layers)
    ) != len(layers):
        raise RuntimeError("Ascend MoE block norms require PP=1")

    full_layers: list[int] = []
    linear_layers: list[int] = []
    for idx, layer in enumerate(layers):
        if _classify_moe_decoder_layer(layer) == "linear_attention":
            linear_layers.append(idx)
        else:
            full_layers.append(idx)

    setattr(
        backbone,
        _MOE_LAYER_BINDING_ATTR,
        {
            "full_attention_layers": tuple(full_layers),
            "linear_attention_layers": tuple(linear_layers),
        },
    )
    _require_no_unbound_linear_attention(
        backbone, allow_unbound_linear_attention=allow_unbound_linear_attention
    )

    explicit_op = rms_op is not None
    if rms_op is None:
        from rl_engine.integrations.common.ascend_block_norm import _op

        rms_op = _op()

    for layer in layers:
        _bind_moe_rmsnorm(layer.input_layernorm, rms_op=rms_op, explicit_op=explicit_op)
        _bind_moe_rmsnorm(
            layer.post_attention_layernorm, rms_op=rms_op, explicit_op=explicit_op
        )
    _bind_moe_rmsnorm(backbone.norm, rms_op=rms_op, explicit_op=explicit_op)


def install_qwen_moe_ascend_attention(
    integration: VllmIntegration,
    *,
    attention_classes: Iterable[type[Any]] | None = None,
    backend_cls: type[Any] | None = None,
    linear_classes: tuple[type[Any], ...] | None = None,
    gemm: Any | None = None,
) -> Callable[[], None]:
    """Bind Qwen3 / Qwen3.5 / Qwen3.6 MoE full-attention layers instance-locally.

    Supports both ``head_size=128`` (Qwen3-MoE) and ``head_size=256``
    (Qwen3.5/Qwen3.6-MoE), enforces ``enforce_eager=True``, sets
    ``skip_weight_nz_conversion = True``, binds projections and
    ``attn.impl.forward_impl``, and marks ``STRICT_PROJECTION_MARKER``.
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

    hooks: list[str] = []
    with BestEffortUndoStack(label="Qwen MoE Ascend attention restore") as undo:
        if "attention" not in integration._rl_kernel_operators:
            from rl_engine.backends.ascend.attention.deterministic_attn import (
                DeterministicAttentionAscendOp,
            )

            attn_op = ascend_attention.AscendRolloutAttention(DeterministicAttentionAscendOp())

            def _restore_attn_operator(
                _integration: VllmIntegration = integration,
                _installed_op: Any = attn_op,
            ) -> None:
                with _integration._lock:
                    if _integration._rl_kernel_operators.get("attention") is _installed_op:
                        _integration._rl_kernel_operators.pop("attention", None)

            undo.callback(_restore_attn_operator)
            integration.install_operator("attention", attn_op)
        for cls in resolved:
            if _MOE_ASCEND_ATTN_PATCH_MARKER in vars(cls) or getattr(
                vars(cls).get("__init__"), "_rlk_moe_ascend_attn_init", False
            ):
                hooks.append(f"{cls.__module__}.{cls.__name__}.attn.impl.forward_impl")
                continue
            owned = "__init__" in vars(cls)
            original_init = cls.__init__
            if not owned and getattr(original_init, "_rlk_moe_ascend_attn_init", False):
                continue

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
                active = get_active_integration("vllm")
                target_integration = active if active is not None else integration
                _bind_moe_attention_layer(
                    instance, _backend_cls, _linear_classes, _gemm, target_integration
                )
                setattr(instance, _MOE_ASCEND_ATTN_BOUND_ATTR, True)

            wrapped_init._rlk_moe_ascend_attn_init = True  # type: ignore[attr-defined]
            patch_class_attr_transactional(
                undo,
                cls,
                "__init__",
                wrapped_init,
                marker=_MOE_ASCEND_ATTN_PATCH_MARKER,
                marker_value=original_init,
            )
            hooks.append(f"{cls.__module__}.{cls.__name__}.attn.impl.forward_impl")
        _record_hook_entries(integration, "attention", hooks, undo=undo)
        return undo.pop_all().close


def install_qwen_moe_ascend_qk(
    integration: VllmIntegration,
    *,
    attention_classes: Iterable[type[Any]] | None = None,
    bind_fn: Callable[[Any], None] | None = None,
) -> Callable[[], None]:
    """Bind Qwen3 / Qwen3.5 / Qwen3.6 MoE Q/K RMSNorm and RoPE / partial MRoPE."""

    resolved = tuple(
        dict.fromkeys(
            discover_qwen_moe_attention_classes()
            if attention_classes is None
            else attention_classes
        )
    )
    if not resolved:
        return lambda: None

    custom_bind = bind_fn is not None
    target_bind = bind_moe_rollout_qk if bind_fn is None else bind_fn

    hooks: list[str] = []
    with BestEffortUndoStack(label="Qwen MoE Ascend QK restore") as undo:
        for cls in resolved:
            if _MOE_ASCEND_QK_PATCH_MARKER in vars(cls) or getattr(
                vars(cls).get("__init__"), "_rlk_moe_ascend_qk_init", False
            ):
                hooks.append(f"{cls.__module__}.{cls.__name__}.q_norm,k_norm,rotary_emb")
                continue
            owned = "__init__" in vars(cls)
            original_init = cls.__init__
            if not owned and getattr(original_init, "_rlk_moe_ascend_qk_init", False):
                continue

            def wrapped_init(
                instance: Any,
                *args: Any,
                _original_init: Any = original_init,
                _bind_fn: Callable[[Any], None] = target_bind,
                _custom_bind: bool = custom_bind,
                **kwargs: Any,
            ) -> None:
                _original_init(instance, *args, **kwargs)
                if _custom_bind:
                    sig = (
                        id(getattr(instance, "q_norm", None)),
                        id(getattr(instance, "k_norm", None)),
                        id(getattr(instance, "rotary_emb", None)),
                    )
                    if getattr(instance, _MOE_ASCEND_QK_BOUND_ATTR, None) == sig:
                        return
                    _bind_fn(instance)
                    setattr(instance, _MOE_ASCEND_QK_BOUND_ATTR, sig)
                else:
                    _bind_fn(instance)
                    setattr(instance, _MOE_ASCEND_QK_BOUND_ATTR, True)

            wrapped_init._rlk_moe_ascend_qk_init = True  # type: ignore[attr-defined]
            patch_class_attr_transactional(
                undo,
                cls,
                "__init__",
                wrapped_init,
                marker=_MOE_ASCEND_QK_PATCH_MARKER,
                marker_value=original_init,
            )
            hooks.append(f"{cls.__module__}.{cls.__name__}.q_norm,k_norm,rotary_emb")
        _record_hook_entries(integration, "attention", hooks, undo=undo)
        return undo.pop_all().close


def install_qwen_moe_hybrid_gdn_guard(
    *,
    model_classes: Iterable[type[Any]] | None = None,
    causal_lm_classes: Iterable[type[Any]] | None = None,
    allow_unbound_linear_attention: bool = False,
) -> Callable[[], None]:
    """Enforce hybrid-GDN fail-closed rejection across all runtime integration plans.

    Wraps ``__init__`` and ``forward`` on discovered Qwen MoE backbone models
    and CausalLM/ConditionalGeneration wrappers so hybrid GDN models with
    unbound ``linear_attention_layers`` are rejected at both construction and
    forward under every Ascend rollout plan unless
    ``allow_unbound_linear_attention=True`` is explicitly opted in.
    """

    resolved_models = (
        discover_qwen_moe_model_classes() if model_classes is None else tuple(model_classes)
    )
    resolved_lms = (
        discover_qwen_moe_causal_lm_classes()
        if causal_lm_classes is None
        else tuple(causal_lm_classes)
    )
    resolved = tuple(dict.fromkeys((*resolved_models, *resolved_lms)))
    if not resolved:
        return lambda: None

    with BestEffortUndoStack(label="Qwen MoE hybrid GDN guard restore") as undo:
        for cls in resolved:
            owned_init = "__init__" in vars(cls)
            original_init = cls.__init__
            init_already_owned = _MOE_GDN_GUARD_INIT_MARKER in vars(cls) or getattr(
                vars(cls).get("__init__"), "_rlk_moe_gdn_guard_init", False
            )
            init_inherited_same = (
                not owned_init
                and getattr(original_init, "_rlk_moe_gdn_guard_init", False)
                and getattr(original_init, "_rlk_moe_gdn_guard_policy", None)
                == allow_unbound_linear_attention
            )
            if not init_already_owned and not init_inherited_same:

                def wrapped_init(
                    instance: Any,
                    *args: Any,
                    _original_init: Any = original_init,
                    _allow_unbound: bool = allow_unbound_linear_attention,
                    **kwargs: Any,
                ) -> None:
                    _original_init(instance, *args, **kwargs)
                    _require_no_unbound_linear_attention(
                        instance, allow_unbound_linear_attention=_allow_unbound
                    )

                wrapped_init._rlk_moe_gdn_guard_init = True  # type: ignore[attr-defined]
                wrapped_init._rlk_moe_gdn_guard_policy = (  # type: ignore[attr-defined]
                    allow_unbound_linear_attention
                )
                patch_class_attr_transactional(
                    undo,
                    cls,
                    "__init__",
                    wrapped_init,
                    marker=_MOE_GDN_GUARD_INIT_MARKER,
                    marker_value=original_init,
                )

            if hasattr(cls, "forward"):
                owned_fwd = "forward" in vars(cls)
                original_fwd = cls.forward
                fwd_already_owned = _MOE_GDN_GUARD_FWD_MARKER in vars(cls) or getattr(
                    vars(cls).get("forward"), "_rlk_moe_gdn_guard_fwd", False
                )
                fwd_inherited_same = (
                    not owned_fwd
                    and getattr(original_fwd, "_rlk_moe_gdn_guard_fwd", False)
                    and getattr(original_fwd, "_rlk_moe_gdn_guard_policy", None)
                    == allow_unbound_linear_attention
                )
                if not fwd_already_owned and not fwd_inherited_same:

                    def wrapped_fwd(
                        instance: Any,
                        *args: Any,
                        _original_fwd: Any = original_fwd,
                        _allow_unbound: bool = allow_unbound_linear_attention,
                        **kwargs: Any,
                    ) -> Any:
                        _require_no_unbound_linear_attention(
                            instance, allow_unbound_linear_attention=_allow_unbound
                        )
                        return _original_fwd(instance, *args, **kwargs)

                    wrapped_fwd._rlk_moe_gdn_guard_fwd = True  # type: ignore[attr-defined]
                    wrapped_fwd._rlk_moe_gdn_guard_policy = (  # type: ignore[attr-defined]
                        allow_unbound_linear_attention
                    )
                    patch_class_attr_transactional(
                        undo,
                        cls,
                        "forward",
                        wrapped_fwd,
                        marker=_MOE_GDN_GUARD_FWD_MARKER,
                        marker_value=original_fwd,
                    )
        return undo.pop_all().close


def install_qwen_moe_ascend_block_norm(
    integration: VllmIntegration,
    *,
    model_classes: Iterable[type[Any]] | None = None,
    bind_fn: Callable[[Any], None] | None = None,
    allow_unbound_linear_attention: bool = False,
) -> Callable[[], None]:
    """Bind Qwen3 / Qwen3.5 / Qwen3.6 MoE decoder RMSNorms and guard hybrid GDN.

    Enforces fail-closed rejection of unbound ``linear_attention_layers`` both
    at model instantiation (``__init__``) and in production ``forward()`` unless
    ``allow_unbound_linear_attention=True`` is explicitly requested.
    """

    resolved = tuple(
        dict.fromkeys(
            discover_qwen_moe_model_classes() if model_classes is None else model_classes
        )
    )
    if not resolved:
        return lambda: None

    from rl_engine.integrations.common.ascend_block_norm import install

    def default_bind(instance: Any) -> None:
        bind_moe_rollout_block_norm(
            instance, allow_unbound_linear_attention=allow_unbound_linear_attention
        )

    custom_bind = bind_fn is not None
    target_bind = default_bind if bind_fn is None else bind_fn

    def guarded_bind(instance: Any) -> None:
        _require_no_unbound_linear_attention(
            instance, allow_unbound_linear_attention=allow_unbound_linear_attention
        )
        if custom_bind:
            backbone = _resolve_moe_backbone(instance)
            layers = getattr(backbone, "layers", None)
            layer_ids = tuple(id(layer) for layer in layers) if layers is not None else ()
            sig = (layer_ids, id(getattr(backbone, "norm", None)))
            if getattr(instance, _MOE_ASCEND_BLOCK_NORM_BOUND_ATTR, None) == sig:
                return
            target_bind(instance)
            setattr(instance, _MOE_ASCEND_BLOCK_NORM_BOUND_ATTR, sig)
            return
        # Incremental per-norm binding: always re-scans layer list and norm so
        # layers appended or norms replaced after super().__init__() are bound
        # while already-bound individual norms are skipped without double-wrapping.
        target_bind(instance)
        setattr(instance, _MOE_ASCEND_BLOCK_NORM_BOUND_ATTR, True)

    hooks: list[str] = []
    with BestEffortUndoStack(label="Qwen MoE Ascend block norm restore") as undo:
        for cls in resolved:
            owned_init_fn = vars(cls).get("__init__")
            already_owned_same_policy = (
                owned_init_fn is not None
                and getattr(owned_init_fn, "_rlk_moe_block_norm_bind", None) is not None
                and getattr(owned_init_fn, "_rlk_moe_block_norm_policy", None)
                == allow_unbound_linear_attention
            )
            inherited_same_bind = (
                "__init__" not in vars(cls)
                and getattr(cls.__init__, "_rlk_moe_block_norm_bind", None) is guarded_bind
            )
            if not already_owned_same_policy and not inherited_same_bind:
                restore_init = install(cls, guarded_bind)
                registered = False
                try:
                    undo.callback(restore_init)
                    registered = True
                    cls.__init__._rlk_moe_block_norm_bind = (  # type: ignore[attr-defined]
                        guarded_bind
                    )
                    cls.__init__._rlk_moe_block_norm_policy = (  # type: ignore[attr-defined]
                        allow_unbound_linear_attention
                    )
                except BaseException as exc:
                    if not registered:
                        try:
                            restore_init()
                        except BaseException as cleanup_exc:
                            _attach_cleanup_errors(
                                exc,
                                (cleanup_exc,),
                                label="Qwen MoE Ascend block norm restore",
                            )
                    raise
            if hasattr(cls, "forward"):
                owned_fwd = "forward" in vars(cls)
                original_fwd = cls.forward
                fwd_already_owned = _MOE_MODEL_FWD_PATCH_MARKER in vars(cls) or getattr(
                    vars(cls).get("forward"), "_rlk_moe_model_fwd", False
                )
                fwd_inherited_same = (
                    not owned_fwd
                    and getattr(original_fwd, "_rlk_moe_model_fwd", False)
                    and getattr(original_fwd, "_rlk_moe_model_fwd_policy", None)
                    == allow_unbound_linear_attention
                )
                if not fwd_already_owned and not fwd_inherited_same:

                    def wrapped_fwd(
                        instance: Any,
                        *args: Any,
                        _original_fwd: Any = original_fwd,
                        _allow_unbound: bool = allow_unbound_linear_attention,
                        **kwargs: Any,
                    ) -> Any:
                        _require_no_unbound_linear_attention(
                            instance, allow_unbound_linear_attention=_allow_unbound
                        )
                        return _original_fwd(instance, *args, **kwargs)

                    wrapped_fwd._rlk_moe_model_fwd = True  # type: ignore[attr-defined]
                    wrapped_fwd._rlk_moe_model_fwd_policy = (  # type: ignore[attr-defined]
                        allow_unbound_linear_attention
                    )
                    patch_class_attr_transactional(
                        undo,
                        cls,
                        "forward",
                        wrapped_fwd,
                        marker=_MOE_MODEL_FWD_PATCH_MARKER,
                        marker_value=original_fwd,
                    )
            hooks.append(f"{cls.__module__}.{cls.__name__}.ascend_block_norm")
        _record_hook_entries(integration, "attention", hooks, undo=undo)
        return undo.pop_all().close


def _iter_model_submodules(model: Any) -> list[Any]:
    if hasattr(model, "modules") and callable(model.modules):
        return list(model.modules())
    visited: list[Any] = []
    seen: set[int] = set()
    stack: list[Any] = [model]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        visited.append(cur)
        for attr in ("language_model", "model", "lm_head", "self_attn", "qkv_proj", "o_proj"):
            child = getattr(cur, attr, None)
            if child is not None:
                stack.append(child)
        layers = getattr(cur, "layers", None)
        if isinstance(layers, (list, tuple)):
            stack.extend(layers)
    return visited


def assert_qwen_moe_rollout_hooks_active(
    integration: VllmIntegration,
    *,
    model: Any | None = None,
    require_moe_ffn: bool = True,
    require_attention_projections: bool = True,
    require_lm_head: bool = True,
    allow_unbound_linear_attention: bool = False,
) -> dict[str, Any]:
    """Verify that MoE block, attention projection, and LM-head hooks actually hit.

    Prevents silent fallback when a target vLLM-Ascend build renames Qwen3.6
    model classes so dynamic discovery skips patching. For hybrid models with
    linear-attention (GDN) layers, fails closed when unbound GDN layers are
    present unless ``allow_unbound_linear_attention=True`` is explicitly set.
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
        modules = _iter_model_submodules(model)
        for sub in modules:
            marker = getattr(sub, STRICT_PROJECTION_MARKER, None)
            if marker == "qkv":
                summary["marked_qkv_projections"] += 1
            elif marker == "o_proj":
                summary["marked_o_projections"] += 1
            elif marker == "lm_head":
                summary["marked_lm_heads"] += 1

        unbound_linear = list(_find_unbound_linear_attention_layers(model))

        if unbound_linear:
            summary["unbound_linear_attention_layers"] = tuple(unbound_linear)
            if require_attention_projections and not allow_unbound_linear_attention:
                failures.append(
                    f"model has {len(unbound_linear)} unbound hybrid linear-attention "
                    f"(GDN) layers {tuple(unbound_linear)}; pass "
                    "allow_unbound_linear_attention=True for selective full-attention/MoE "
                    "validation"
                )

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
    "bind_moe_rollout_block_norm",
    "bind_moe_rollout_qk",
    "discover_qwen_moe_attention_classes",
    "discover_qwen_moe_block_classes",
    "discover_qwen_moe_causal_lm_classes",
    "discover_qwen_moe_model_classes",
    "discover_qwen_moe_quant_method_classes",
    "extract_qwen3_moe_weights",
    "install_qwen_moe_ascend_attention",
    "install_qwen_moe_ascend_block_norm",
    "install_qwen_moe_ascend_qk",
    "install_qwen_moe_hybrid_gdn_guard",
    "invalidate_qwen_moe_weight_cache",
    "pairwise_combine_slots",
    "patch_qwen_moe_attention_projections",
    "patch_qwen_moe_compute_logits",
    "patch_qwen_moe_ffn",
    "patch_qwen_moe_weight_loading",
    "route_tokens_deterministic",
]
