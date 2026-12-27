# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Native AReaL numerics-backend integration for Megatron training workers.

Implements AReaL's ``areal.megatron_numerics_backends`` plugin protocol without
importing ``areal`` or ``megatron`` at module import time.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
from torch.autograd.function import once_differentiable

from rl_engine.integrations.engines.train.megatron.runtime import (
    _module_skips_bias_add,
    _normalize_optional_bias,
    prepare_megatron_install,
    strict_tp_lm_head_logits,
)
from rl_engine.integrations.orchestrators.areal.config import (
    NUMERICS_BACKEND_NAME,
    ArealConfig,
    check_vocab_layout,
)
from rl_engine.integrations.orchestrators.areal.install import (
    assert_installation_ready,
    install_from_config,
)
from rl_engine.runtime.groups import OperatorGroup

_MISSING = object()

#: mbridge extra arguments ``configure`` may set, restored when startup fails.
_MANAGED_BRIDGE_ARGS = ("sequence_parallel", "apply_rope_fusion")

_LOGP_HOOK_ID = "rl_engine.integrations.orchestrators.areal.backend:ChunkedLMHeadAdapter"
_LM_HEAD_BACKEND_ID = "rlkernel.det_gemm.lm_head.v1"


def _chunked_output_type() -> type[Any]:
    """Lazily import AReaL's ``ChunkedLMHeadOutput`` return type."""
    try:
        module = importlib.import_module("areal.models.mcore.vocab_parallel_head")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "ChunkedLMHeadAdapter requires AReaL's "
            "'areal.models.mcore.vocab_parallel_head.ChunkedLMHeadOutput'"
        ) from exc
    output_type = getattr(module, "ChunkedLMHeadOutput", None)
    if output_type is None:
        raise RuntimeError(
            "areal.models.mcore.vocab_parallel_head does not define ChunkedLMHeadOutput"
        )
    return output_type


@dataclass(frozen=True)
class _ArealTokenLayout:
    world_size: int = 1
    rank: int = 0
    layout: str = "single"


@dataclass(frozen=True)
class _ArealVocabPartition:
    local_start: int
    local_size: int
    real_size: int
    padded_size: int


@dataclass(frozen=True)
class _ArealProjection:
    weight: torch.Tensor
    bias: torch.Tensor | None = None


@dataclass(frozen=True)
class _ArealLogpContext:
    hidden: torch.Tensor
    projection: _ArealProjection
    vocab_partition: _ArealVocabPartition
    reuse_local_logits: bool = True
    local_logits: torch.Tensor | None = None


@dataclass(frozen=True)
class ArealLogpRequest:
    """Structural request routed through ``MegatronIntegration.execute('logp', ...)``."""

    logits: torch.Tensor
    target_ids: torch.Tensor
    context: Any
    tensor_parallel_group: Any = None
    token_layout: Any = field(default_factory=_ArealTokenLayout)
    temperature: float | None = None
    with_entropy: bool = True
    with_entropy_grad: bool = False
    log_prob_keep_mask: torch.Tensor | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


def _group_plan(integration: Any) -> Any:
    """The integration's group plan, or None when it routes by module."""
    return getattr(getattr(integration, "plan", None), "group_plan", None)


def _native_unavailable(*_args: Any, **_kwargs: Any) -> Any:
    raise RuntimeError("RL-Kernel AReaL LM-head logp route has no native fallback")


def _unwrap_model(model: Any) -> Any:
    try:
        registry = importlib.import_module("areal.models.mcore.registry")
    except ImportError:
        registry = None
    unwrap = getattr(registry, "unwrap_to_gpt_model", None)
    if callable(unwrap):
        return unwrap(model)

    pending = [model]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if getattr(current, "output_layer", None) is not None:
            return current
        pending.extend((getattr(current, "language_model", None), getattr(current, "module", None)))
    raise RuntimeError("strict RL-Kernel AReaL backend requires model.output_layer")


def _resolve_mcore_config(engine: Any, engine_cfg: Any) -> Any:
    for container, attr in (
        (engine_cfg, "megatron"),
        (engine_cfg, "mcore"),
        (engine_cfg, "mcore_config"),
        (engine, "mcore_config"),
        (engine, "megatron_config"),
    ):
        candidate = getattr(container, attr, None)
        if candidate is not None:
            return candidate
    return engine_cfg


def _resolve_parallel_strategy(engine: Any, engine_cfg: Any) -> Any:
    strategy = getattr(engine, "parallel_strategy", None)
    if strategy is not None:
        return strategy
    return getattr(engine_cfg, "parallel_strategy", None)


def _resolve_pp_size(parallel_strategy: Any, tf_config: Any) -> int:
    candidates = (
        getattr(parallel_strategy, "pipeline_parallel_size", None),
        getattr(tf_config, "pipeline_model_parallel_size", None),
    )
    values = [int(value) for value in candidates if value is not None]
    return max(values, default=1)


def _resolve_tp_size(parallel_strategy: Any, tf_config: Any) -> int:
    candidates = (
        getattr(parallel_strategy, "tensor_parallel_size", None),
        getattr(parallel_strategy, "tensor_model_parallel_size", None),
        getattr(tf_config, "tensor_model_parallel_size", None),
    )
    values = [int(value) for value in candidates if value is not None]
    return max(values, default=1)


def _output_layer_sequence_parallel(output_layer: Any) -> bool:
    if output_layer is None:
        return False
    config = getattr(output_layer, "config", None)
    return bool(getattr(output_layer, "sequence_parallel", False)) or bool(
        getattr(config, "sequence_parallel", False)
    )


def _resolve_tp_group(output_layer: Any) -> Any | None:
    tp_group = getattr(output_layer, "tp_group", None)
    if tp_group is None:
        tp_group = getattr(output_layer, "_tp_group", None)
    if tp_group is not None:
        return tp_group
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        try:
            from megatron.core import parallel_state

            return parallel_state.get_tensor_model_parallel_group()
        except (ImportError, AssertionError, AttributeError, RuntimeError):
            return None
    return None


def _tp_coordinates(tp_group: Any) -> tuple[int, int]:
    if tp_group is not None and hasattr(tp_group, "rank") and hasattr(tp_group, "size"):
        return int(tp_group.rank()), int(tp_group.size())
    if tp_group is None:
        return 0, 1
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        raise RuntimeError("strict TP LM-head execution requires initialized torch.distributed")
    return (
        int(torch.distributed.get_rank(group=tp_group)),
        int(torch.distributed.get_world_size(group=tp_group)),
    )


def _resolve_token_layout() -> _ArealTokenLayout:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        try:
            from megatron.core import parallel_state

            cp_world = int(parallel_state.get_context_parallel_world_size())
            cp_rank = int(parallel_state.get_context_parallel_rank())
            if cp_world > 1:
                return _ArealTokenLayout(world_size=cp_world, rank=cp_rank, layout="zigzag")
        except (ImportError, AssertionError, AttributeError, RuntimeError):
            pass
    return _ArealTokenLayout()


def _positive_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite positive float, got {value!r}")
    try:
        scalar = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite positive float, got {value!r}") from exc
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be a finite positive float, got {value!r}")
    return scalar


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def set_rope_fusion(engine: Any, tf_config: Any, enabled: bool) -> Any:
    """Build the model with or without Transformer Engine's fused RoPE.

    mbridge rebuilds its config from the extra arguments, so the choice goes there
    too; otherwise the model would be built from a config that never saw it.
    """
    bridge = getattr(engine, "bridge", None)
    set_extra_args = getattr(bridge, "set_extra_args", None)
    if callable(set_extra_args):
        set_extra_args(apply_rope_fusion=enabled)
        tf_config = getattr(bridge, "config", tf_config)
    if bool(getattr(tf_config, "apply_rope_fusion", False)) != enabled:
        tf_config.apply_rope_fusion = enabled
    if hasattr(engine, "tf_config"):
        engine.tf_config = tf_config
    return tf_config


def require_fused_rope(models: Sequence[Any]) -> None:
    """Refuse models that were built without the fused RoPE they were asked for."""
    from megatron.core.models.common.embeddings import rope_utils

    if getattr(rope_utils, "fused_apply_rotary_pos_emb_thd", None) is None:
        raise RuntimeError("fused RoPE needs Transformer Engine's fused_apply_rotary_pos_emb_thd")
    for model in models:
        if not bool(getattr(_unwrap_model(model).config, "apply_rope_fusion", False)):
            raise RuntimeError("the model was built with apply_rope_fusion=False")


def _configure_engine(engine: Any, tf_config: Any, config: ArealConfig) -> Any:
    """Refuse what the enabled groups cannot run on, and set what they need.

    Strict enables every group, so it has every requirement. Relaxed has the ones of
    its groups: G4 replaces the LM head; G2 to G5 replace modules whose sequence
    parallel path they do not implement; G1 replaces the unfused RoPE.
    """
    who = f"{config.mode} RL-Kernel AReaL backend"
    engine_cfg = getattr(engine, "config", None)
    mcore_cfg = _resolve_mcore_config(engine, engine_cfg)
    parallel_strategy = _resolve_parallel_strategy(engine, engine_cfg)

    if bool(getattr(engine_cfg, "is_critic", False)):
        raise RuntimeError(f"{who} does not support critic models")
    if bool(getattr(engine, "enable_tree_training", False)) or bool(
        getattr(engine_cfg, "enable_tree_training", False)
    ):
        raise RuntimeError(f"{who} does not support tree training")
    if config.replaces_lm_head:
        if not bool(getattr(mcore_cfg, "enable_chunked_logits", False)):
            raise RuntimeError(f"{who} requires enable_chunked_logits=True")
        raw_chunk_size = getattr(mcore_cfg, "lm_head_loss_chunk_size", 0)
        if isinstance(raw_chunk_size, bool) or int(raw_chunk_size or 0) <= 0:
            raise RuntimeError(f"{who} requires lm_head_loss_chunk_size > 0")
        if bool(getattr(mcore_cfg, "entropy_requires_grad", False)):
            raise RuntimeError(f"{who} does not support entropy_requires_grad=True")
        if bool(getattr(mcore_cfg, "enable_fp32_lm_head", False)):
            raise RuntimeError(f"{who} requires BF16 LM head (enable_fp32_lm_head=False)")
    if bool(getattr(mcore_cfg, "enable_mtp", False)) or bool(
        getattr(mcore_cfg, "enable_mtp_training", False)
    ):
        raise RuntimeError(f"{who} does not support MTP")
    if _resolve_pp_size(parallel_strategy, tf_config) > 1:
        raise RuntimeError(f"{who} does not support pipeline parallelism (PP > 1)")

    effective_tf = tf_config
    if any(
        config.group_enabled(group)
        for group in (OperatorGroup.G2, OperatorGroup.G3, OperatorGroup.G4, OperatorGroup.G5)
    ):
        effective_tf = _disable_sequence_parallel(
            engine, tf_config, mcore_cfg, _resolve_tp_size(parallel_strategy, tf_config), who
        )
    if config.native_rope_fusion:
        effective_tf = set_rope_fusion(engine, effective_tf, True)
    elif config.plan.uses_group_routing and config.group_enabled(OperatorGroup.G1):
        if bool(getattr(effective_tf, "apply_rope_fusion", False)):
            effective_tf = set_rope_fusion(engine, effective_tf, False)
    return effective_tf


def _disable_sequence_parallel(
    engine: Any, tf_config: Any, mcore_cfg: Any, tp_size: int, who: str
) -> Any:
    bridge_cls = getattr(engine, "bridge_cls", None)
    if bridge_cls is None:
        bridge_cls = getattr(mcore_cfg, "bridge_type", None)
    if bridge_cls is None:
        bridge_cls = "mbridge"

    if bridge_cls == "megatron-bridge" and tp_size > 1:
        raise RuntimeError(f"{who} does not support megatron-bridge with TP > 1")
    effective_tf = tf_config
    if bridge_cls == "mbridge":
        bridge = getattr(engine, "bridge", None)
        set_extra_args = getattr(bridge, "set_extra_args", None)
        if callable(set_extra_args):
            set_extra_args(sequence_parallel=False)
            effective_tf = getattr(bridge, "config", tf_config)

    if bool(getattr(effective_tf, "sequence_parallel", False)):
        raise RuntimeError(f"{who} does not support sequence_parallel=True")
    if hasattr(engine, "tf_config"):
        engine.tf_config = effective_tf
    return effective_tf


def _validate_output_layer(output_layer: Any, weight: Any) -> torch.Tensor:
    if output_layer is None:
        raise RuntimeError("strict RL-Kernel AReaL backend requires model.output_layer")
    if _output_layer_sequence_parallel(output_layer):
        raise RuntimeError(
            "strict RL-Kernel AReaL output_layer does not support sequence_parallel=True"
        )
    if bool(getattr(output_layer, "gather_output", False)):
        raise RuntimeError(
            "strict RL-Kernel AReaL output_layer does not support gather_output=True"
        )
    if not bool(getattr(output_layer, "chunked_loss_supported", False)):
        raise RuntimeError(
            "strict RL-Kernel AReaL output_layer must report chunked_loss_supported=True"
        )
    layer_cfg = getattr(output_layer, "config", None)
    if bool(getattr(layer_cfg, "defer_embedding_wgrad_compute", False)):
        raise RuntimeError(
            "strict RL-Kernel AReaL output_layer does not support defer_embedding_wgrad_compute"
        )
    if not isinstance(weight, torch.Tensor):
        raise RuntimeError("strict RL-Kernel AReaL output_layer must expose a tensor weight")
    if weight.ndim != 2:
        raise RuntimeError(
            f"strict RL-Kernel AReaL output_layer weight must be 2-D, got {tuple(weight.shape)}"
        )
    if weight.dtype != torch.bfloat16:
        raise RuntimeError(
            f"strict RL-Kernel AReaL output_layer weight must be bfloat16, got {weight.dtype}"
        )
    return weight


@dataclass(frozen=True)
class _ChunkedLogpSettings:
    chunk_size: int
    temperature: float
    tp_group: Any
    tp_rank: int
    tp_world: int
    partition: _ArealVocabPartition
    token_layout: _ArealTokenLayout
    deterministic_collectives: bool = True


def _project_chunk(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    labels: torch.Tensor,
    settings: _ChunkedLogpSettings,
    *,
    with_entropy: bool,
) -> tuple[torch.Tensor, ArealLogpRequest]:
    # G4 without G5 keeps the native TP reduction of the hidden gradient.
    collectives = {} if settings.deterministic_collectives else {"deterministic_collectives": False}
    raw_logits = strict_tp_lm_head_logits(hidden, weight, bias, settings.tp_group, **collectives)
    temperature = settings.temperature
    logits = (
        raw_logits if temperature == 1.0 else (raw_logits.float() / temperature).to(torch.bfloat16)
    )
    partition = settings.partition
    request = ArealLogpRequest(
        logits=logits,
        target_ids=labels.to(dtype=torch.long),
        context=_ArealLogpContext(
            hidden=hidden,
            projection=_ArealProjection(weight=weight, bias=bias),
            vocab_partition=partition,
            local_logits=logits,
        ),
        tensor_parallel_group=settings.tp_group,
        token_layout=settings.token_layout,
        temperature=temperature,
        with_entropy=with_entropy,
        metadata={
            "complete_sampling_support": True,
            "logits_are_temperature_scaled": True,
            "tp_rank": settings.tp_rank,
            "tp_world_size": settings.tp_world,
            "real_vocab_size": partition.real_size,
            "padded_vocab_size": partition.padded_size,
        },
    )
    return raw_logits, request


class _ChunkedStrictLogpFn(torch.autograd.Function):
    """Save projection inputs once and recompute only one chunk of logits at a time."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        labels: torch.Tensor,
        settings: _ChunkedLogpSettings,
        integration: Any,
    ) -> tuple[torch.Tensor, ...]:
        outputs = tuple(hidden.new_zeros(labels.shape, dtype=torch.float32) for _ in range(6))
        logprobs, entropy, *telemetry = outputs
        ctx.save_for_backward(hidden, weight, bias, labels)
        ctx.settings = settings
        ctx.grouped = _group_plan(integration) is not None
        ctx.mark_non_differentiable(entropy, *telemetry)
        ctx.set_materialize_grads(False)

        for start in range(0, labels.numel(), settings.chunk_size):
            end = start + settings.chunk_size
            active = labels[start:end] != -100
            if not active.any().item():
                continue
            raw_logits, request = _project_chunk(
                hidden[start:end][active],
                weight,
                bias,
                labels[start:end][active],
                settings,
                with_entropy=True,
            )
            if ctx.grouped:
                integration.record_group_execution(OperatorGroup.G4, "lm_head", _LM_HEAD_BACKEND_ID)
            result = integration.execute("logp", _native_unavailable, request)
            if not isinstance(result.entropy, torch.Tensor):
                raise RuntimeError("strict AReaL logp operator did not return entropy")
            logprobs[start:end][active] = result.logp.reshape(-1).float()
            entropy[start:end][active] = result.entropy.reshape(-1).float()
            shard = raw_logits.float()
            for output, values in zip(
                telemetry,
                (
                    shard.amin(dim=-1),
                    shard.amax(dim=-1),
                    shard.mean(dim=-1),
                    torch.linalg.vector_norm(shard, dim=-1),
                ),
                strict=True,
            ):
                output[start:end][active] = values
            del raw_logits, request, result, shard

            # Keep the same registered operator for recomputation without recording another call.
            if any(ctx.needs_input_grad[:3]) and not hasattr(ctx, "logp_operator"):
                ctx.logp_operator = integration._rl_kernel_operators["logp"]

        return outputs

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any, grad_logprobs: torch.Tensor | None, *_grad_metrics: Any
    ) -> tuple[torch.Tensor | None, ...]:
        if grad_logprobs is None:
            return (None,) * 6

        hidden, weight, bias, labels = ctx.saved_tensors
        settings = ctx.settings
        need_hidden, need_weight, need_bias = ctx.needs_input_grad[:3]
        grad_hidden = torch.zeros_like(hidden) if need_hidden else None
        grad_weight = torch.zeros_like(weight, dtype=torch.float32) if need_weight else None
        grad_bias = torch.zeros_like(bias, dtype=torch.float32) if need_bias else None
        weight = weight.detach().requires_grad_(need_weight)
        bias = None if bias is None else bias.detach().requires_grad_(need_bias)

        for start in range(0, labels.numel(), settings.chunk_size):
            end = start + settings.chunk_size
            active = labels[start:end] != -100
            if not active.any().item():
                continue

            hidden_chunk = hidden[start:end][active].detach().requires_grad_(need_hidden)
            inputs = (hidden_chunk, weight, bias)
            with torch.enable_grad():
                raw_logits, request = _project_chunk(
                    hidden_chunk,
                    weight,
                    bias,
                    labels[start:end][active],
                    settings,
                    with_entropy=False,
                )
                logp = ctx.logp_operator(request).logp.reshape(-1).float()
                gradients = iter(
                    torch.autograd.grad(
                        logp,
                        tuple(
                            tensor
                            for tensor in inputs
                            if tensor is not None and tensor.requires_grad
                        ),
                        grad_logprobs[start:end][active],
                    )
                )
            del raw_logits, request, logp

            if grad_hidden is not None:
                grad_hidden[start:end][active] = next(gradients)
            if grad_weight is not None:
                grad_weight.add_(next(gradients).float())
            if grad_bias is not None:
                grad_bias.add_(next(gradients).float())
            del gradients

        return (
            grad_hidden,
            None if grad_weight is None else grad_weight.to(weight.dtype),
            None if grad_bias is None or bias is None else grad_bias.to(bias.dtype),
            None,
            None,
            None,
        )


class ChunkedLMHeadAdapter:
    """Chunked LM-head logprobs, metric entropy, and vocab telemetry adapter."""

    def __init__(
        self,
        integration: Any,
        real_vocab_size: int | None = None,
        padded_vocab_size: int | None = None,
    ) -> None:
        if integration is None or not callable(getattr(integration, "execute", None)):
            raise RuntimeError("ChunkedLMHeadAdapter requires an active integration")
        self._integration = integration
        self.real_vocab_size = real_vocab_size
        self.padded_vocab_size = padded_vocab_size

    def __call__(
        self,
        output_layer: Any,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        *,
        temperature: float,
        chunk_size: int,
        logit_scale: float = 1.0,
    ) -> Any:
        if not isinstance(hidden_states, torch.Tensor) or not isinstance(weight, torch.Tensor):
            raise TypeError("hidden_states and weight must be torch.Tensor instances")
        if not isinstance(labels, torch.Tensor):
            raise TypeError("labels must be a torch.Tensor")
        if hidden_states.ndim < 2:
            raise ValueError(
                f"hidden_states must have at least 2 dimensions, got {tuple(hidden_states.shape)}"
            )
        if weight.ndim != 2:
            raise ValueError(f"weight must be 2-D [local_vocab, hidden], got {tuple(weight.shape)}")
        if labels.is_floating_point() or labels.is_complex() or labels.dtype == torch.bool:
            raise TypeError(f"labels must use an integer dtype, got {labels.dtype}")

        hidden_dim = int(hidden_states.shape[-1])
        if hidden_dim != int(weight.shape[1]):
            raise ValueError(
                f"hidden_states width {hidden_dim} does not match weight width {weight.shape[1]}"
            )
        hidden_2d = hidden_states.reshape(-1, hidden_dim)
        labels_1d = labels.reshape(-1)
        if int(hidden_2d.shape[0]) != int(labels_1d.shape[0]):
            raise ValueError(
                f"hidden_states token count {hidden_2d.shape[0]} does not match "
                f"labels token count {labels_1d.shape[0]}"
            )
        if labels_1d.device != hidden_2d.device or weight.device != hidden_2d.device:
            raise ValueError("hidden_states, weight, and labels must share the same device")

        temp_value = _positive_finite_float(temperature, "temperature")
        if _positive_finite_float(logit_scale, "logit_scale") != 1.0:
            raise ValueError(
                "strict chunked LM head requires logit_scale=1.0 to preserve projection "
                "rounding and bias semantics"
            )
        chunk_len_limit = _positive_int(chunk_size, "chunk_size")

        if _output_layer_sequence_parallel(output_layer):
            raise RuntimeError("strict chunked LM head does not support sequence_parallel=True")
        if bool(getattr(output_layer, "gather_output", False)):
            raise RuntimeError("strict chunked LM head does not support gather_output=True")

        tp_group = _resolve_tp_group(output_layer)
        tp_rank, tp_world = _tp_coordinates(tp_group)
        local_vocab = int(weight.shape[0])
        padded_vocab_size = (
            local_vocab * tp_world
            if self.padded_vocab_size is None
            else int(self.padded_vocab_size)
        )
        if padded_vocab_size != local_vocab * tp_world:
            raise RuntimeError(
                f"padded_vocab_size={padded_vocab_size} does not match "
                f"local_vocab * tp_world={local_vocab * tp_world}"
            )
        real_vocab_size = (
            padded_vocab_size if self.real_vocab_size is None else int(self.real_vocab_size)
        )
        if not 0 < real_vocab_size <= padded_vocab_size:
            raise ValueError(
                f"real_vocab_size={real_vocab_size} must be in [1, {padded_vocab_size}]"
            )

        bias = _normalize_optional_bias(getattr(output_layer, "bias", None))
        if _module_skips_bias_add(output_layer):
            bias = None
        if bias is not None and (
            not isinstance(bias, torch.Tensor) or bias.device != hidden_2d.device
        ):
            raise ValueError("output_layer bias must be None or a tensor on the hidden device")

        invalid = ((labels_1d < 0) & (labels_1d != -100)) | (labels_1d >= real_vocab_size)
        if invalid.any().item():
            raise ValueError(f"labels must be -100 or in [0, {real_vocab_size})")

        group_plan = _group_plan(self._integration)
        settings = _ChunkedLogpSettings(
            deterministic_collectives=(
                group_plan is None or OperatorGroup.G5 in group_plan.enabled_groups
            ),
            chunk_size=chunk_len_limit,
            temperature=temp_value,
            tp_group=tp_group,
            tp_rank=tp_rank,
            tp_world=tp_world,
            partition=_ArealVocabPartition(
                local_start=tp_rank * local_vocab,
                local_size=local_vocab,
                real_size=real_vocab_size,
                padded_size=padded_vocab_size,
            ),
            token_layout=_resolve_token_layout(),
        )
        output_cls = _chunked_output_type()
        return output_cls(
            *_ChunkedStrictLogpFn.apply(
                hidden_2d, weight, bias, labels_1d, settings, self._integration
            )
        )


class AReaLNumericsBackend:
    """AReaL Megatron numerics-backend entry point for RL-Kernel."""

    def __init__(self, options: Mapping[str, Any] | None = None) -> None:
        if options is not None and not isinstance(options, Mapping):
            raise TypeError("options must be a mapping or None")
        self.options: Mapping[str, Any] = dict(options) if options is not None else {}
        self._config = ArealConfig.from_mapping(self.options)
        self._integration: Any = None
        self._tf_config: Any = None
        self._built_checked = False
        self._output_layer: Any = None
        self._weight_shape: tuple[int, ...] | None = None
        self._prepared_install: Any = None
        self._startup_state: list[tuple[Any, dict[str, Any]]] = []
        self._startup_bridge_args: tuple[dict[str, Any], dict[str, Any]] | None = None

    def configure(self, engine: Any, tf_config: Any) -> Any:
        if self._prepared_install is not None:
            raise RuntimeError("AReaL backend startup is already in progress")
        self._built_checked = False
        self._output_layer = None
        self._weight_shape = None
        self._integration = None

        try:
            if self._config.installs_kernels:
                bridge = getattr(engine, "bridge", None)
                extra_args = getattr(bridge, "extra_args", None)
                if isinstance(extra_args, dict):
                    self._startup_bridge_args = (
                        extra_args,
                        {name: extra_args.get(name, _MISSING) for name in _MANAGED_BRIDGE_ARGS},
                    )
                objects = (bridge, tf_config, getattr(bridge, "config", None))
                seen: set[int] = set()
                self._startup_state = []
                for obj in objects:
                    if obj is not None and hasattr(obj, "__dict__") and id(obj) not in seen:
                        seen.add(id(obj))
                        self._startup_state.append((obj, dict(vars(obj))))
                engine_had_tf = hasattr(engine, "tf_config")
                engine_tf = getattr(engine, "tf_config", None)
                try:
                    tf_config = _configure_engine(engine, tf_config, self._config)
                finally:
                    self._startup_state = [
                        (
                            obj,
                            {
                                key: state.get(key, _MISSING)
                                for key in set(state) | set(vars(obj))
                                if state.get(key, _MISSING) is not vars(obj).get(key, _MISSING)
                            },
                        )
                        for obj, state in self._startup_state
                    ]
                    self._startup_state.append(
                        (engine, {"tf_config": engine_tf if engine_had_tf else _MISSING})
                    )
            self._tf_config = tf_config
            if not self._config.enabled:
                return tf_config

            if self._config.installs_kernels:
                self._prepared_install = prepare_megatron_install()
            with self._startup_phase():
                self._integration = install_from_config(
                    self._config,
                    args=tf_config,
                    patch_logp_output_layer=False,
                    assert_logp_hook=not self._config.installs_kernels,
                )
        except BaseException:
            self._abort_startup()
            raise
        return tf_config

    def _startup_phase(self) -> Any:
        if self._prepared_install is None:
            return nullcontext(None)
        return self._prepared_install.phase()

    def _abort_startup(self) -> None:
        prepared, self._prepared_install = self._prepared_install, None
        try:
            if prepared is not None:
                prepared.abort()
        finally:
            if self._startup_bridge_args is not None:
                extra_args, originals = self._startup_bridge_args
                for name, value in originals.items():
                    if value is _MISSING:
                        extra_args.pop(name, None)
                    else:
                        extra_args[name] = value
                self._startup_bridge_args = None
            for obj, state in reversed(self._startup_state):
                for key, value in state.items():
                    if value is _MISSING:
                        if hasattr(obj, key):
                            delattr(obj, key)
                    else:
                        setattr(obj, key, value)
            self._startup_state = []
            self._tf_config = None
            self._integration = None
            self._built_checked = False
            self._output_layer = None
            self._weight_shape = None

    def on_model_built(self, engine: Any, models: Sequence[Any]) -> None:
        try:
            with self._startup_phase():
                self._on_model_built(engine, models)
        except BaseException:
            self._abort_startup()
            raise

    def _on_model_built(self, engine: Any, models: Sequence[Any]) -> None:
        if self._config.native_rope_fusion:
            require_fused_rope(models)
        if not self._config.replaces_lm_head:
            self._built_checked = True
            return None

        if not models:
            raise RuntimeError("strict RL-Kernel AReaL backend requires at least one built model")

        first_layer: Any = None
        first_weight: torch.Tensor | None = None
        for model in models:
            gpt_model = _unwrap_model(model)
            output_layer = getattr(gpt_model, "output_layer", None)
            shared_weight = getattr(gpt_model, "shared_embedding_or_output_weight", None)
            output_weight = shared_weight() if callable(shared_weight) else None
            if output_weight is None:
                output_weight = getattr(output_layer, "weight", None)
            weight = _validate_output_layer(output_layer, output_weight)
            if first_layer is None:
                first_layer = output_layer
                first_weight = weight

        self._output_layer = first_layer
        assert first_weight is not None
        self._weight_shape = tuple(first_weight.shape)
        self._built_checked = True
        return None

    def lm_head_logprobs_fn(
        self, engine: Any, default_fn: Callable[..., Any]
    ) -> ChunkedLMHeadAdapter | None:
        try:
            with self._startup_phase() as transaction:
                adapter = self._lm_head_logprobs_fn(engine, default_fn, transaction)
            if self._prepared_install is not None:
                self._prepared_install.commit()
                self._prepared_install = None
            self._startup_state = []
            self._startup_bridge_args = None
            return adapter
        except BaseException:
            self._abort_startup()
            raise

    def _lm_head_logprobs_fn(
        self, engine: Any, default_fn: Callable[..., Any], transaction: Any
    ) -> ChunkedLMHeadAdapter | None:
        del default_fn
        if not self._config.replaces_lm_head:
            return None
        if self._integration is None:
            raise RuntimeError(
                "strict RL-Kernel AReaL backend configure() must succeed before "
                "lm_head_logprobs_fn()"
            )
        if not self._built_checked or self._output_layer is None or self._weight_shape is None:
            raise RuntimeError(
                "strict RL-Kernel AReaL backend on_model_built() must succeed before "
                "lm_head_logprobs_fn()"
            )

        tp_group = _resolve_tp_group(self._output_layer)
        _, tp_world = _tp_coordinates(tp_group)

        cfg_real = self._config.real_vocab_size
        hf_vocab_raw = getattr(getattr(engine, "hf_config", None), "vocab_size", None)
        hf_vocab = int(hf_vocab_raw) if hf_vocab_raw is not None else None
        if hf_vocab is not None and hf_vocab <= 0:
            raise RuntimeError(f"engine.hf_config.vocab_size must be positive, got {hf_vocab}")
        if cfg_real is not None and hf_vocab is not None and cfg_real != hf_vocab:
            raise RuntimeError(
                f"rl_kernel_real_vocab_size={cfg_real} does not match "
                f"engine.hf_config.vocab_size={hf_vocab}"
            )
        real_vocab_size = cfg_real if cfg_real is not None else hf_vocab

        tf_config = (
            self._tf_config if self._tf_config is not None else getattr(engine, "tf_config", None)
        )
        tf_padded_raw = getattr(tf_config, "padded_vocab_size", None)
        tf_padded = int(tf_padded_raw) if tf_padded_raw is not None else None
        cfg_padded = self._config.canonical_vocab_size
        if tf_padded is not None and cfg_padded is not None and tf_padded != cfg_padded:
            raise RuntimeError(
                f"tf_config.padded_vocab_size={tf_padded} does not match "
                f"rl_kernel_canonical_vocab_size={cfg_padded}"
            )

        local_vocab = int(self._weight_shape[0])
        derived_padded = local_vocab * tp_world
        padded_vocab_size = (
            tf_padded
            if tf_padded is not None
            else (cfg_padded if cfg_padded is not None else derived_padded)
        )
        if padded_vocab_size != derived_padded:
            raise RuntimeError(
                f"padded_vocab_size={padded_vocab_size} does not match "
                f"local_vocab * tp_world={derived_padded}"
            )

        check_vocab_layout(real_vocab_size, padded_vocab_size)

        if transaction is None:
            self._integration.record_installed_hook("logp", _LOGP_HOOK_ID)
        else:
            self._integration.record_installed_hook(
                "logp", _LOGP_HOOK_ID, on_rollback=transaction.on_rollback
            )
        # The adapter projects the LM head itself instead of patching Megatron's.
        self._integration.record_group_hook(OperatorGroup.G4, "lm_head", _LOGP_HOOK_ID)
        assert_installation_ready(self._config, self._integration)

        effective_real = real_vocab_size if real_vocab_size is not None else padded_vocab_size
        return ChunkedLMHeadAdapter(
            self._integration,
            real_vocab_size=effective_real,
            padded_vocab_size=padded_vocab_size,
        )


__all__ = [
    "ArealLogpRequest",
    "AReaLNumericsBackend",
    "ChunkedLMHeadAdapter",
    "NUMERICS_BACKEND_NAME",
]
