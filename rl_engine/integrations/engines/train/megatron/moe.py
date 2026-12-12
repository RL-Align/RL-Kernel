# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Megatron training binding for the strict MoE layer (#872 task 25, plan step P4).

Replaces ``megatron.core.transformer.moe.moe_layer.MoELayer.forward`` so training computes
routes, gates, expert outputs and the combine with ``strict_moe.strict_moe_forward``, the
function the vLLM rollout binding calls (``rollout/vllm/moe.py``). Rollout and training then
share the bits of every MoE layer, and the backward is fixed-order: the dispatch gather sums
the K slot gradients in ascending order instead of Megatron's atomic ``scatter_add``
unpermute.

Weights are read from the Megatron modules on every call, so the optimizer's updates and
weight loading need no extra step:

* router: ``layer.router.weight`` ``[E, H]`` (no bias);
* experts: fc1 ``[2F, H]`` per expert (gate rows, then up rows, as in Megatron's GLU split
  and vLLM's ``w13``) and fc2 ``[H, F]``, from ``TEGroupedMLP`` (``linear_fc1.weight{i}``, or
  one grouped ``weight``) or ``SequentialMLP`` (``local_experts[i].linear_fc{1,2}.weight``).
  Per-expert parameters are stacked into ``[E, 2F, H]`` / ``[E, H, F]`` for the grouped GEMM;
  ``torch.stack``'s backward hands each expert its own gradient slice.

R3 follows whichever replay the native router would use, with the gates from
``reference_gates`` (the rollout's arithmetic) on the replayed ids:

* Miles' ``routing_replay_manager`` (Miles-patched Megatron) when it is enabled and the layer
  is not an MTP layer, as in the native top-k. The strict forward selects the router's replay
  stream (the router's forward pre-hook, which the strict path does not run), consumes one
  entry per call through ``get_replay_indices`` (the manager's stage decides forward or
  backward pop), maps all-``-1`` padding rows with ``fill_replay_padding``, runs the manager's
  CI overlap check against the strict route when it is on, and in the ``record`` stage records
  the strict route's ids;
* otherwise Megatron's ``RouterReplay``: ``REPLAY_FORWARD`` and ``REPLAY_BACKWARD``
  (recompute) take the replayed ids, ``RECORD`` records the strict route's ids.

Like the native router, every call consumes or records once; a recompute calls again.

Scope, checked when the layer is built: one rank holds all experts (TP = EP = expert TP =
1), softmax top-k routing without groups, scaling, expert bias, jitter, capacity or forced
balancing, no aux or z loss, no shared experts, no latent projections, BF16 SwiGLU experts
without bias, clamp, offset or GLU interleaving, no FP8/FP4. Anything else raises.

Enabled with ``RL_KERNEL_MEGATRON_STRICT_MOE=1`` (see ``runtime.initialize_from_environment``).
Written against Megatron-core 0.19.
"""

from __future__ import annotations

import functools
import sys
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch

from rl_engine.backends.cuda.moe.strict_moe import strict_moe_forward, strict_moe_provenance
from rl_engine.contracts.moe_hybrid import RouterSpec, reference_route

MOE_HOOK = "megatron.core.transformer.moe.moe_layer.MoELayer.forward"
_PATCH_MARKER = "_rl_kernel_strict_moe_original"
_SPEC_ATTR = "_rl_kernel_strict_moe_spec"
_FULL_EXECUTION = {"route", "expert_compute", "postprocess"}
_LOCK = threading.Lock()


def _is_off(value: Any) -> bool:
    if value is None or value is False:
        return True
    if isinstance(value, (list, tuple)):
        return all(_is_off(v) for v in value)
    if isinstance(value, (int, float)):
        return value == 0
    return False


def _activation_name(config: Any) -> str:
    func = getattr(config, "activation_func", None)
    return getattr(func, "__name__", str(func))


def spec_from_config(config: Any) -> RouterSpec:
    """Router spec from a Megatron ``TransformerConfig``; raises on anything unsupported."""

    problems = []
    if getattr(config, "moe_router_score_function", "softmax") != "softmax":
        problems.append(f"score function {config.moe_router_score_function!r}")
    for knob in (
        "moe_router_num_groups",
        "moe_router_group_topk",
        "moe_router_topk_scaling_factor",
        "moe_router_enable_expert_bias",
        "moe_input_jitter_eps",
        "moe_expert_capacity_factor",
        "moe_expert_rank_capacity_factor",
        "moe_router_force_load_balancing",
        "moe_router_force_biased",
        "moe_aux_loss_coeff",
        "moe_z_loss_coeff",
        "moe_shared_expert_intermediate_size",
        "moe_latent_size",
        "moe_apply_probs_on_input",
        "moe_mlp_glu_interleave_size",
        "activation_func_clamp_value",
        "add_bias_linear",
        "fp8",
        "fp4",
    ):
        value = getattr(config, knob, None)
        if not _is_off(value):
            problems.append(f"{knob}={value!r}")
    gated = getattr(config, "gated_linear_unit", None)
    if not gated or _activation_name(config) != "silu":
        problems.append(
            f"experts must be SwiGLU (gated_linear_unit={gated},"
            f" activation {_activation_name(config)})"
        )
    if not _is_off(getattr(config, "glu_linear_offset", 0.0)):
        problems.append(f"glu_linear_offset={config.glu_linear_offset!r}")
    for knob in (
        "tensor_model_parallel_size",
        "expert_model_parallel_size",
        "expert_tensor_parallel_size",
    ):
        value = getattr(config, knob, None)
        if value not in (None, 1):
            problems.append(f"{knob}={value}")
    if problems:
        raise RuntimeError("strict MoE training binding does not support: " + ", ".join(problems))
    # pre-softmax: softmax over all experts, then top-k, no renormalisation. Otherwise top-k
    # on the logits and a softmax over the K picks, which is the renormalised top-k.
    return RouterSpec(
        num_experts=int(config.num_moe_experts),
        top_k=int(config.moe_router_topk),
        normalize_topk=not bool(getattr(config, "moe_router_pre_softmax", False)),
    )


def _group_size(group: Any) -> int:
    if group is None:
        return 1
    size = getattr(group, "size", None)
    if callable(size):
        return int(size())
    return int(torch.distributed.get_world_size(group))


def check_layer_topology(layer: Any) -> None:
    problems = []
    if getattr(layer, "shared_experts", None) is not None:
        problems.append("shared experts")
    for name in ("ep_group", "attn_tp_group", "tp_group", "tp_ep_group"):
        group = getattr(layer, name, None)
        if group is not None and _group_size(group) != 1:
            problems.append(f"{name} size {_group_size(group)}")
    if int(getattr(layer, "num_local_experts", layer.config.num_moe_experts)) != int(
        layer.config.num_moe_experts
    ):
        problems.append(
            f"{layer.num_local_experts} local experts of {layer.config.num_moe_experts}"
        )
    router = getattr(layer, "router", None)
    if router is None or not isinstance(getattr(router, "weight", None), torch.Tensor):
        problems.append("no router.weight")
    elif getattr(router, "bias", None) is not None:
        problems.append("router bias")
    if problems:
        raise RuntimeError(
            "strict MoE training supports one rank, all experts; got " + ", ".join(problems)
        )


def _grouped_weight(linear: Any, experts: int) -> torch.Tensor:
    """``[E, out, in]`` from a TE GroupedLinear: one grouped parameter, or ``weight{i}``."""

    if getattr(linear, "single_grouped_weight", False):
        weight = linear.weight
        if weight.dim() == 2:
            if weight.shape[0] % experts:
                raise RuntimeError(f"grouped weight {tuple(weight.shape)} is not {experts} experts")
            weight = weight.view(experts, weight.shape[0] // experts, weight.shape[1])
        if weight.dim() != 3 or weight.shape[0] != experts:
            raise RuntimeError(f"grouped weight {tuple(weight.shape)} is not {experts} experts")
        return weight
    num = int(getattr(linear, "num_gemms", experts))
    if num != experts:
        raise RuntimeError(f"grouped linear holds {num} experts, the layer has {experts}")
    return torch.stack([getattr(linear, f"weight{i}") for i in range(experts)])


def expert_weights(experts: Any, num_experts: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(w13 [E, 2F, H], w2 [E, H, F])`` from a Megatron experts module (differentiable)."""

    if hasattr(experts, "local_experts"):  # SequentialMLP
        local = list(experts.local_experts)
        if len(local) != num_experts:
            raise RuntimeError(f"SequentialMLP holds {len(local)} experts, layer has {num_experts}")
        for expert in local:
            for linear in (expert.linear_fc1, expert.linear_fc2):
                if getattr(linear, "bias", None) is not None:
                    raise RuntimeError("strict MoE experts must not have a bias")
        w13 = torch.stack([e.linear_fc1.weight for e in local])
        w2 = torch.stack([e.linear_fc2.weight for e in local])
        return w13, w2
    fc1 = getattr(experts, "linear_fc1", None)
    fc2 = getattr(experts, "linear_fc2", None)
    if fc1 is None or fc2 is None:
        raise RuntimeError(f"unsupported Megatron experts module {type(experts).__name__}")
    return _grouped_weight(fc1, num_experts), _grouped_weight(fc2, num_experts)


def _miles_manager() -> Any:
    """Miles' ``routing_replay_manager`` when it is loaded and enabled, else ``None``."""

    module = sys.modules.get("miles.utils.replay_base")
    manager = getattr(module, "routing_replay_manager", None) if module is not None else None
    return manager if getattr(manager, "enabled", False) else None


@dataclass
class ReplayStep:
    """What one strict MoE call does for R3."""

    source: str  # "miles", "megatron" or "none"
    ids: torch.Tensor | None = None  # replayed ids, padding already mapped
    record: Callable[[torch.Tensor], None] | None = None  # takes the strict route's ids
    check: Callable[[torch.Tensor], None] | None = None  # takes the strict route's ids


def _miles_check(manager: Any, own: torch.Tensor, *, replayed: torch.Tensor) -> None:
    # Miles' CI overlap check (``enable_check_replay_result``), against the strict route.
    manager.check_replay_indices(own, replayed)


def replay_step(layer: Any, tokens: int, spec: RouterSpec) -> ReplayStep:
    """Consume this call's replay entry, in the order the native router would."""

    router = layer.router
    manager = _miles_manager()
    if manager is not None and not getattr(router, "is_mtp_layer", False):
        replay = getattr(router, "routing_replay", None)
        if replay is None:
            raise RuntimeError(
                "Miles routing_replay_manager is enabled but this router registered no replay "
                "stream (it was built while the manager was disabled)"
            )
        manager.set_current(replay)
        raw = manager.get_replay_indices(tokens, spec.top_k)
        if raw is None:  # "record" or "fallthrough": the strict route; record in "record"
            record = manager.record_indices if manager.stage == "record" else None
            return ReplayStep("miles", record=record)
        step = ReplayStep("miles", ids=manager.fill_replay_padding(raw, spec.num_experts))
        if getattr(manager, "enable_check_replay_result", False):
            step.check = functools.partial(_miles_check, manager, replayed=raw)
        return step

    replay = getattr(router, "router_replay", None)
    action = getattr(getattr(replay, "router_replay_action", None), "value", None)
    if replay is None or action is None:
        return ReplayStep("none")
    if action == "record":
        return ReplayStep("megatron", record=replay.record_indices)
    if action == "replay_forward":
        ids = replay.target_topk_idx
    elif action == "replay_backward":
        ids = replay.replay_backward_list.pop(0)
    else:
        raise RuntimeError(f"unknown RouterReplay action {action!r}")
    if ids is None:
        raise RuntimeError(f"RouterReplay action {action!r} without target ids")
    return ReplayStep("megatron", ids=ids)


class MegatronStrictMoeOperator:
    """Per-process binding state and provenance for the strict training MoE."""

    backend_id = strict_moe_provenance()["backend"]

    def __init__(self) -> None:
        self.bound_layers = 0
        self.expert_modules: set[str] = set()
        self.replayed_calls: dict[str, int] = {"miles": 0, "megatron": 0}
        self.recorded_calls: dict[str, int] = {"miles": 0, "megatron": 0}
        self.checked_calls = 0

    @property
    def provenance(self) -> Mapping[str, Any]:
        return {
            "interface": MOE_HOOK,
            "operator": self.backend_id,
            "fallback": False,
            "bound_layers": self.bound_layers,
            "expert_modules": sorted(self.expert_modules),
            "replayed_calls": dict(self.replayed_calls),
            "recorded_calls": dict(self.recorded_calls),
            "checked_calls": self.checked_calls,
            **strict_moe_provenance(),
        }

    def bind(self, layer: Any) -> None:
        spec = spec_from_config(layer.config)
        check_layer_topology(layer)
        w13, w2 = expert_weights(layer.experts, spec.num_experts)
        hidden = int(layer.config.hidden_size)
        ffn = int(getattr(layer.config, "moe_ffn_hidden_size", None) or w2.shape[-1])
        if tuple(w13.shape) != (spec.num_experts, 2 * ffn, hidden) or tuple(w2.shape) != (
            spec.num_experts,
            hidden,
            ffn,
        ):
            raise RuntimeError(
                f"strict MoE expected fc1 [{spec.num_experts}, {2 * ffn}, {hidden}] and fc2 "
                f"[{spec.num_experts}, {hidden}, {ffn}], got {tuple(w13.shape)} and "
                f"{tuple(w2.shape)}"
            )
        setattr(layer, _SPEC_ATTR, spec)
        self.expert_modules.add(type(layer.experts).__name__)
        self.bound_layers += 1

    def __call__(self, layer: Any, hidden_states: torch.Tensor) -> torch.Tensor:
        spec: RouterSpec = getattr(layer, _SPEC_ATTR)
        shape = hidden_states.shape
        hidden = hidden_states.reshape(-1, shape[-1])
        step = replay_step(layer, hidden.shape[0], spec)
        replay_ids = None
        if step.ids is not None:
            replay_ids = step.ids.to(device=hidden.device).reshape(hidden.shape[0], spec.top_k)
            self.replayed_calls[step.source] += 1
        w13, w2 = expert_weights(layer.experts, spec.num_experts)
        out = strict_moe_forward(hidden, layer.router.weight, w13, w2, spec, replay_ids=replay_ids)
        if step.record is not None:
            step.record(out.topk_ids)
            self.recorded_calls[step.source] += 1
        if step.check is not None:
            step.check(reference_route(out.router_logits, spec)[0])
            self.checked_calls += 1
        return out.hidden.view(shape)


def patch_megatron_moe_strict(
    operator: MegatronStrictMoeOperator | None = None,
    *,
    patch_attribute: Callable[[Any, str, Any], None] = setattr,
) -> MegatronStrictMoeOperator:
    """Install the strict forward on Megatron's ``MoELayer`` (idempotent per process)."""

    from megatron.core.transformer.moe.moe_layer import MoELayer

    with _LOCK:
        existing = getattr(MoELayer, _PATCH_MARKER, None)
        if existing is not None:
            return existing[2]
        operator = operator or MegatronStrictMoeOperator()
        original_init = MoELayer.__init__
        original_forward = MoELayer.forward

        def strict_init(layer: Any, *args: Any, **kwargs: Any) -> None:
            original_init(layer, *args, **kwargs)
            operator.bind(layer)

        def strict_forward(
            layer: Any,
            hidden_states: torch.Tensor,
            intermediate_tensors: Any = None,
            padding_mask: torch.Tensor | None = None,
            input_ids: torch.Tensor | None = None,
            packed_seq_params: Any = None,
        ) -> tuple[torch.Tensor, None]:
            # padding_mask only feeds Megatron's aux/z losses and the HybridEP dispatcher,
            # all refused at bind time; padded rows are routed like any other row.
            del padding_mask, input_ids, packed_seq_params
            if intermediate_tensors is not None:
                raise RuntimeError("strict MoE does not support partial MoE CUDA-graph capture")
            execution = set(getattr(layer, "fwd_execution_map", _FULL_EXECUTION))
            if not _FULL_EXECUTION <= execution:
                raise RuntimeError(
                    f"strict MoE needs the full MoE forward, got {sorted(execution)}"
                )
            if getattr(layer, "moe_layer_recompute", False) and layer.training:
                from megatron.core import tensor_parallel

                output = tensor_parallel.checkpoint(
                    lambda h: operator(layer, h), False, hidden_states
                )
            else:
                output = operator(layer, hidden_states)
            return output, None

        patch_attribute(MoELayer, _PATCH_MARKER, (original_init, original_forward, operator))
        patch_attribute(MoELayer, "__init__", strict_init)
        patch_attribute(MoELayer, "forward", strict_forward)
        return operator


def unpatch_megatron_moe_strict() -> None:
    from megatron.core.transformer.moe.moe_layer import MoELayer

    with _LOCK:
        saved = getattr(MoELayer, _PATCH_MARKER, None)
        if saved is None:
            return
        setattr(MoELayer, "__init__", saved[0])
        setattr(MoELayer, "forward", saved[1])
        delattr(MoELayer, _PATCH_MARKER)
