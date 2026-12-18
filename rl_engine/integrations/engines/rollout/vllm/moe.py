# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""vLLM rollout binding for the strict MoE layer (#872 task 25, plan step P4).

Replaces ``Qwen3MoeSparseMoeBlock.forward`` so the rollout computes routes, gates, expert
outputs and the combine with ``strict_moe.strict_moe_forward``, the function the training
side calls. vLLM keeps loading and updating the weights; the binding reads them on every
call:

* router: ``block.gate.weight`` ``[E, H]``;
* experts: the module that owns ``w13_weight`` ``[E, 2F, H]`` (gate rows, then up rows)
  and ``w2_weight`` ``[E, H, F]``. Only vLLM's unquantized method with the Triton backend
  keeps that layout; FlashInfer CUTLASS swaps the halves and TRT-LLM reblocks, so any
  other method or backend is refused.

The layer runs as the custom op ``rl_kernel::strict_moe_rollout``, opaque to
``torch.compile`` and free of host syncs, so vLLM's compiled and CUDA-graph modes keep
working. Scope: one rank holds all experts (TP = EP = 1), no sequence-parallel MoE, no
EPLB, no shared expert; anything else raises at model construction.

Route capture (R3): with ``enable_return_routed_experts`` vLLM installs a ``capture_fn``
on each FusedMoE router, but the strict forward never runs that router. The op therefore
hands the strict ``topk_ids`` to the same ``capture_fn``, so ``RequestOutput.routed_experts``
carries the routes the strict rollout used. With capture off nothing is called.

Enabled with ``RL_KERNEL_VLLM_STRICT_MOE=1`` (see ``runtime.register_vllm_plugin``).
Tested with vLLM 0.19.1 and 0.30.
"""

from __future__ import annotations

import itertools
import threading
from collections.abc import Mapping
from typing import Any

import torch

from rl_engine.backends.cuda.moe.strict_moe import strict_moe_forward, strict_moe_provenance
from rl_engine.contracts.moe_hybrid import RouterSpec

MOE_HOOK = "vllm.model_executor.models.qwen3_moe.Qwen3MoeSparseMoeBlock.forward"
_PATCH_MARKER = "_rl_kernel_strict_moe_original"
_SPEC_ATTR = "_rl_kernel_strict_moe_spec"
_EXPERTS_ATTR = "_rl_kernel_strict_moe_experts"
_ACCEPTED_BACKENDS = {"TRITON", "BATCHED_TRITON"}
_CAPTURE_ATTR = "_rl_kernel_strict_moe_capture_key"
_LOCK = threading.Lock()
# Capture key -> the vLLM router whose ``capture_fn`` receives the strict routes. The
# custom op takes the key (a string), not the router, so it stays opaque to torch.compile.
# Routers live as long as the model, so plain references are fine.
_CAPTURE_ROUTERS: dict[str, Any] = {}
_CAPTURE_KEYS = itertools.count()


def capture_routes(capture_key: str, topk_ids: torch.Tensor) -> None:
    """Pass the strict route to vLLM's routed-experts capturer, if vLLM installed one."""

    router = _CAPTURE_ROUTERS.get(capture_key) if capture_key else None
    capture_fn = getattr(router, "capture_fn", None)
    if capture_fn is not None:
        # vLLM routers hand int32 logical ids to the capturer.
        capture_fn(topk_ids.to(torch.int32))


@torch.library.custom_op("rl_kernel::strict_moe_rollout", mutates_args=())
def strict_moe_rollout(
    hidden: torch.Tensor,
    router_weight: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    num_experts: int,
    top_k: int,
    normalize_topk: bool,
    capture_key: str = "",
) -> torch.Tensor:
    spec = RouterSpec(num_experts=num_experts, top_k=top_k, normalize_topk=normalize_topk)
    out = strict_moe_forward(hidden, router_weight, w13, w2, spec)
    capture_routes(capture_key, out.topk_ids)
    return out.hidden


@strict_moe_rollout.register_fake
def _strict_moe_rollout_fake(
    hidden, router_weight, w13, w2, num_experts, top_k, normalize_topk, capture_key=""
):
    return torch.empty_like(hidden)


def find_expert_weights(experts: torch.nn.Module) -> tuple[torch.nn.Module, Any, Any]:
    """``(owner, w13_weight, w2_weight)`` from a vLLM FusedMoE / MoERunner, wherever they live."""

    for module in experts.modules():
        params = dict(module.named_parameters(recurse=False))
        if "w13_weight" in params and "w2_weight" in params:
            return module, params["w13_weight"], params["w2_weight"]
    raise RuntimeError("strict MoE: no module with w13_weight and w2_weight under block.experts")


def find_capture_router(experts: torch.nn.Module) -> Any | None:
    """The vLLM router under ``block.experts`` that carries ``capture_fn``, or ``None``."""

    for module in experts.modules():
        router = getattr(module, "router", None)
        if router is not None and hasattr(router, "capture_fn"):
            return router
    return None


def check_expert_layout(owner: torch.nn.Module) -> str:
    """Refuse every weight format other than vLLM's plain unquantized Triton layout."""

    method = getattr(owner, "quant_method", None)
    name = type(method).__name__
    if name != "UnquantizedFusedMoEMethod":
        raise RuntimeError(f"strict MoE needs unquantized BF16 experts, got quant method {name}")
    backend = getattr(method, "unquantized_backend", None)
    backend_name = getattr(backend, "name", str(backend))
    if backend is not None and backend_name not in _ACCEPTED_BACKENDS:
        raise RuntimeError(
            f"strict MoE needs the Triton unquantized MoE backend (plain [gate; up] layout), "
            f"got {backend_name}"
        )
    return backend_name


def spec_from_config(config: Any) -> tuple[RouterSpec, int]:
    """Router spec and FFN width from the HF text config."""

    spec = RouterSpec(
        num_experts=int(config.num_experts),
        top_k=int(config.num_experts_per_tok),
        normalize_topk=bool(getattr(config, "norm_topk_prob", True)),
    )
    return spec, int(config.moe_intermediate_size)


def check_block_topology(block: Any) -> None:
    problems = []
    if int(getattr(block, "tp_size", 1)) != 1:
        problems.append(f"tensor parallel size {block.tp_size}")
    if int(getattr(block, "ep_size", 1)) != 1:
        problems.append(f"expert parallel size {block.ep_size}")
    if getattr(block, "is_sequence_parallel", False):
        problems.append("sequence-parallel MoE")
    if getattr(block, "enable_eplb", False):
        problems.append("EPLB")
    if getattr(block, "shared_expert", None) is not None:
        problems.append("shared expert")
    if problems:
        raise RuntimeError(
            "strict MoE rollout supports one rank, all experts; got " + ", ".join(problems)
        )


def _current_hf_text_config() -> Any:
    from vllm.config import get_current_vllm_config

    model_config = get_current_vllm_config().model_config
    return getattr(model_config, "hf_text_config", None) or model_config.hf_config


class VllmStrictMoeOperator:
    """Per-process binding state and provenance for the strict rollout MoE."""

    backend_id = strict_moe_provenance()["backend"]

    def __init__(self) -> None:
        self.bound_layers = 0
        self.capture_layers = 0
        self.vllm_moe_backend: str | None = None

    @property
    def provenance(self) -> Mapping[str, Any]:
        return {
            "interface": MOE_HOOK,
            "operator": self.backend_id,
            "fallback": False,
            "bound_layers": self.bound_layers,
            "route_capture_layers": self.capture_layers,
            "vllm_moe_backend": self.vllm_moe_backend,
            **strict_moe_provenance(),
        }

    def bind(self, block: Any, config: Any) -> None:
        check_block_topology(block)
        spec, ffn = spec_from_config(config)
        owner, w13, w2 = find_expert_weights(block.experts)
        self.vllm_moe_backend = check_expert_layout(owner)
        hidden = int(config.hidden_size)
        if tuple(w13.shape) != (spec.num_experts, 2 * ffn, hidden) or tuple(w2.shape) != (
            spec.num_experts,
            hidden,
            ffn,
        ):
            raise RuntimeError(
                f"strict MoE expected w13 [{spec.num_experts}, {2 * ffn}, {hidden}] and w2 "
                f"[{spec.num_experts}, {hidden}, {ffn}], got {tuple(w13.shape)} and "
                f"{tuple(w2.shape)}"
            )
        setattr(block, _SPEC_ATTR, spec)
        setattr(block, _EXPERTS_ATTR, owner)
        router = find_capture_router(block.experts)
        key = ""
        if router is not None:
            key = f"strict_moe_{next(_CAPTURE_KEYS)}"
            _CAPTURE_ROUTERS[key] = router
            self.capture_layers += 1
        setattr(block, _CAPTURE_ATTR, key)
        self.bound_layers += 1

    def __call__(self, block: Any, hidden_states: torch.Tensor) -> torch.Tensor:
        spec: RouterSpec = getattr(block, _SPEC_ATTR)
        owner = getattr(block, _EXPERTS_ATTR)
        is_1d = hidden_states.dim() == 1
        hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        # Read the parameters on every call: RL weight updates may replace them.
        out = torch.ops.rl_kernel.strict_moe_rollout(
            hidden,
            block.gate.weight,
            owner.w13_weight,
            owner.w2_weight,
            spec.num_experts,
            spec.top_k,
            spec.normalize_topk,
            getattr(block, _CAPTURE_ATTR, ""),
        )
        return out.squeeze(0) if is_1d else out


def patch_qwen3_moe_strict(operator: VllmStrictMoeOperator | None = None) -> VllmStrictMoeOperator:
    """Install the strict forward on ``Qwen3MoeSparseMoeBlock`` (idempotent per process)."""

    from vllm.model_executor.models.qwen3_moe import Qwen3MoeSparseMoeBlock

    with _LOCK:
        existing = getattr(Qwen3MoeSparseMoeBlock, _PATCH_MARKER, None)
        if existing is not None:
            return existing[2]
        operator = operator or VllmStrictMoeOperator()
        original_init = Qwen3MoeSparseMoeBlock.__init__
        original_forward = Qwen3MoeSparseMoeBlock.forward

        def strict_init(block: Any, *args: Any, **kwargs: Any) -> None:
            original_init(block, *args, **kwargs)
            operator.bind(block, _current_hf_text_config())

        def strict_forward(block: Any, hidden_states: torch.Tensor) -> torch.Tensor:
            return operator(block, hidden_states)

        setattr(Qwen3MoeSparseMoeBlock, _PATCH_MARKER, (original_init, original_forward, operator))
        setattr(Qwen3MoeSparseMoeBlock, "__init__", strict_init)
        setattr(Qwen3MoeSparseMoeBlock, "forward", strict_forward)
        return operator


def unpatch_qwen3_moe_strict() -> None:
    from vllm.model_executor.models.qwen3_moe import Qwen3MoeSparseMoeBlock

    with _LOCK:
        saved = getattr(Qwen3MoeSparseMoeBlock, _PATCH_MARKER, None)
        if saved is None:
            return
        setattr(Qwen3MoeSparseMoeBlock, "__init__", saved[0])
        setattr(Qwen3MoeSparseMoeBlock, "forward", saved[1])
        delattr(Qwen3MoeSparseMoeBlock, _PATCH_MARKER)
