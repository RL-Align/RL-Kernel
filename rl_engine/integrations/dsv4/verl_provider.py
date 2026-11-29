# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""verl engine provider for DSv4 and DSv4.1: what RL-Kernel supplies to a verl run.

verl's provider boundary (``verl/utils/engine_provider.py`` in RL-Align/verl) loads
``provider`` on the driver with::

    actor_rollout_ref.engine_provider.name=rl_engine.integrations.dsv4.verl_provider.provider
    actor_rollout_ref.engine_provider.mode=strict   # or audit / auto; off = native verl

and binds the returned spec into the run's config: the ``rlkernel`` engine backend
(``verl_engine.py``, imported in every worker), the vLLM worker and worker extension of the
checkpoint's family (``dsv4/vllm_worker.py`` or ``dsv41/vllm_worker.py``), and the adapters
as provider-owned (``model.lora.owner=provider``). verl then treats the run as LoRA (the
reference policy is the actor without adapters, the rollout sleeps at level 1) without
turning on vLLM's own LoRA, which ``model.lora_rank=0`` had to avoid before.

The spec claims bitwise rollout / actor log-probs unless the rollout's batch invariance is
off (``RL_KERNEL_DSV4_NON_BI=1``, the ablation); in ``strict`` mode verl fails a step whose
``training/rollout_logprobs_mismatch_count`` is not 0.

This module is imported on the driver: it reads the config and the checkpoint's
``config.json`` and imports nothing heavy.
"""

from __future__ import annotations

import json
import os
from typing import Any

BACKEND = "rlkernel"
ENGINE_MODULE = "rl_engine.integrations.dsv4.verl_engine"
ENV_NON_BI = "RL_KERNEL_DSV4_NON_BI"
# Numeric profiles the actor and the rollout share (design docs: dsv4 section 6, dsv41 7).
CONTRACTS = {
    "dsv4": "dsv4-bi-v1:dsv4-lora-v1,dsv4-logprob-v1,p5-sm90-fused-mlp-v1",
    "dsv41": (
        "dsv41-bi-v1:dsv4-lora-v1,dsv4-logprob-v1,p5-sm90-fused-mlp-v1,"
        "dsv41-mhc-v1,dsv41-engram-v1,dsv41-dense-bf16-v1"
    ),
}

__all__ = ["BACKEND", "CONTRACTS", "model_family", "provider"]


def model_family(path: str) -> str:
    """``"dsv41"`` for a DeepSeek-V4.1 checkpoint (``DeepseekV41ForCausalLM``), else
    ``"dsv4"``."""
    with open(os.path.join(path, "config.json")) as f:
        archs = json.load(f).get("architectures") or []
    return "dsv41" if "DeepseekV41ForCausalLM" in archs else "dsv4"


def _get(node: Any, key: str, default: Any = None) -> Any:
    getter = getattr(node, "get", None)
    return getter(key, default) if getter is not None else default


def provider(config: Any):
    """verl engine provider: ``config`` (the run's config) -> ``EngineProviderSpec``."""
    from verl.utils.engine_provider import AdapterSpec, EngineProviderSpec

    arr = config.actor_rollout_ref
    family = model_family(str(arr.model.path))
    engine = _get(arr.actor, "rlkernel", None) or {}
    rank = int(_get(engine, "lora_rank", 0) or 0)
    alpha = float(_get(engine, "lora_alpha", 16) or 16)
    bitwise = os.environ.get(ENV_NON_BI, "0") != "1"
    worker = f"rl_engine.integrations.{family}.vllm_worker"
    return EngineProviderSpec(
        backend_id=f"rl-kernel/{family}/{BACKEND}" + ("" if bitwise else "+rollout-non-bi"),
        contract_id=CONTRACTS[family],
        engine_backend=BACKEND,
        engine_module=ENGINE_MODULE,
        rollout_name="vllm",
        rollout_worker_cls=f"{worker}.RlkWorker",
        rollout_worker_extension_cls=f"{worker}.RlkWorkerExtension",
        adapter=AdapterSpec(rank=rank, alpha=alpha) if rank > 0 else None,
        rollout_loads_base_weights=True,
        bitwise_rollout_logprobs=bitwise,
    )
