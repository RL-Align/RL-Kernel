# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Bind Qwen3 Q/K RMSNorm and RoPE on vLLM rollout without replacing Attention."""

from __future__ import annotations

from collections.abc import Callable

from rl_engine.integrations.common.ascend_qk import bind_rollout_qk

from .adapter import VllmIntegration

_ORIGINAL_INIT = "_rl_kernel_ascend_qk_original_init"


def install_ascend_qk(integration: VllmIntegration) -> Callable[[], None]:
    from vllm.model_executor.models.qwen3 import Qwen3Attention

    original = Qwen3Attention.__init__
    if hasattr(Qwen3Attention, _ORIGINAL_INIT):
        raise RuntimeError("Qwen3 Ascend Q/K norm and RoPE already installed")

    def init(instance, *args, **kwargs):
        original(instance, *args, **kwargs)
        bind_rollout_qk(instance)

    hook = "Qwen3Attention.q_norm,k_norm,rotary_emb"
    prev = integration.readback()["installed_hooks"].get("attention")
    if prev:
        hook = prev if hook in prev else f"{prev},{hook}"
    integration.record_installed_hook("attention", hook)
    setattr(Qwen3Attention, _ORIGINAL_INIT, original)
    Qwen3Attention.__init__ = init

    def restore() -> None:
        if Qwen3Attention.__init__ is init:
            Qwen3Attention.__init__ = original
            delattr(Qwen3Attention, _ORIGINAL_INIT)

    return restore
