# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Bind Qwen3 decoder RMSNorm and BF16 residuals on vLLM rollout."""

from __future__ import annotations

from collections.abc import Callable

from rl_engine.integrations.common.ascend_block_norm import bind_rollout, install

from .adapter import VllmIntegration


def install_ascend_block_norm(integration: VllmIntegration) -> Callable[[], None]:
    from vllm.model_executor.models.qwen3 import Qwen3Model

    restore = install(Qwen3Model, bind_rollout)
    hook = "Qwen3Model.ascend_block_norm"
    try:
        prev = integration.readback()["installed_hooks"].get("attention")
        if prev:
            hook = prev if hook in prev else f"{prev},{hook}"
        integration.record_installed_hook("attention", hook)
    except Exception:
        restore()
        raise
    return restore
