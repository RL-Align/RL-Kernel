# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Vime entry point for the shared training logprob provider."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from rl_engine.integrations.common import linear_logp_provider as common_provider
from rl_engine.integrations.common.linear_logp_provider import (
    LinearLogpProviderUnavailable,
    LinearLogpResult,
)
from rl_engine.integrations.common.state import get_committed_env, read_committed
from rl_engine.runtime.policy import RLKernelMode, rl_kernel_mode


def provider(request: Any) -> LinearLogpResult:
    def read_strict() -> tuple[str, str]:
        return (
            get_committed_env("RL_KERNEL_MODE", "auto"),
            get_committed_env("VIME_RL_KERNEL_STRICT", ""),
        )

    raw_mode, raw_strict = read_committed(read_strict, lambda _tx: read_strict())
    mode = rl_kernel_mode(raw_mode)
    strict = mode in {RLKernelMode.STRICT, RLKernelMode.AUDIT} or (
        mode is RLKernelMode.AUTO and raw_strict.strip().lower() in {"1", "true", "yes", "on"}
    )
    metadata = getattr(request, "metadata", None)
    options: dict[str, Any] = {}
    if isinstance(metadata, Mapping) and metadata.get("logits_are_temperature_scaled") is True:
        options["local_logits_temperature"] = None
    return common_provider.provider(
        request,
        strict=strict,
        execution_role="vime_training_linear_logp",
        **options,
    )


__all__ = ["LinearLogpProviderUnavailable", "LinearLogpResult", "provider"]
