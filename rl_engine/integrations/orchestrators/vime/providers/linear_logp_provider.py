# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Vime entry point for the shared training logprob provider."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from rl_engine.integrations.common import linear_logp_provider as common_provider
from rl_engine.integrations.common.linear_logp_provider import (
    LinearLogpProviderUnavailable,
    LinearLogpResult,
)
from rl_engine.runtime.policy import RLKernelMode, rl_kernel_mode


def provider(request: Any) -> LinearLogpResult:
    mode = rl_kernel_mode(os.getenv("RL_KERNEL_MODE", "auto"))
    strict = mode in {RLKernelMode.STRICT, RLKernelMode.AUDIT} or (
        mode is RLKernelMode.AUTO
        and os.getenv("VIME_RL_KERNEL_STRICT", "").strip().lower() in {"1", "true", "yes", "on"}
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
