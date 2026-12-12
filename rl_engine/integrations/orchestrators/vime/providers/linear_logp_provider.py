# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Vime entry point for the shared training logprob provider."""

from __future__ import annotations

from typing import Any

from rl_engine.integrations.common import linear_logp_provider as common_provider
from rl_engine.integrations.common.linear_logp_provider import (
    LinearLogpProviderUnavailable,
    LinearLogpResult,
)


def provider(request: Any) -> LinearLogpResult:
    return common_provider.provider(
        request,
        strict=common_provider._linear_logp_strict_enabled("VIME_RL_KERNEL_STRICT"),
        execution_role="vime_training_linear_logp",
    )


__all__ = ["LinearLogpProviderUnavailable", "LinearLogpResult", "provider"]
