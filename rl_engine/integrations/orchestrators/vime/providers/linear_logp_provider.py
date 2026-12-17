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


def provider(request: Any) -> LinearLogpResult:
    """Serve Vime training logprobs through the common provider.

    Strictness is resolved by the shared committed-env resolver inside the
    common provider, so Vime, the common provider, and Megatron's logp
    operator always agree. This boundary only translates Vime's
    pre-scaled-logits contract.
    """

    metadata = getattr(request, "metadata", None)
    options: dict[str, Any] = {}
    if isinstance(metadata, Mapping) and metadata.get("logits_are_temperature_scaled") is True:
        options["local_logits_temperature"] = None
    return common_provider.provider(
        request,
        execution_role="vime_training_linear_logp",
        **options,
    )


__all__ = ["LinearLogpProviderUnavailable", "LinearLogpResult", "provider"]
