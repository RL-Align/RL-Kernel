# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Vime entry point for the shared selected-logprob provider."""

from __future__ import annotations

from typing import Any

from rl_engine.integrations.common import selected_logp_provider as common_provider
from rl_engine.integrations.common.selected_logp_provider import (
    ProviderResult,
    SelectedLogprobProviderUnavailable,
)


def provider(request: Any) -> ProviderResult:
    """Serve Vime selected logprobs through the common provider.

    The common provider owns TP-vocabulary reduction and provenance; this
    boundary only records the Vime training provenance role.
    """

    return common_provider.provider(
        request,
        execution_role="vime_training_selected_logprob",
    )


__all__ = ["ProviderResult", "SelectedLogprobProviderUnavailable", "provider"]
