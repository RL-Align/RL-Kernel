# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""rl_engine.integrations.engines.train.megatron package."""

from rl_engine.integrations.engines.train.megatron.adapter import (
    MegatronIntegration,
    create_megatron_offload_controller,
    sharding_offload_config_from_megatron,
)

__all__ = [
    "MegatronIntegration",
    "create_megatron_offload_controller",
    "sharding_offload_config_from_megatron",
]
