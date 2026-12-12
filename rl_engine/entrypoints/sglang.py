# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""SGLang discovers this entry point even when the adapter is disabled."""

import os


def register_gdn_state_plugin() -> None:
    if os.getenv("RL_KERNEL_SGLANG_GDN_STATE_ADAPTER") != "1":
        return

    from rl_engine.integrations.engines.rollout.sglang.gdn_state import register_state_adapter

    register_state_adapter()
