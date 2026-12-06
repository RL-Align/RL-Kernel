# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 item 40: SGLang external model package for strict Kimi-K3.1 rollout.

Start SGLang with the engine flags Miles already uses and::

    SGLANG_EXTERNAL_MODEL_PACKAGE=rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict
    RL_KERNEL_KIMI_K31_STRICT=1

(``rl_engine.integrations.common.kimi_k31_strict_env`` lists the other variables.)
SGLang imports every plain module of this package and registers each
``EntryClass``; only ``model.py`` defines one. No SGLang source is changed.
"""
