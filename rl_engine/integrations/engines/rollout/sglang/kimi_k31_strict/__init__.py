# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 item 40: SGLang external model package for strict Kimi-K3.1 rollout.

Start SGLang with the engine flags Miles already uses and::

    SGLANG_EXTERNAL_MODEL_PACKAGE=rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict
    RL_KERNEL_KIMI_K31_STRICT=1

(the shared ``RL_KERNEL_KIMI_K31_*`` contract is item 39's
``rl_engine.integrations.common.kimi_k31_strict_env``; ``rollout_env`` adds the
SGLang-only diagnostics). Under Miles, item 39's bootstrap sets the package variable
whenever ``STRICT=1`` and this file exists.
SGLang imports every plain module of this package and registers each
``EntryClass``; only ``model.py`` defines one. No SGLang source is changed.
"""
