# SPDX-License-Identifier: Apache-2.0
"""INK-54 / INK-56 P3: SGLang external model package for strict Inkling-2-Mini rollout.

Start SGLang with the engine flags Miles already uses and::

    SGLANG_EXTERNAL_MODEL_PACKAGE=rl_engine.integrations.engines.rollout.sglang.inkling2_strict
    RL_KERNEL_INKLING2_STRICT=1

(``env.py`` lists the other variables.) SGLang imports every plain module of this
package and registers each ``EntryClass``; only ``model.py`` defines one. No SGLang
source is changed.
"""
