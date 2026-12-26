# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""TorchTitan model packages Miles loads by ``--titan-model-name`` (plan W7).

Ported from [I] origin/test-Inkling ae646522b
``rl_engine/integrations/orchestrators/miles/titan_models/__init__.py``: Miles resolves
``--titan-model-name <name>`` against ``_MODEL_PACKAGE_ROOTS``
(``miles/backends/torchtitan_utils/config.py:56-71``); the Miles bootstrap (track M, H1)
prepends this package. ``rlk_muse_glimmer`` is the strict Muse Glimmer package
(``muse_glimmer/``), a distinct name from torchtitan's own fused ``muse_glimmer``.
"""
