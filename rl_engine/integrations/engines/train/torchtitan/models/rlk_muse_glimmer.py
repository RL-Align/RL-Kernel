# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""``--titan-model-name rlk_muse_glimmer``: the strict Muse package (``muse_glimmer/``).

A distinct Miles model name (plan 0.1 item 3) so that ``_MODEL_PACKAGE_ROOTS`` never resolves
torchtitan's fused ``torchtitan.models.muse_glimmer`` for the strict path.
"""

from rl_engine.integrations.engines.train.torchtitan.models.muse_glimmer import (  # noqa: F401
    MODEL_NAME,
    MuseGlimmerStateDictAdapter,
    MuseGlimmerTitanModel,
    build_model_config,
)

__all__ = ["MODEL_NAME", "MuseGlimmerStateDictAdapter", "MuseGlimmerTitanModel", "build_model_config"]
