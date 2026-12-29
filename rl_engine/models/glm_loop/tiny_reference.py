# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Compatibility import; the canonical module is loaded below."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module(
    "rl_engine.validation.fixtures.glm_loop.tiny_reference"
)
