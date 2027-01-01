# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU tests; they need the recipe's environment (``scripts/h3_verl_omni/setup.sh env``)."""

import importlib.util

if any(importlib.util.find_spec(name) is None for name in ("verl", "verl_omni", "vllm_omni")):
    collect_ignore_glob = ["test_*.py"]
