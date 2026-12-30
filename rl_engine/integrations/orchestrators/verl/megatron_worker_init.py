# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""verl worker-side import hook for the Ascend Megatron training integration.

verl 0.6 imports modules listed in ``VERL_USE_EXTERNAL_MODULES`` from
``verl/__init__.py`` in every process that imports verl, including every Ray
worker process spawned by ``verl.trainer.main_ppo``.  Importing this module
therefore runs the same ``initialize_from_environment`` entry contract used by
Vime's custom Megatron init hook inside the training workers themselves
(covering the merged Task 36 Megatron Ascend hooks from #752, #1509, and
#1510), rather than relying on a driver-only monkeypatch.
"""

from __future__ import annotations

import importlib
from typing import Any

TRAINING_HOOK_ENTRYPOINT = (
    "rl_engine.integrations.engines.train.megatron.runtime.initialize_from_environment"
)


def load_training_hook() -> Any:
    module_name, _, attribute = TRAINING_HOOK_ENTRYPOINT.rpartition(".")
    module = importlib.import_module(module_name)
    hook = getattr(module, attribute, None)
    if not callable(hook):
        raise RuntimeError(
            f"RL-Kernel training hook entry point {TRAINING_HOOK_ENTRYPOINT!r} is missing "
            "or not callable"
        )
    return hook


def install_training_worker_hook() -> Any:
    """Apply the Megatron Ascend training integration in the current worker process."""

    return load_training_hook()()


_INTEGRATION = install_training_worker_hook()

__all__ = [
    "TRAINING_HOOK_ENTRYPOINT",
    "install_training_worker_hook",
    "load_training_hook",
]
