# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Install the integration at interpreter start, for entries we cannot rewrite.

AReaL's SPMD launcher builds the trainer command itself
(``torchrun <script> --config``) and never reads ``SchedulingSpec.cmd``, so the
wrapper cannot replace the command there.  It can still hand the trainer an
environment (``SchedulingSpec.env_vars`` is honoured on both entries).  This
module is what runs first in those processes: the wrapper writes a two-line
``sitecustomize.py`` next to the generated config, puts that directory on
``PYTHONPATH``, and sets ``RLK_AREAL_CONFIG``.

Installation happens once per process and never raises into the host: a broken
integration must not stop a training run from importing.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

CONFIG_ENV = "RLK_AREAL_CONFIG"


def install_from_environment() -> bool:
    """Install if ``RLK_AREAL_CONFIG`` points at a config. Returns whether it ran."""
    raw = os.environ.pop(CONFIG_ENV, None)
    if not raw:
        return False
    strict = False
    try:
        from rl_engine.integrations.orchestrators.areal.config import ArealConfig
        from rl_engine.integrations.orchestrators.areal.install import install_from_config

        payload = json.loads(Path(raw).read_text(encoding="utf-8"))
        config = ArealConfig.from_mapping(payload)
        strict = config.mode == "strict"
        install_from_config(config)
        return True
    except BaseException as error:
        print(f"[rlk] install at interpreter start failed: {error}", file=sys.stderr)
        if strict or os.environ.get("RL_KERNEL_AREAL_STRICT_AT_START") == "1":
            # A strict run whose routes are not installed must not train: exiting
            # here is the whole point of failing closed. Non-strict modes degrade
            # to stock numerics and keep going.
            raise SystemExit(1) from error
        return False


__all__ = ["CONFIG_ENV", "install_from_environment"]
