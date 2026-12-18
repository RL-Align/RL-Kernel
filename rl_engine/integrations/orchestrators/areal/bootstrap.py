# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Install the integration at interpreter start, for entries we cannot rewrite.

AReaL's SPMD launcher builds the trainer command itself
(``torchrun <script> --config``) and never reads ``SchedulingSpec.cmd``, so the
wrapper cannot replace the command there.  It can still hand the trainer an
environment (``SchedulingSpec.env_vars`` is honoured on both entries).  This
module is what runs first in those processes: the wrapper writes a
``sitecustomize.py`` next to the generated config, puts that directory on
``PYTHONPATH``, and sets ``RLK_AREAL_CONFIG``.

Installation happens once per process. Strict startup fails closed; other modes
report installation errors and continue with stock numerics.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

CONFIG_ENV = "RLK_AREAL_CONFIG"
STRICT_AT_START_ENV = "RL_KERNEL_AREAL_STRICT_AT_START"
_INSTALLED: set[tuple[int, str]] = set()


def install_from_environment() -> bool:
    """Install if ``RLK_AREAL_CONFIG`` points at a config. Returns whether it ran."""
    strict = False
    try:
        strict = os.environ.get(STRICT_AT_START_ENV) == "1"
        raw = os.environ.get(CONFIG_ENV)
        if not raw:
            if strict:
                raise ValueError("strict startup requires RLK_AREAL_CONFIG")
            return False
        key = (os.getpid(), str(Path(raw).resolve()))
        payload = json.loads(Path(raw).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("adapter configuration must contain a JSON object")
        raw_mode = payload.get("rl_kernel_areal_mode")
        strict = strict or str(raw_mode).strip().lower() == "strict"

        from rl_engine.integrations.orchestrators.areal.config import ArealConfig
        from rl_engine.integrations.orchestrators.areal.install import install_from_config

        config = ArealConfig.from_mapping(payload)
        strict = strict or config.mode == "strict"
        if strict and str(raw_mode).strip().lower() != "strict":
            raise ValueError("strict startup requires an explicit strict adapter configuration")
        if key in _INSTALLED:
            return False
        install_from_config(config)
        _INSTALLED.add(key)
        return True
    except BaseException as error:
        if strict:
            print(f"[rlk] install at interpreter start failed: {error}", file=sys.stderr)
            raise SystemExit(1) from error
        if not isinstance(error, Exception):
            raise
        print(f"[rlk] install at interpreter start failed: {error}", file=sys.stderr)
        return False


__all__ = ["CONFIG_ENV", "STRICT_AT_START_ENV", "install_from_environment"]
