#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Thin launcher for the GLM-5.4 15-layer fixture CLI (RFC #1388 work item 04)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# Keep stdout clean for --json output; library import logs go to stderr.
os.environ.setdefault("RL_KERNEL_LOG_STREAM", "stderr")

from rl_engine.entrypoints.glm54_fixture import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
