# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from typing import Any

import torch  # noqa: F401  # Load torch shared libraries before importing the binary extension.

from rl_engine.utils.logger import logger

_C: Any = None

try:
    from rl_engine import _C

    _EXT_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Core binary extension (_C) unavailable: {e}. Falling back to native code.")
    _EXT_AVAILABLE = False
    _C = None


def sm100_build() -> bool:
    """Whether ``_C`` was built for SM100 (``KERNEL_ALIGN_SM100=1``: the strict Muse Glimmer kernels
    of ``docs/contracts/seg8-fp32-sm100.md``). A build targets one architecture, so this decides the
    SM90 or SM100 kernels once per process; the kernels then refuse any other device."""

    return bool(_EXT_AVAILABLE and hasattr(_C, "seg8_gemm_sm100"))
