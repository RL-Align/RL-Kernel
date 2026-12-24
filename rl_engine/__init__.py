# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

try:
    import torch  # noqa: F401  # Load torch shared libraries before importing rl_engine._C.
except ImportError:  # pragma: no cover - stdlib-only metadata tools can run without torch
    torch = None  # type: ignore[assignment]
