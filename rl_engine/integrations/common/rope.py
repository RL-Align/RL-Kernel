# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CUDA RoPE availability and input checks for group routing."""

from __future__ import annotations

import torch

from rl_engine.backends.cuda.rope import RoPESM90Op
from rl_engine.backends.extension import _C
from rl_engine.integrations.common.runtime import UnsupportedGroupPath


def sm90_rope_operator() -> RoPESM90Op | None:
    # Resolve once at hook installation. CPU-only hosts and builds without
    # the extension must still be able to install a relaxed group plan.
    if torch.version.hip is not None or not hasattr(_C, "rope_apply_sm90"):
        return None
    return RoPESM90Op()


def require_sm90_rope(operator: RoPESM90Op | None, x: torch.Tensor) -> RoPESM90Op:
    if operator is None or not x.is_cuda or torch.cuda.get_device_capability(x.device)[0] != 9:
        raise UnsupportedGroupPath("CUDA RoPE requires Hopper and the SM90 extension")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32) or x.numel() == 0:
        raise UnsupportedGroupPath("CUDA RoPE requires nonempty FP16, BF16 or FP32 input")
    return operator
