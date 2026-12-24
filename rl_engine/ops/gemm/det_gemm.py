# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Import-time platform binding for strict deterministic GEMM."""

from typing import TYPE_CHECKING

import torch

from rl_engine.platforms.device import device_ctx

if not TYPE_CHECKING and torch.version.hip is not None:
    from rl_engine.backends.rocm.gemm.det_gemm import (
        DetGemmOp,
        det_gemm_backend,
        det_gemm_backend_id,
        det_gemm_fallback_reason,
        det_gemm_linear,
        det_gemm_linear_input_gradient,
        det_gemm_linear_weight_gradient,
        deterministic_gemm,
    )
elif not TYPE_CHECKING and not torch.cuda.is_available() and device_ctx.device_type == "npu":
    from rl_engine.backends.ascend.gemm.det_gemm import (
        DetGemmOp,
        det_gemm_backend,
        det_gemm_backend_id,
        det_gemm_fallback_reason,
        det_gemm_linear,
        det_gemm_linear_input_gradient,
        det_gemm_linear_weight_gradient,
        deterministic_gemm,
    )
else:
    from rl_engine.backends.cuda.gemm.det_gemm import (
        DetGemmOp,
        det_gemm_backend,
        det_gemm_backend_id,
        det_gemm_fallback_reason,
        det_gemm_linear,
        det_gemm_linear_input_gradient,
        det_gemm_linear_weight_gradient,
        deterministic_gemm,
    )

__all__ = [
    "DetGemmOp",
    "det_gemm_backend",
    "det_gemm_backend_id",
    "det_gemm_fallback_reason",
    "det_gemm_linear",
    "det_gemm_linear_input_gradient",
    "det_gemm_linear_weight_gradient",
    "deterministic_gemm",
]
