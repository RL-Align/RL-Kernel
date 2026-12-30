# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The CUDA conditioning operators, built directly: the registry could fall back to a reference."""

from importlib import import_module

import pytest

_PACKAGE = "rl_engine.backends.cuda.model_specific.minimax_h3"
# module: class, the module that tells whether its native kernels are built, and that function
_OPS = {
    "adaln_projection": ("H3AdaLNProjectionCudaOp", "det_linear", "det_linear_available"),
    "adaln_row_gather": (
        "H3AdaLNRowGatherCudaOp",
        "adaln_row_gather",
        "adaln_row_gather_available",
    ),
    "final_adaln_out": ("H3FinalAdaLNOutCudaOp", "rmsnorm", "h3_rmsnorm_available"),
    "gate_residual": ("H3GateResidualCudaOp", "gate_residual", "h3_gate_residual_available"),
    "rmsnorm": ("H3RMSNormCudaOp", "rmsnorm", "h3_rmsnorm_available"),
    "timestep_mlp": ("H3TimestepMLPCudaOp", "det_linear", "det_linear_available"),
    "timestep_sinusoid": (
        "H3TimestepSinusoidCudaOp",
        "timestep_sinusoid",
        "h3_sinusoid_cuda_available",
    ),
}


def cuda_op(name):
    """A new operator of ``name``'s module; skips when ``rl_engine._C`` lacks its kernels."""
    cls, native, available = _OPS[name]
    if not getattr(import_module(f"{_PACKAGE}.{native}"), available)():
        pytest.skip(f"rl_engine._C lacks the {native} kernels")
    return getattr(import_module(f"{_PACKAGE}.{name}"), cls)()
