"""Platform-selected matrix multiplication operators."""

from rl_engine.ops.gemm.det_gemm import DetGemmOp, deterministic_gemm, fixed_leaf_linear
from rl_engine.ops.gemm.seg8_linear import seg8_linear, seg8_linear_partial

__all__ = [
    "DetGemmOp",
    "deterministic_gemm",
    "fixed_leaf_linear",
    "seg8_linear",
    "seg8_linear_partial",
]
