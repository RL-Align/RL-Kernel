"""Platform-selected matrix multiplication operators."""

from rl_engine.ops.gemm.det_gemm import DetGemmOp, deterministic_gemm
from rl_engine.ops.gemm.mot_routed_gemm import mot_routed_gemm

__all__ = ["DetGemmOp", "deterministic_gemm", "mot_routed_gemm"]
