"""Platform-selected matrix multiplication operators."""

import torch

from rl_engine.ops.gemm.det_gemm import DetGemmOp, deterministic_gemm
from rl_engine.ops.gemm.mot_routed_gemm import mot_routed_gemm

if torch.version.hip is not None:
    __all__ = ["DetGemmOp", "deterministic_gemm"]
else:
    __all__ = ["DetGemmOp", "deterministic_gemm", "mot_routed_gemm"]
