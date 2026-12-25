"""Platform-selected matrix multiplication operators."""

from rl_engine.ops.gemm.det_gemm import DetGemmOp, deterministic_gemm, fixed_leaf_linear
from rl_engine.ops.gemm.seg8_linear import seg8_linear, seg8_linear_partial
from rl_engine.ops.gemm.seg8_qkvg_f2 import Seg8QKVGF2, seg8_qkvg_f2
from rl_engine.ops.gemm.seg8_lora import seg8_lora_linear

__all__ = [
    "DetGemmOp",
    "Seg8QKVGF2",
    "deterministic_gemm",
    "fixed_leaf_linear",
    "seg8_linear",
    "seg8_linear_partial",
    "seg8_qkvg_f2",
    "seg8_lora_linear",
]
