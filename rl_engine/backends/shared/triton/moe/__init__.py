# SPDX-License-Identifier: Apache-2.0
"""Row-independent Triton MoE kernels."""

from rl_engine.backends.shared.triton.moe.inkling2_moe import (
    ARITHMETIC_CONTRACT,
    block_schedule,
    combine_slot_rows,
    grouped_gemm,
    grouped_wgrad,
    softcap_swiglu,
    softcap_swiglu_backward,
)

__all__ = [
    "ARITHMETIC_CONTRACT",
    "block_schedule",
    "combine_slot_rows",
    "softcap_swiglu",
    "softcap_swiglu_backward",
    "grouped_gemm",
    "grouped_wgrad",
]
