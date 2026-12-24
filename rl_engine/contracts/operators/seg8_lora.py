# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Constants of contract ``seg8_lora_fp32_sm90.v1``: unmerged LoRA on GEMM contract ``seg8_fp32_sm90.v1``.

``docs/contracts/seg8-lora-fp32-sm90.md`` is the normative text. With ``R(P, Q, S)`` the FP32
canonical root of ``P @ Q.T`` under ``seg8_fp32_sm90.v1`` (``S`` segments of the reduced dim):

* forward: ``u = bf16(R(x, A, S))``; per LoRA slice ``l_i = R(pad64(u_i), pad64(B_i), 1)`` and
  ``y_i = bf16(fl32(R(x, W, S)_i + fl32(s * l_i)))``;
* backward (W frozen): ``v = bf16(fl32(s * R(g, Bbd^T, S)))``,
  ``dX = bf16(fl32(R(g, W^T, S) + R(pad64(v), pad64(A^T), 1)))``,
  ``dB = bf16(fl32(s * R(g^T, u^T, 8)))`` (diagonal slice blocks), ``dA = bf16(R(v^T, x^T, 8))``.

The LoRA term enters at the FOLD POINT: after the base GEMM's canonical root is complete (under
row-parallel TP: after the fixed-tree collective folded the rank roots), as one FP32 multiply and
one FP32 add, then the single BF16 rounding. Trainer and rollout call the same kernels.
"""

from __future__ import annotations

from rl_engine.contracts.operators import seg8_gemm as base

CONTRACT_VERSION = "seg8_lora_fp32_sm90.v1"
CONTRACT_ID = f"rlkernel.gemm.{CONTRACT_VERSION}"
BASE_CONTRACT = base.CONTRACT_VERSION
HARDWARE_SCOPE = base.HARDWARE_SCOPE

# One LoRA k-tile: the rank (per slice) is zero-padded to 64 and reduced by one FP32 WGMMA k-loop
# of 4 k-steps (scale-d = 0 first, ascending), i.e. R(pad64(.), pad64(.), 1).
LORA_K_TILE = 64
MAX_SMALL_OPERAND = 64  # slices * rank (u, v columns) fit one LoRA k-tile
LORA_TERM_FORWARD = "y = bf16(fl32(root + fl32(s * R(pad64(u_i), pad64(B_i), 1))))"
LORA_TERM_DX = "dX = bf16(fl32(root + R(pad64(v), pad64(A^T), 1)))"
SMALL_OPERAND_ROUNDING = {"u": "bf16(R(x, A, S))", "v": "bf16(fl32(s * R(g, Bbd^T, S)))"}
# Row-parallel TP rank payload for the fixed-tree collective: FP32 [M, N + slices * rank] =
# [R(x_r, W_r, 8 / tp) | R(x_r, A_r, 8 / tp)]; u, l and y follow on the folded roots.
ROW_PARALLEL_PAYLOAD = "fp32 [M, N + slices*rank] = [base rank root | u rank root]"
# Token reductions (dA, dB) use 8 equal segments of M / 8.
TOKEN_SEGMENTS = base.SEGMENTS
TOKEN_MULTIPLE = base.SEGMENTS * base.SEGMENT_MULTIPLE  # M % 512 == 0


__all__ = [
    "BASE_CONTRACT",
    "CONTRACT_ID",
    "CONTRACT_VERSION",
    "HARDWARE_SCOPE",
    "LORA_K_TILE",
    "LORA_TERM_DX",
    "LORA_TERM_FORWARD",
    "MAX_SMALL_OPERAND",
    "ROW_PARALLEL_PAYLOAD",
    "SMALL_OPERAND_ROUNDING",
    "TOKEN_MULTIPLE",
    "TOKEN_SEGMENTS",
]
