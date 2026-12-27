# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Constants of the SM100 (Blackwell) seg8 contracts ``seg8_fp32_sm100.v1`` and
``seg8_lora_fp32_sm100.v1``.

``docs/contracts/seg8-fp32-sm100.md`` is the normative text. The structure is that of the SM90
contracts (``seg8_gemm`` / ``seg8_lora``): 8 fixed K segments, ascending k in steps of 16, the
canonical FP32 tree, one BF16 rounding, the LoRA term at the FP32 root. The k-step instruction is
``tcgen05.mma`` instead of WGMMA, so the bytes are a separate contract: H100 and B200 results are
not compared bit for bit, and a trainer / rollout pair must run the same one.
"""

from __future__ import annotations

from rl_engine.contracts.operators import seg8_gemm as _sm90

CONTRACT_VERSION = "seg8_fp32_sm100.v1"
CONTRACT_ID = f"rlkernel.gemm.{CONTRACT_VERSION}"
LORA_CONTRACT_VERSION = "seg8_lora_fp32_sm100.v1"
LORA_CONTRACT_ID = f"rlkernel.gemm.{LORA_CONTRACT_VERSION}"
HARDWARE_SCOPE = "sm100"

# Kernel sources of the contracts and their SHA-1 in this order (``tests/contracts/operators/
# test_seg8_sm100_contract.py`` recomputes it): the source identity the evidence ids name.
SOURCES = (
    "csrc/cuda/gemm/seg8_sm100.cuh",
    "csrc/cuda/gemm/seg8_sm100_host.cuh",
    "csrc/cuda/gemm/seg8_gemm_sm100.cu",
    "csrc/cuda/gemm/seg8_qkvg_f2_sm100.cu",
    "csrc/cuda/gemm/seg8_gateup_swiglu_sm100.cu",
    "csrc/cuda/logprob/softcap_linear_logp_sm100.cu",
)
SOURCE_ID = "6e05c4143c499bb5af752ea0dc58ef5663e6009d"

INSTRUCTION = "tcgen05.mma.kind::f16"
# On SM100 this gives the bits of INSTRUCTION; the simulated reference runs it.
REFERENCE_INSTRUCTION = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"

# Shared with the SM90 contract.
SEGMENTS = _sm90.SEGMENTS
INSTRUCTION_K = _sm90.INSTRUCTION_K
SEGMENT_MULTIPLE = _sm90.SEGMENT_MULTIPLE
CANONICAL_TREE = _sm90.CANONICAL_TREE
ACCUMULATION_DTYPE = _sm90.ACCUMULATION_DTYPE
OUTPUT_ROUNDING = _sm90.OUTPUT_ROUNDING
SUBTREE_SIZES = _sm90.SUBTREE_SIZES

# Tile configuration (schedule only): one CTA, or a cluster pair, per 128 or 256 rows x 256 columns.
TILE_M = 128
TILE_N = 256
TILE_K = 64
CTA_GROUPS = (1, 2)

__all__ = [
    "ACCUMULATION_DTYPE",
    "CANONICAL_TREE",
    "CONTRACT_ID",
    "CONTRACT_VERSION",
    "CTA_GROUPS",
    "HARDWARE_SCOPE",
    "INSTRUCTION",
    "INSTRUCTION_K",
    "LORA_CONTRACT_ID",
    "LORA_CONTRACT_VERSION",
    "OUTPUT_ROUNDING",
    "REFERENCE_INSTRUCTION",
    "SEGMENTS",
    "SOURCES",
    "SOURCE_ID",
    "SEGMENT_MULTIPLE",
    "SUBTREE_SIZES",
    "TILE_K",
    "TILE_M",
    "TILE_N",
]
