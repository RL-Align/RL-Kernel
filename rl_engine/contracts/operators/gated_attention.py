# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Constants of the Muse Glimmer gated attention contract (RFC #501 F4).

``docs/contracts/global-gated-attention.md`` is the normative text; this module is the one
place the CUDA and Triton dispatch code reads the bit-relevant constants from. Changing any
value changes output bytes and requires re-running the full correctness, CUDA == Triton and
invariance suites.
"""

from __future__ import annotations

import math
import struct

CONTRACT_ID = "rlkernel.museglimmer.gated_attention.v1"

HEAD_DIM = 128
NUM_Q_HEADS = 32
NUM_KV_HEADS = 2
GQA_GROUP = NUM_Q_HEADS // NUM_KV_HEADS
PAGE_SIZE = 16
MAX_CONTEXT = 131072
LOCAL_WINDOW = 2048

# Key axis: 64-key blocks inside 512-key chunks, both aligned to absolute key position 0.
BLOCK_N = 64
CHUNK_KV = 512

# Backward: dK/dV partials per (canonical Q-head group, canonical query chunk).
CANONICAL_HEAD_GROUP = 4
CANONICAL_QUERY_CHUNKS = 8

SOFTMAX_SCALE = HEAD_DIM**-0.5


def fp32(value: float) -> float:
    """Round a double once to FP32 (round to nearest even)."""

    return struct.unpack("<f", struct.pack("<f", value))[0]


def fp32_hex(value: float) -> str:
    return "0x%08X" % struct.unpack("<I", struct.pack("<f", value))[0]


SCALE_LOG2 = fp32(SOFTMAX_SCALE * math.log2(math.e))
SM_SCALE = fp32(SOFTMAX_SCALE)
LOG2E = fp32(math.log2(math.e))

# Fixed launch schedules per role (block sizes and warps). The forward schedules do not
# change bytes by construction; the backward query tile is part of the dK/dV reduction.
SCHEDULES = {
    "fwd_monolithic": {"BLOCK_M": 64, "num_warps": 4},
    "fwd_split": {"BLOCK_M": 16, "num_warps": 1},
    "fwd_merge": {"num_warps": 1},
    "bwd_preprocess": {"BLOCK_T": 16, "num_warps": 4},
    "bwd_dq": {"BLOCK_M": 64, "num_warps": 4},
    "bwd_dkdv": {"BLOCK_M": 64, "num_warps": 4},
    "bwd_combine": {"num_warps": 1},
}

# Contract section 9 (formal): per-(tensor, sequence, head) normalized-error thresholds
# ``‖c - r‖ / ‖r‖``, twice the worst error of the pinned eager BF16 path against FP64 on the
# calibration matrix (lengths 1, 2+3, 64, 65+127+1, 513+40, 1100, 2048; three seeds;
# runs/f4-s2-calib-003), rounded up.
TAU = {"y": 0.034, "dq": 1.72, "dk": 0.036, "dv": 0.033, "dgate": 0.035}

# Auxiliary, not a gate: the same metric with the denominator floored at 0.1 x the RMS slice
# norm, calibrated the same way (runs/f4-s2-calib-004).
TAU_FLOORED = {"y": 0.034, "dq": 0.088, "dk": 0.036, "dv": 0.033, "dgate": 0.035}
FLOOR_FRACTION = 0.1

CONSTANTS_HEX = {
    "SCALE_LOG2": fp32_hex(SCALE_LOG2),
    "SM_SCALE": fp32_hex(SM_SCALE),
    "LOG2E": fp32_hex(LOG2E),
}

__all__ = [
    "BLOCK_N",
    "CANONICAL_HEAD_GROUP",
    "CANONICAL_QUERY_CHUNKS",
    "CHUNK_KV",
    "CONSTANTS_HEX",
    "CONTRACT_ID",
    "GQA_GROUP",
    "HEAD_DIM",
    "LOG2E",
    "LOCAL_WINDOW",
    "MAX_CONTEXT",
    "NUM_KV_HEADS",
    "NUM_Q_HEADS",
    "PAGE_SIZE",
    "SCALE_LOG2",
    "SCHEDULES",
    "SM_SCALE",
    "SOFTMAX_SCALE",
    "FLOOR_FRACTION",
    "TAU",
    "TAU_FLOORED",
    "fp32",
    "fp32_hex",
]
