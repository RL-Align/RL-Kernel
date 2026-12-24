# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Constants of GEMM contract ``seg8_fp32_sm90.v1`` (opt-in, SM90 only).

``docs/contracts/seg8-fp32-sm90.md`` is the normative text. ``C = A @ W.T`` for BF16
``A [M, K]`` and ``W [N, K]``:

* K splits into ``SEGMENTS`` = 8 contiguous segments of ``K / 8``, aligned to the canonical TP8
  shards (row-parallel o_proj 8 x 512, down_proj 8 x 2,496; column-parallel K 6,656 -> 8 x 832).
* Each segment is one FP32 accumulation by ``INSTRUCTION`` k-steps of 16 in ascending k; the first
  k-step of a segment starts the accumulator (``scale-d = 0``).
* The 8 FP32 segment partials fold with ``CANONICAL_TREE`` in FP32 (RNE) and the root rounds to
  BF16 once (RNE). A TP rank folds its own subtree and returns it in FP32; the deterministic
  collective folds rank roots with the top of the same tree.

The bytes depend only on the row of A, the column of W, K and the segment count. M, the batch
composition, the CTA tile, the rasterization and the schedule (how many segments one CTA folds
before the subtree roots are folded by the CTA that arrives last at the tile's ticket, or by the
tree-combine kernel) never change them. The in-instruction order of WGMMA is
unspecified by NVIDIA but fixed on SM90, so the contract holds on SM90 (H100) only and is modelled
by the probe kernel (``rl_engine.reference.gemm.seg8_fp32``).
"""

from __future__ import annotations

CONTRACT_VERSION = "seg8_fp32_sm90.v1"
CONTRACT_ID = f"rlkernel.gemm.{CONTRACT_VERSION}"
HARDWARE_SCOPE = "sm90"

SEGMENTS = 8
INSTRUCTION = "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16"
INSTRUCTION_K = 16
# v1 requires every segment to be a whole number of 64-wide TMA k-tiles (4 k-steps).
SEGMENT_MULTIPLE = 64
CANONICAL_TREE = "((p0+p1)+(p2+p3))+((p4+p5)+(p6+p7))"
ACCUMULATION_DTYPE = "float32"
OUTPUT_ROUNDING = "bf16_rne_once"

# Fixed tile configuration for every M, and the schedule knobs (none of them changes bytes):
# pipeline depth per epilogue and subtree size, grouped rasterization, the 2-CTA cluster along N
# that shares the A tile by TMA multicast, and the persistent grid cap.
TILE_M = 128
TILE_N = 128
TILE_K = 64
# 32 KB TMA stages per subtree size. Single-subtree launches store the root with TMA from a shared
# staging tile (BF16 32 KB, FP32 64 KB; 8-segment subtrees stage in their 64 KB fold buffer);
# launches with several subtrees write FP32 roots from registers to a per-call workspace, where the
# last CTA of each output tile (or the tree-combine kernel) folds them, and single-subtree launches
# left non-persistent by PERSISTENT_MAX_ROUNDS store from registers too.
STAGES = {
    "tma_store_bf16": {8: 5, 4: 6, 2: 6, 1: 6},
    "tma_store_fp32": {8: 5, 4: 5, 2: 5, 1: 5},
    "register_fp32": {8: 5, 4: 7, 2: 7, 1: 7},
    "register_bf16": {8: 5, 4: 7, 2: 7, 1: 7},
}
# One-warpgroup instance for M <= ONE_WG_MAX_M without clusters, register epilogue only (launches
# with several subtrees): rows 64..127 of the single M-tile are all padding, so the second consumer
# warpgroup exits before any WGMMA and the A stage holds 64 rows (24 KB stages instead of 32 KB).
# Same instructions and order for every valid row. Single-subtree (TMA-store) launches keep two
# warpgroups at every M.
ONE_WG_MAX_M = TILE_M // 2
STAGES_ONE_WG = {8: 6, 4: 9, 2: 9, 1: 9}
# Default grid: persistent (one CTA per SM) for 2-CTA-cluster launches with at most
# PERSISTENT_MAX_KTILES k-tiles per work item, more CTAs than SMs and at most
# PERSISTENT_MAX_ROUNDS work items per CTA (ceil(CTAs / SMs)); one CTA per work item otherwise.
PERSISTENT_MAX_KTILES = 104
PERSISTENT_MAX_ROUNDS = 40
# Launches with several subtrees fold their roots inside the GEMM when M <= TICKET_FOLD_MAX_M, or
# when they have two subtrees on at most one wave of CTAs (CTAs <= SMs): one 32-bit arrival ticket
# per output tile and launching stream elects the CTA that folds (schedule only; no atomic
# arithmetic on data). The first TICKET_SLOTS streams of a device get ticket arrays of TICKET_TILES
# tiles. Other launches, other streams and larger launches use the tree-combine kernel (same bytes).
TICKET_FOLD_MAX_M = 8
TICKET_SLOTS = 8
TICKET_TILES = 32768
GROUP_M = 16
CLUSTER_N = (1, 2)
SUBTREE_SIZES = (1, 2, 4, 8)

SUPPORTED_TP = (1, 2, 4, 8)


def segments_for_tp(tp_world: int) -> int:
    """Number of K segments a rank of physical TP ``tp_world`` holds (its subtree size)."""

    if tp_world not in SUPPORTED_TP:
        raise ValueError(f"{CONTRACT_VERSION}: physical TP {tp_world} not in {SUPPORTED_TP}")
    return SEGMENTS // tp_world


def check_reduced_dim(k: int, segments: int = SEGMENTS) -> int:
    """Return the segment length of a reduced dimension ``k`` split into ``segments``."""

    if segments not in SUBTREE_SIZES:
        raise ValueError(f"{CONTRACT_VERSION}: segments must be one of {SUBTREE_SIZES}")
    if k <= 0 or k % segments or (k // segments) % SEGMENT_MULTIPLE:
        raise ValueError(
            f"{CONTRACT_VERSION}: reduced dimension {k} does not split into {segments} segments "
            f"that are multiples of {SEGMENT_MULTIPLE}"
        )
    return k // segments


__all__ = [
    "ACCUMULATION_DTYPE",
    "CANONICAL_TREE",
    "CLUSTER_N",
    "CONTRACT_ID",
    "CONTRACT_VERSION",
    "GROUP_M",
    "HARDWARE_SCOPE",
    "INSTRUCTION",
    "INSTRUCTION_K",
    "ONE_WG_MAX_M",
    "OUTPUT_ROUNDING",
    "PERSISTENT_MAX_KTILES",
    "PERSISTENT_MAX_ROUNDS",
    "SEGMENTS",
    "SEGMENT_MULTIPLE",
    "STAGES",
    "STAGES_ONE_WG",
    "SUBTREE_SIZES",
    "SUPPORTED_TP",
    "TICKET_FOLD_MAX_M",
    "TICKET_SLOTS",
    "TICKET_TILES",
    "TILE_K",
    "TILE_M",
    "TILE_N",
    "check_reduced_dim",
    "segments_for_tp",
]
