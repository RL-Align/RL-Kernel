# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Semantic interface for chunked EP communication/computation overlap (Task 27).

Re-exports the overlap pipeline from
``rl_engine.distributed.algorithms.expert_parallel_overlap`` for MoE layers and
training/rollout adapters. The synchronous Task 24/26 entry points remain the reference
paths; overlapped results are bitwise identical.
"""

from rl_engine.distributed.algorithms.expert_parallel_overlap import (
    ChunkedEPTransport,
    EPOverlapBackwardResult,
    EPOverlapForwardResult,
    EPOverlapPlan,
    EPOverlapRunStats,
    NodeTopology,
    build_ep_overlap_plan,
    dispatch_overlapped,
    ep_moe_backward_overlapped,
    ep_moe_forward_overlapped,
    return_and_combine_overlapped,
)

__all__ = [
    "ChunkedEPTransport",
    "EPOverlapBackwardResult",
    "EPOverlapForwardResult",
    "EPOverlapPlan",
    "EPOverlapRunStats",
    "NodeTopology",
    "build_ep_overlap_plan",
    "dispatch_overlapped",
    "ep_moe_backward_overlapped",
    "ep_moe_forward_overlapped",
    "return_and_combine_overlapped",
]
