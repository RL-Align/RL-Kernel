# SPDX-License-Identifier: Apache-2.0
"""MoE operator interfaces (Task 26 EP backward lives in ``ep_backward``)."""

from rl_engine.ops.moe.ep_backward import (
    EPBackwardResult,
    apply_local_expert_backward,
    combine_ep_input_gradients,
    compute_ep_slot_gradients,
    dispatch_slot_gradients_to_experts,
    ep_moe_backward,
    pack_ep_slot_gradients,
    reference_single_device_moe_backward,
    return_expert_input_gradients,
    unpack_ep_slot_gradients,
)
from rl_engine.ops.moe.ep_overlap import (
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
    "EPBackwardResult",
    "EPOverlapBackwardResult",
    "EPOverlapForwardResult",
    "EPOverlapPlan",
    "EPOverlapRunStats",
    "NodeTopology",
    "apply_local_expert_backward",
    "build_ep_overlap_plan",
    "combine_ep_input_gradients",
    "compute_ep_slot_gradients",
    "dispatch_slot_gradients_to_experts",
    "ep_moe_backward",
    "ep_moe_backward_overlapped",
    "ep_moe_forward_overlapped",
    "pack_ep_slot_gradients",
    "reference_single_device_moe_backward",
    "return_expert_input_gradients",
    "return_and_combine_overlapped",
    "unpack_ep_slot_gradients",
]
