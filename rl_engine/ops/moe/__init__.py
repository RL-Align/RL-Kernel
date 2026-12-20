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

__all__ = [
    "EPBackwardResult",
    "apply_local_expert_backward",
    "combine_ep_input_gradients",
    "compute_ep_slot_gradients",
    "dispatch_slot_gradients_to_experts",
    "ep_moe_backward",
    "pack_ep_slot_gradients",
    "reference_single_device_moe_backward",
    "return_expert_input_gradients",
    "unpack_ep_slot_gradients",
]
