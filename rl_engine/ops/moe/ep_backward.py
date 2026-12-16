# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Semantic interface for deterministic EP MoE backward and input-gradient combine.

Task 26 of RL-Kernel issue #563. The numerical/orchestration implementation lives in
``rl_engine.distributed.algorithms.expert_parallel_backward`` next to the Task 24 EP
plan; this module is the stable ``rl_engine.ops.moe`` entry point used by model layers
and training/rollout adapters:

- :func:`compute_ep_slot_gradients`: gate-weighted expert-output gradients and gate
  weight gradients from ``grad_output`` and canonical slot outputs.
- :func:`dispatch_slot_gradients_to_experts` /
  :func:`return_expert_input_gradients`: route ``dy`` and returned ``dX`` through the
  saved forward EP plan with atomic cross-rank handshakes.
- :func:`apply_local_expert_backward`: local expert VJP per contiguous expert slice.
- :func:`combine_ep_input_gradients`: fixed-order FP32 combine of slot input gradients
  plus other MoE branch gradients (shared expert / residual).
- :func:`ep_moe_backward`: full-layer convenience path returning an
  :class:`EPBackwardResult`.
"""

from rl_engine.distributed.algorithms.expert_parallel_backward import (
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
