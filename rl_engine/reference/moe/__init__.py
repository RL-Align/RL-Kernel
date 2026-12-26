# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from rl_engine.reference.moe.softmax_topk_router import (
    QWEN4_NORM_TOPK_PROB,
    QWEN4_NUM_EXPERTS,
    QWEN4_ROUTED_SCALING_FACTOR,
    QWEN4_ROUTER_LOGITS_DTYPE,
    QWEN4_TOP_K,
    VLLM_TOPK_SOFTMAX_COMMIT,
    check_qwen4_router_logits,
    lane_layout,
    route_backward_dx,
    route_backward_logits,
    route_softmax,
    route_topk,
)

__all__ = [
    "QWEN4_NORM_TOPK_PROB",
    "QWEN4_NUM_EXPERTS",
    "QWEN4_ROUTED_SCALING_FACTOR",
    "QWEN4_ROUTER_LOGITS_DTYPE",
    "QWEN4_TOP_K",
    "VLLM_TOPK_SOFTMAX_COMMIT",
    "check_qwen4_router_logits",
    "lane_layout",
    "route_backward_dx",
    "route_backward_logits",
    "route_softmax",
    "route_topk",
]
