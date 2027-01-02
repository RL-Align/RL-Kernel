# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 Preview Triton router operators."""

from .magi2_moe_router import (
    build_route_plan_triton,
    route_backward_logits_triton,
    route_topk_triton,
)

__all__ = [
    "build_route_plan_triton",
    "route_backward_logits_triton",
    "route_topk_triton",
]
