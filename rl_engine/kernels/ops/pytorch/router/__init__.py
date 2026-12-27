# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from .dsv4_router import route_backward_dx, route_backward_logits, route_topk, sqrt_softplus
from .magi2_moe_router import Magi2RoutePlan, build_route_plan
from .magi2_moe_router import route_backward_logits as route_backward_logits_magi2
from .magi2_moe_router import route_topk as route_topk_magi2
from .magi2_moe_router import sigmoid_fixed

__all__ = [
    "Magi2RoutePlan",
    "build_route_plan",
    "route_backward_dx",
    "route_backward_logits",
    "route_backward_logits_magi2",
    "route_topk",
    "route_topk_magi2",
    "sigmoid_fixed",
    "sqrt_softplus",
]
