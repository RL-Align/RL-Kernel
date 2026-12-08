# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from .dsv4_router import (
    gather_dgrad,
    route_backward_dx,
    route_backward_logits,
    route_topk,
    sqrt_softplus,
)
from .k31_router import route_backward_dx as k31_route_backward_dx
from .k31_router import route_backward_logits as k31_route_backward_logits
from .k31_router import route_topk as k31_route_topk
from .k31_router import sigmoid_score

__all__ = [
    "gather_dgrad",
    "k31_route_backward_dx",
    "k31_route_backward_logits",
    "k31_route_topk",
    "route_backward_dx",
    "route_backward_logits",
    "route_topk",
    "sigmoid_score",
    "sqrt_softplus",
]
