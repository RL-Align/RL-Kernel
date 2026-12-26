# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""MoE router contract for RFC #642 task 29: scores, stable top-k and ties.

The router turns one token's expert logits into the ``top_k`` experts it is
sent to (in a fixed slot order) and one FP32 weight per slot. Training and
rollout must get the same experts, slots and weights, so this contract writes
down every step where the two could round or order differently. The gate
projection that produces the logits is out of scope (tasks 12 and 13).

The weight arithmetic is the routing part of ``moe.softmax_fixed_tree.v1``
(#710), so CUDA and Ascend share one profile.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

MOE_ROUTER_CONTRACT_VERSION = "moe.router.v1"


class MoERouterContractError(ValueError):
    """A router profile or a router input is invalid."""


def _count(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise MoERouterContractError(f"{name} must be a positive integer; got {value!r}")


@dataclass(frozen=True)
class MoERouterContract:
    """Router rules. A token's result must not depend on batch size or token order.

    Selection: take the ``top_k`` largest FP32 logits. Equal logits go to the
    lower expert ID, and -0.0 counts as equal to +0.0. Slot ``s`` holds the
    ``s``-th expert in this order.

    Weights (FP32): ``e_i = exp(logit_i - max(logits))`` for every expert,
    ``p_i = e_i / sum(e)``, then each selected ``p`` is divided by the sum of
    the selected ``p``. Sums use a fixed pairwise order: add neighbours
    ``(0, 1), (2, 3), ...``, carry an odd last value up unchanged, repeat. The
    all-expert sum runs in expert-ID order, the selected sum in slot order.

    Backward: the gradient of the logits is exactly zero for experts that were
    not selected. For slot ``s`` it is ``w_s * (g_s - dot(w, g))``, with the
    dot product summed in the same pairwise order over slots.
    """

    num_experts: int
    top_k: int
    version: str = MOE_ROUTER_CONTRACT_VERSION
    logits_dtype: str = "float32"
    selection_order: str = "logit_descending"
    tie_break: str = "expert_id_ascending"
    signed_zero: str = "equal"
    weight_formula: str = "softmax_all_renorm"
    reduction_tree: str = "adjacent_pairs_odd_carry"
    weight_dtype: str = "float32"
    subnormal_mode: str = "preserve"

    def __post_init__(self) -> None:
        _count("num_experts", self.num_experts)
        _count("top_k", self.top_k)
        if self.top_k > self.num_experts:
            raise MoERouterContractError("top_k must not exceed num_experts")
        for name, expected in (
            ("version", MOE_ROUTER_CONTRACT_VERSION),
            ("logits_dtype", "float32"),
            ("selection_order", "logit_descending"),
            ("tie_break", "expert_id_ascending"),
            ("signed_zero", "equal"),
            ("weight_formula", "softmax_all_renorm"),
            ("reduction_tree", "adjacent_pairs_odd_carry"),
            ("weight_dtype", "float32"),
            ("subnormal_mode", "preserve"),
        ):
            if getattr(self, name) != expected:
                raise MoERouterContractError(f"unsupported {name}: expected {expected!r}")

    def validate_logits(self, logits: torch.Tensor) -> None:
        """Reject inputs the contract does not define: wrong shape or dtype, NaN, inf."""
        if not isinstance(logits, torch.Tensor) or logits.layout != torch.strided:
            raise MoERouterContractError("logits must be a strided tensor")
        if logits.ndim != 2 or logits.shape[1] != self.num_experts:
            raise MoERouterContractError(
                f"logits must have shape [num_tokens, {self.num_experts}]; "
                f"got {tuple(logits.shape)}"
            )
        if logits.dtype != torch.float32:
            raise MoERouterContractError(f"logits must be float32; got {logits.dtype}")
        if not bool(torch.isfinite(logits).all()):
            raise MoERouterContractError("logits must contain only finite values")

    def validate_expert_ids(self, expert_ids: torch.Tensor, num_tokens: int) -> None:
        """Check replayed routing (R3): int64 ``[num_tokens, top_k]``, distinct, in range."""
        if not isinstance(expert_ids, torch.Tensor) or expert_ids.dtype != torch.int64:
            raise MoERouterContractError("expert_ids must be an int64 tensor")
        if tuple(expert_ids.shape) != (num_tokens, self.top_k):
            raise MoERouterContractError(
                f"expert_ids must have shape [{num_tokens}, {self.top_k}]; "
                f"got {tuple(expert_ids.shape)}"
            )
        if bool(((expert_ids < 0) | (expert_ids >= self.num_experts)).any()):
            raise MoERouterContractError("expert_ids is out of range")
        ordered = expert_ids.sort(dim=1).values
        if bool((ordered[:, 1:] == ordered[:, :-1]).any()):
            raise MoERouterContractError("expert_ids must select distinct experts per token")
