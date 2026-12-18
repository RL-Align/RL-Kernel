# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU reference for the MoE router contract (RFC #642 task 29).

The reference performs every step of ``MoERouterContract`` in the declared
order, so a device kernel can be checked against it: expert IDs and slots must
match exactly, and weights within the shared FP32 tolerance. It covers the
router only: no gate projection, dispatch or combine.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from rl_engine.contracts.operators.moe_router import MoERouterContract, MoERouterContractError


@dataclass(frozen=True)
class RouterResult:
    """``expert_ids`` int64 ``[num_tokens, top_k]``; ``weights`` FP32, same shape."""

    expert_ids: torch.Tensor
    weights: torch.Tensor


def _require_cpu(value: torch.Tensor) -> None:
    if value.device.type != "cpu":
        raise MoERouterContractError("the MoE router reference requires CPU tensors")


def _require_subnormals() -> None:
    # The contract keeps subnormals; refuse to run if the caller turned on CPU flushing.
    tiny = torch.tensor(2.0**-65, dtype=torch.float32)
    if (tiny * tiny).item() == 0.0:
        raise MoERouterContractError(
            "CPU subnormal flushing is on; call torch.set_flush_denormal(False)"
        )


def adjacent_tree(values: torch.Tensor) -> torch.Tensor:
    """Sum dimension 1 by adjacent pairs, carrying an odd last value up unchanged.

    ``[a, b, c, d, e]`` sums as ``((a + b) + (c + d)) + e``. There is no zero
    padding, because ``-0.0 + 0.0`` would turn a -0.0 into +0.0.
    """
    nodes = list(values.unbind(dim=1))
    while len(nodes) > 1:
        merged = [nodes[i] + nodes[i + 1] for i in range(0, len(nodes) - 1, 2)]
        if len(nodes) % 2:
            merged.append(nodes[-1])
        nodes = merged
    return nodes[0]


def select_experts(contract: MoERouterContract, logits: torch.Tensor) -> torch.Tensor:
    """Top-k expert IDs in slot order: logit descending, then expert ID ascending."""
    _require_cpu(logits)
    contract.validate_logits(logits)
    # -0.0 + 0.0 is +0.0, so signed zeros become equal keys and the stable sort
    # keeps the lower expert ID first.
    keys = logits + 0.0
    return torch.argsort(keys, dim=1, descending=True, stable=True)[:, : contract.top_k]


def _row_weights(row: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    exponentials = torch.exp(row - row.max(dim=1, keepdim=True).values)
    probabilities = exponentials / adjacent_tree(exponentials).unsqueeze(1)
    selected = probabilities.gather(1, ids)
    return selected / adjacent_tree(selected).unsqueeze(1)


def route(
    contract: MoERouterContract,
    logits: torch.Tensor,
    expert_ids: torch.Tensor | None = None,
) -> RouterResult:
    """Select experts and compute FP32 weights.

    With ``expert_ids`` (a replayed routing record, R3) the selection is skipped
    and the weights are computed for the given experts in the given slot order.
    """
    _require_cpu(logits)
    contract.validate_logits(logits)
    _require_subnormals()
    if expert_ids is None:
        ids = select_experts(contract, logits)
    else:
        contract.validate_expert_ids(expert_ids, logits.shape[0])
        _require_cpu(expert_ids)
        ids = expert_ids
    # One token at a time, so each token always runs the same code path and its
    # weights cannot depend on batch size or position, whatever the CPU kernels do.
    rows = [_row_weights(logits[t : t + 1], ids[t : t + 1]) for t in range(logits.shape[0])]
    weights = torch.cat(rows) if rows else logits.new_empty((0, contract.top_k))
    return RouterResult(ids, weights)


def route_backward(
    contract: MoERouterContract,
    result: RouterResult,
    grad_weights: torch.Tensor,
) -> torch.Tensor:
    """Gradient of the logits, FP32 ``[num_tokens, num_experts]``.

    For selected expert ``e_s``: ``w_s * (g_s - dot(w, g))``, with the dot
    product summed by ``adjacent_tree`` in slot order. Every other entry is
    exactly zero. The expert choice itself has no gradient.
    """
    weights, ids = result.weights, result.expert_ids
    if grad_weights.dtype != torch.float32 or grad_weights.shape != weights.shape:
        raise MoERouterContractError(
            f"grad_weights must be float32 with shape {tuple(weights.shape)}"
        )
    dot = adjacent_tree(weights * grad_weights).unsqueeze(1)
    grad_selected = weights * (grad_weights - dot)
    grad_logits = torch.zeros(
        (weights.shape[0], contract.num_experts), dtype=torch.float32, device=weights.device
    )
    return grad_logits.scatter_(1, ids, grad_selected)


class _RouterFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, contract, expert_ids):
        result = route(contract, logits, expert_ids)
        ctx.contract = contract
        ctx.save_for_backward(result.expert_ids, result.weights)
        ctx.mark_non_differentiable(result.expert_ids)
        return result.expert_ids, result.weights

    @staticmethod
    def backward(ctx, grad_ids, grad_weights):
        del grad_ids
        ids, weights = ctx.saved_tensors
        grad = route_backward(ctx.contract, RouterResult(ids, weights), grad_weights.float())
        return grad, None, None


class NativeMoERouterOp:
    """Registry and gtest entry for the reference router, on any device.

    Inputs are copied to the CPU and results copied back. Lower-precision
    logits are converted to FP32 first; the conversion is exact.
    """

    op_class = "reduction"

    def __call__(self, logits: torch.Tensor, top_k: int = 8) -> torch.Tensor:
        return self.forward(logits, top_k)

    def route(
        self,
        logits: torch.Tensor,
        top_k: int = 8,
        expert_ids: torch.Tensor | None = None,
    ) -> RouterResult:
        """Expert IDs and weights per slot (the layout SGLang uses)."""
        contract = MoERouterContract(logits.shape[-1], top_k)
        device = logits.device
        cpu_ids = None if expert_ids is None else expert_ids.cpu()
        ids, weights = _RouterFunction.apply(logits.float().cpu(), contract, cpu_ids)
        return RouterResult(ids.to(device), weights.to(device))

    def forward(self, logits: torch.Tensor, top_k: int = 8) -> torch.Tensor:
        """Dense FP32 ``[num_tokens, num_experts]`` weights, zero where not selected.

        This is the layout Megatron's router returns.
        """
        result = self.route(logits, top_k)
        dense = logits.new_zeros(logits.shape, dtype=torch.float32)
        return dense.scatter(1, result.expert_ids, result.weights)

    def forward_fp32(self, logits: torch.Tensor, top_k: int = 8) -> torch.Tensor:
        return self.forward(logits.float(), top_k)
