# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Native CUDA binding for the BAGEL WS1 SDE step."""

from collections.abc import Sequence

import torch
from torch.autograd.function import once_differentiable

from rl_engine.backends.extension import _C
from rl_engine.contracts.operators.bagel_flow_sde import BagelSDEStep, validate_inputs


def _cuda_latent(tensor: torch.Tensor, save: bool) -> torch.Tensor:
    value = tensor.resolve_neg().contiguous()
    return value.clone() if save and value.is_inference() else value


def _length_tensor(lengths: tuple[int, ...] | None, device: torch.device) -> torch.Tensor | None:
    if lengths is None:
        return None
    if len(lengths) <= 8:
        # The binding passes these lengths as kernel arguments, including in a graph.
        return torch.tensor(lengths, dtype=torch.int32, device="cpu")
    with torch.cuda.device(device):
        if not torch.cuda.is_current_stream_capturing():
            return torch.tensor(lengths, dtype=torch.int32, device=device)
        # Capture fills on the SDE stream so replay rewrites counts before the kernels read them.
        counts = torch.empty(len(lengths), dtype=torch.int32, device=device)
        for row, length in enumerate(lengths):
            counts[row].fill_(length)
        return counts


class _BagelFlowSDE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sample, velocity, data, lengths, t, next_t, eta, replay):
        action, logp = _C.bagel_flow_sde_forward(
            sample, velocity, data, lengths, t, next_t, eta, replay
        )
        ctx.save_for_backward(sample, velocity, action, lengths)
        ctx.params = (t, next_t, eta)
        ctx.mark_non_differentiable(action)
        ctx.set_materialize_grads(False)
        return action, logp

    @staticmethod
    @once_differentiable
    def backward(ctx, _grad_action, grad_logp):
        if grad_logp is None:
            return (None,) * 8
        sample, velocity, action, lengths = ctx.saved_tensors
        dx, dv = _C.bagel_flow_sde_backward(
            sample,
            velocity,
            action,
            grad_logp.resolve_neg().contiguous(),
            lengths,
            *ctx.params,
            *ctx.needs_input_grad[:2],
        )
        return (dx, dv) + (None,) * 6


class BagelFlowSDECUDA:
    """CUDA sampling, scoring, and first-order logp gradients."""

    backend_id = "rlkernel.cuda.bagel_flow_sde_step_logp"
    op_class = "reduction"

    def __init__(self) -> None:
        if not hasattr(_C, "bagel_flow_sde_forward"):
            raise RuntimeError(
                "BAGEL SDE requires the NVIDIA CUDA extension with fast math disabled"
            )

    def __call__(
        self,
        sample: torch.Tensor,
        velocity: torch.Tensor,
        step: BagelSDEStep,
        *,
        noise: torch.Tensor | None = None,
        observed_next: torch.Tensor | None = None,
        valid_tokens: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not sample.is_cuda:
            raise ValueError("the BAGEL CUDA backend requires a CUDA tensor")
        data, lengths = validate_inputs(sample, velocity, noise, observed_next, valid_tokens)
        if lengths is not None and min(lengths) == sample.size(1):
            lengths = None
        needs_grad = torch.is_grad_enabled() and (sample.requires_grad or velocity.requires_grad)
        forward = _BagelFlowSDE.apply if needs_grad else _C.bagel_flow_sde_forward
        return forward(
            _cuda_latent(sample, needs_grad),
            _cuda_latent(velocity, needs_grad),
            data.resolve_neg().contiguous(),
            _length_tensor(lengths, sample.device),
            step.timestep,
            step.next_timestep,
            step.noise_level,
            observed_next is not None,
        )
