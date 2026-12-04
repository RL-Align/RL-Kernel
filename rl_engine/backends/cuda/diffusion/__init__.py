# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Native CUDA binding for the BAGEL WS1 SDE step."""

from collections.abc import Sequence

import torch
from torch.autograd.function import once_differentiable

from rl_engine.backends.extension import _C
from rl_engine.contracts.operators.bagel_flow_sde import BagelSDEStep, validate_inputs


def _cuda_latent(tensor: torch.Tensor, save: bool) -> torch.Tensor:
    value = tensor.float().resolve_neg().contiguous()
    return value.clone() if save and value.is_inference() else value


def _device_lengths(lengths: tuple[int, ...] | None, device: torch.device) -> torch.Tensor | None:
    if lengths is None:
        return None
    with torch.cuda.device(device):
        if not torch.cuda.is_current_stream_capturing():
            return torch.tensor(lengths, dtype=torch.int32, device=device)
        # Capture scalar fills instead of a host transfer. Lengths are fixed for this graph.
        counts = torch.empty(len(lengths), dtype=torch.int32, device=device)
        for row, length in enumerate(lengths):
            counts[row].fill_(length)
        return counts


class _BagelFlowSDE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sample, velocity, data, lengths, step, replay):
        params = (step.timestep, step.next_timestep, step.noise_level)
        action, logp = _C.bagel_flow_sde_forward(sample, velocity, data, lengths, *params, replay)
        ctx.save_for_backward(sample, velocity, action, lengths)
        ctx.params = params
        ctx.mark_non_differentiable(action)
        ctx.set_materialize_grads(False)
        return action, logp

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_action, grad_logp):
        if grad_logp is None:
            return (None,) * 6
        sample, velocity, action, lengths = ctx.saved_tensors
        dx, dv = _C.bagel_flow_sde_backward(
            sample, velocity, action, grad_logp.resolve_neg().contiguous(), lengths, *ctx.params
        )
        return dx, dv, None, None, None, None


class BagelFlowSDECUDA:
    """CUDA sampling, scoring, and first-order logp gradients."""

    backend_id = "rlkernel.cuda.bagel_flow_sde_step_logp"
    op_class = "reduction"
    fallback = False

    def __init__(self) -> None:
        if not all(
            hasattr(_C, name) for name in ("bagel_flow_sde_forward", "bagel_flow_sde_backward")
        ):
            raise RuntimeError("build the NVIDIA CUDA extension to use the BAGEL SDE operator")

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
        if not sample.is_cuda or torch.version.hip is not None:
            raise ValueError("the BAGEL CUDA backend requires an NVIDIA CUDA tensor")
        data, lengths = validate_inputs(sample, velocity, noise, observed_next, valid_tokens)
        save = torch.is_grad_enabled() and (sample.requires_grad or velocity.requires_grad)
        return _BagelFlowSDE.apply(
            _cuda_latent(sample, save),
            _cuda_latent(velocity, save),
            data.resolve_neg().contiguous(),
            _device_lengths(lengths, sample.device),
            step,
            observed_next is not None,
        )
