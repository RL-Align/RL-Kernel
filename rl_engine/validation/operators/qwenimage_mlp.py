# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Shared native control and forward/backward calls for Qwen-Image MLP validation."""

import torch

from rl_engine.backends.extension import _C
from rl_engine.ops.autograd.canonical_backward import canonical_backward_session
from rl_engine.validation.fixtures.qwenimage_mlp import canonical_mlp_indices


def native_mlp(x, up_weight, up_bias, down_weight, down_bias, grad, keys):
    """Evaluate the WS1 tree using the existing pre-output and BF16 dX entries."""
    hidden, pre = _C.mlp_up_gemm_gelu_cuda_forward(x, up_weight, up_bias, True)
    _, partial = _C.mlp_up_gemm_gelu_cuda_forward(hidden, down_weight, None, True)
    y = (partial + down_bias.float()).to(x.dtype)
    dh = _C.mlp_up_gemm_gelu_cuda_dx(grad, down_weight)
    gate = _C.mlp_up_gemm_gelu_cuda_gate(dh, pre)
    dx = _C.mlp_up_gemm_gelu_cuda_dx(gate, up_weight)
    order = canonical_mlp_indices(keys)
    return (
        y[order],
        dx[order],
        _C.mlp_up_gemm_gelu_cuda_dw(gate[order], x[order]),
        _C.mlp_up_gemm_gelu_cuda_db(gate[order]).to(x.dtype),
        _C.mlp_up_gemm_gelu_cuda_dw(grad[order], hidden[order]),
        _C.mlp_up_gemm_gelu_cuda_db(grad[order]).to(x.dtype),
    )


def mlp_calls(op, x, parameters, grad, keys, cuts, parameter_id="mlp"):
    """Keep fixture preparation outside timing and retain each layout's calls."""

    def project():
        return tuple(op(x[start:stop], *parameters) for start, stop in cuts)

    def forward_backward():
        with canonical_backward_session() as session:
            ys = [
                op(
                    x[start:stop],
                    *parameters,
                    logical_keys=keys[start:stop],
                    parameter_id=parameter_id,
                )
                for start, stop in cuts
            ]
            grads = torch.autograd.grad(
                ys, (x, *parameters), [grad[start:stop] for start, stop in cuts]
            )
        session.validate_complete()
        return tuple(ys), *grads

    return torch.no_grad()(project), forward_backward
