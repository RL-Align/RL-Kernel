# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tensor and routing validation for BAGEL's two-expert projection."""

import math

import torch


def validate_mot_routed_gemm(
    x: torch.Tensor,
    und_weight: torch.Tensor,
    gen_weight: torch.Tensor,
    und_indices: torch.Tensor,
    gen_indices: torch.Tensor,
    und_bias: torch.Tensor | None,
    gen_bias: torch.Tensor | None,
    gen_lora_a: torch.Tensor | None,
    gen_lora_b: torch.Tensor | None,
    gen_lora_scale: float,
    *,
    allowed_dtypes: tuple[torch.dtype, ...] = (torch.bfloat16,),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate the routed projection inputs and return the two normalized routes."""
    if x.ndim != 2 or und_weight.ndim != 2 or gen_weight.ndim != 2:
        raise ValueError("x and both expert weights must be 2-D")
    if und_weight.shape != gen_weight.shape or und_weight.shape[1] != x.shape[1]:
        raise ValueError("both weights must have shape [N, K] matching x [T, K]")

    n, k = und_weight.shape
    if (und_bias is None) != (gen_bias is None):
        raise ValueError("und_bias and gen_bias must be provided together")
    if und_bias is not None and (und_bias.shape != (n,) or gen_bias.shape != (n,)):
        raise ValueError("both biases must have shape [N]")

    if (gen_lora_a is None) != (gen_lora_b is None):
        raise ValueError("gen_lora_a and gen_lora_b must be provided together")
    if gen_lora_a is not None:
        if gen_lora_a.ndim != 2 or gen_lora_a.shape[0] <= 0:
            raise ValueError("gen_lora_a must have shape [R, K] with positive rank")
        rank = gen_lora_a.shape[0]
        if gen_lora_a.shape[1] != k or gen_lora_b.shape != (n, rank):
            raise ValueError("gen_lora_a and gen_lora_b must have shapes [R, K] and [N, R]")
    if not isinstance(gen_lora_scale, (float, int)) or not math.isfinite(gen_lora_scale):
        raise ValueError("gen_lora_scale must be a finite Python number")

    for tensor in (x, und_weight, gen_weight, und_bias, gen_bias, gen_lora_a, gen_lora_b):
        if tensor is not None:
            if tensor.dtype not in allowed_dtypes:
                if allowed_dtypes == (torch.bfloat16,):
                    raise TypeError("x, weights, biases and LoRA tensors must have dtype bfloat16")
                raise TypeError(
                    "x, weights, biases and LoRA tensors must have dtype in "
                    + ", ".join(str(dt) for dt in allowed_dtypes)
                )
            if tensor.device != x.device:
                raise ValueError("all tensors must be on x.device")

    for name, indices in (("und_indices", und_indices), ("gen_indices", gen_indices)):
        if not isinstance(indices, torch.Tensor) or indices.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"{name} must be an int32 or int64 tensor")
        if indices.ndim != 1 or indices.device != x.device:
            raise ValueError(f"{name} must be 1-D and on x.device")

    tokens = x.shape[0]
    if und_indices.numel() + gen_indices.numel() != tokens:
        raise ValueError("route lengths must add up to T")
    routes = torch.cat((und_indices, gen_indices))
    if not torch.equal(routes.sort().values, torch.arange(tokens, device=x.device)):
        raise ValueError("routes must partition [0, T) without duplicates or out-of-range indices")
    return und_indices.to(torch.int64), gen_indices.to(torch.int64)
