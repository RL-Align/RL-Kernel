# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Independent mathematical reference and native PyTorch timing baseline."""

import torch
from torch.nn import functional as F

from rl_engine.contracts.operators.mot_routed_gemm import validate_mot_routed_gemm


def _routed_linear(
    x: torch.Tensor,
    und_weight: torch.Tensor,
    gen_weight: torch.Tensor,
    und_indices: torch.Tensor,
    gen_indices: torch.Tensor,
    und_bias: torch.Tensor | None = None,
    gen_bias: torch.Tensor | None = None,
    gen_lora_a: torch.Tensor | None = None,
    gen_lora_b: torch.Tensor | None = None,
    gen_lora_scale: float = 1.0,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    def cast(tensor):
        return tensor.to(dtype) if tensor is not None else None

    und, gen = validate_mot_routed_gemm(
        x,
        und_weight,
        gen_weight,
        und_indices,
        gen_indices,
        und_bias,
        gen_bias,
        gen_lora_a,
        gen_lora_b,
        gen_lora_scale,
        allowed_dtypes=(torch.bfloat16, torch.float32, torch.float64),
    )
    x_und, x_gen = x[und].to(dtype), x[gen].to(dtype)
    y_und = F.linear(x_und, cast(und_weight), cast(und_bias))
    y_gen = F.linear(x_gen, cast(gen_weight), cast(gen_bias))
    if gen_lora_a is not None:
        hidden = F.linear(x_gen, cast(gen_lora_a))
        y_gen = y_gen + gen_lora_scale * F.linear(hidden, cast(gen_lora_b))
    y = torch.empty((x.shape[0], und_weight.shape[0]), dtype=dtype, device=x.device)
    y[und], y[gen] = y_und, y_gen
    return y


class MotRoutedGemmReferenceOp:
    """Evaluate the routed projection and its autograd VJP in FP64.

    Pass FP64 leaves to obtain FP64 gradients before any cast back to the input dtype.
    """

    def __call__(self, *args, **kwargs) -> torch.Tensor:
        return _routed_linear(*args, **kwargs, dtype=torch.float64)


class NativeMotRoutedGemmOp:
    """Native BF16 routed F.linear baseline, including native fused bias."""

    def __call__(self, *args, **kwargs) -> torch.Tensor:
        return _routed_linear(*args, **kwargs, dtype=torch.bfloat16)
