# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Q/K RMSNorm and 4-axis RoPE with one rounding to BF16.

The arithmetic follows ``Flux3RMSNorm`` and ``apply_rope`` of
``miles/backends/fsdp_utils/models/native/flux3_image/modeling.py``,
radixark/miles_diffusion 300da2ae78bf, by the Miles authors.
"""

from __future__ import annotations

import torch

from rl_engine.ops.rope.multi_axis_rope import multi_axis_rope


def qk_norm_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    eps: float,
    backend: str = "triton",
) -> torch.Tensor:
    """Normalize each head of Q or K, multiply by ``weight``, rotate and round once to BF16.

    ``x`` is BF16 ``[B, S, H, D]``, ``D`` a power of two from 2 to 128, and ``weight`` BF16
    ``[D]``; ``cos`` and ``sin`` are FP32 ``[S, D/2]`` or ``[B, S, D/2]``; ``backend`` is that
    of ``multi_axis_rope``.
    Tensor values, also NaN and Inf, are not checked.
    """
    _validate(x, weight, cos, sin, eps)
    return _norm_rope(x, weight, cos, sin, eps, backend, torch.bfloat16)


def qk_norm_rope_fp32(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    eps: float,
    backend: str = "triton",
) -> torch.Tensor:
    """Return the FP32 value that :func:`qk_norm_rope` rounds."""
    _validate(x, weight, cos, sin, eps)
    return _norm_rope(x, weight, cos, sin, eps, backend, torch.float32)


# torch.compile(f) drops a guard on f itself, so the guard sits on this helper.
@torch.compiler.disable
def _norm_rope(x, weight, cos, sin, eps, backend, out_dtype):
    # torch.mean sums in memory order; one layout keeps the bytes the same for every input layout.
    values = x.float(memory_format=torch.contiguous_format)
    rstd = torch.rsqrt(torch.mean(values**2, dim=-1, keepdim=True) + eps)
    return multi_axis_rope(values * rstd * weight.float(), cos, sin, backend=backend).to(out_dtype)


def _validate(x, weight, cos, sin, eps):
    def require(condition, message, error=ValueError):
        if not condition:
            raise error(f"qk_norm_rope: {message}")

    require(x.dtype == torch.bfloat16, f"x must be bfloat16, got {x.dtype}", TypeError)
    require(
        weight.dtype == torch.bfloat16, f"weight must be bfloat16, got {weight.dtype}", TypeError
    )
    require(cos.dtype == sin.dtype == torch.float32, "cos and sin must be float32", TypeError)
    require(x.ndim == 4 and x.shape[2] > 0, f"x must be [B, S, H, D], got {tuple(x.shape)}")
    width = x.shape[3]
    require(
        2 <= width <= 128 and not width & (width - 1),
        f"D must be a power of two from 2 to 128, got {width}: "
        "at other widths the row count can change the bytes",
    )
    require(weight.shape == (width,), f"weight must be [{width}], got {tuple(weight.shape)}")
    tables = ((x.shape[1], width // 2), (x.shape[0], x.shape[1], width // 2))
    require(
        cos.shape in tables and sin.shape == cos.shape,
        f"cos and sin must both be {list(tables[0])} or {list(tables[1])}, "
        f"got {tuple(cos.shape)} and {tuple(sin.shape)}",
    )
    require(x.device == weight.device == cos.device == sin.device, "inputs must be on one device")
    require(not cos.requires_grad and not sin.requires_grad, "cos and sin take no gradient")
    number = isinstance(eps, (int, float)) and not isinstance(eps, bool)
    require(number, f"eps must be a float, got {type(eps).__name__}", TypeError)
    fp32 = torch.finfo(torch.float32)
    require(fp32.tiny <= eps <= fp32.max, f"eps must be a positive normal float32, got {eps}")
