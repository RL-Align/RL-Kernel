# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Reference contracts for Wan 2.1/2.2 timestep conditioning (RFC #1352 row 04).

Porting attribution: sinusoidal timestep embedding, fixed-order pairwise-tree
reduction, and strict validation patterns are adapted from ``origin/test-h3``
(commit ``29d453c0``) by Wenbo Ji (``@fusheng-ji``), extended for Wan's
``[0, 1000]`` timestep domain and BF16 parameter precision map.

Per Diffusers ``v0.43.0`` ``WanTimeTextImageEmbedding`` (commit ``423ab90580b2``):

1. ``features = time_proj(timesteps)`` in FP32 with ``num_channels=256``,
   ``flip_sin_to_cos=True``, ``downscale_freq_shift=0``, ``max_period=10000``.
2. ``features_bf16 = features.to(weight_dtype)`` (BF16 in the Wan strict profile).
3. ``temb = linear_2(silu(linear_1(features_bf16)))`` (``256 -> H -> H``).
4. ``timestep_proj = time_proj(silu(temb))`` (``H -> 6 * H``).
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn.functional as F

WAN_FREQ_DIM = 256
WAN_MAX_PERIOD = 10000.0
WAN_TIMESTEP_MIN = 0.0
WAN_TIMESTEP_MAX = 1000.0
WAN_TIMESTEP_WIDTHS = (1536, 3072, 5120)

_ALLOWED_LINEAR_DTYPES = (torch.bfloat16, torch.float32)
_ALLOWED_REF_DTYPES = (torch.bfloat16, torch.float32, torch.float64)


@contextmanager
def strict_fp32_context() -> Iterator[None]:
    """Disable TF32 and CUDA autocast for reference evaluation."""
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.amp.autocast("cuda", enabled=False):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


def tree_sum_lastdim_fp32(x: torch.Tensor) -> torch.Tensor:
    """Pairwise tree over the last dim: pad to a power of two, halve until 1.

    Ported from ``origin/test-h3:rl_engine/reference/minimax_h3/fixed_order.py``
    (commit ``29d453c0``) by Wenbo Ji (``@fusheng-ji``).
    """
    x = x.float()
    width = x.shape[-1]
    if width == 0:
        return x.new_zeros(x.shape[:-1])
    padded = 1 << (width - 1).bit_length()
    if padded != width:
        x = F.pad(x, (0, padded - width))
    while x.shape[-1] > 1:
        half = x.shape[-1] // 2
        x = x[..., :half] + x[..., half:]
    return x[..., 0]


def validate_wan_timesteps(
    timestep: torch.Tensor,
    num_channels: int = WAN_FREQ_DIM,
    *,
    check_range: bool = True,
) -> None:
    """Validate Wan 1-D FP32 timesteps in ``[0, 1000]`` and even channel count."""
    if not isinstance(timestep, torch.Tensor):
        raise TypeError("timestep must be a torch.Tensor")
    if timestep.dim() != 1:
        raise ValueError(f"timestep must be 1-D (num_timesteps,), got {tuple(timestep.shape)}")
    if timestep.numel() == 0:
        raise ValueError("timestep must hold at least one timestep")
    if timestep.dtype != torch.float32:
        raise TypeError(
            f"strict Wan timestep features require float32 timesteps to avoid "
            f"pre-rounding fractional steps (probe A03), got {timestep.dtype}"
        )
    if num_channels <= 0 or num_channels % 2 != 0:
        raise ValueError(f"num_channels must be a positive even number, got {num_channels}")
    if check_range:
        t32 = timestep.detach()
        if not bool(((t32 >= WAN_TIMESTEP_MIN) & (t32 <= WAN_TIMESTEP_MAX)).all()):
            raise ValueError(
                "timestep must be finite and lie in [0, 1000] "
                f"(got {t32.cpu().tolist()[:8]})"
            )


def frequencies_fp32(
    num_channels: int,
    device: torch.device | str,
    *,
    max_period: float = WAN_MAX_PERIOD,
) -> torch.Tensor:
    """Exact Diffusers FP32 frequency table matching ``get_timestep_embedding``."""
    if num_channels <= 0 or num_channels % 2 != 0:
        raise ValueError(f"num_channels must be a positive even number, got {num_channels}")
    half = num_channels // 2
    exponent = -math.log(max_period) * torch.arange(
        start=0, end=half, dtype=torch.float32, device=device
    )
    exponent = exponent / half
    return torch.exp(exponent)


def wan_timestep_sinusoid_diffusers_fp32(
    timestep: torch.Tensor,
    *,
    num_channels: int = WAN_FREQ_DIM,
    max_period: float = WAN_MAX_PERIOD,
    check_range: bool = True,
) -> torch.Tensor:
    """Replay Diffusers' FP32 ``get_timestep_embedding`` op-for-op (``[cos | sin]``)."""
    validate_wan_timesteps(timestep, num_channels, check_range=check_range)
    freq = frequencies_fp32(num_channels, timestep.device, max_period=max_period)
    arg = timestep[:, None] * freq[None, :]
    return torch.cat([torch.cos(arg), torch.sin(arg)], dim=-1)


def wan_timestep_sinusoid_fp64(
    timestep: torch.Tensor,
    *,
    num_channels: int = WAN_FREQ_DIM,
    max_period: float = WAN_MAX_PERIOD,
    check_range: bool = True,
) -> torch.Tensor:
    """Evaluate Wan sinusoidal features in FP64 and round once to FP32."""
    validate_wan_timesteps(timestep, num_channels, check_range=check_range)
    half = num_channels // 2
    k = torch.arange(half, dtype=torch.float64, device=timestep.device)
    freq = torch.exp(-math.log(max_period) * k / half)
    arg = timestep.double()[:, None] * freq[None, :]
    return torch.cat([torch.cos(arg), torch.sin(arg)], dim=-1).float()


def validate_wan_det_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    allow_fp64: bool = False,
) -> None:
    """Validate same-device 2-D BF16/FP32 (or FP64 reference) inputs for ``wan_det_linear``."""
    if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise TypeError("x and weight must be torch.Tensor instances")
    if x.dim() != 2 or weight.dim() != 2:
        raise ValueError(
            f"x and weight must be 2-D, got x={tuple(x.shape)}, weight={tuple(weight.shape)}"
        )
    if x.shape[0] == 0:
        raise ValueError("x must have at least one row")
    if x.shape[1] != weight.shape[1]:
        raise ValueError(f"weight is {tuple(weight.shape)} but x has K={x.shape[1]}")
    allowed = _ALLOWED_REF_DTYPES if allow_fp64 else _ALLOWED_LINEAR_DTYPES
    if x.dtype not in allowed or x.dtype != weight.dtype:
        raise TypeError(
            f"x and weight must share bfloat16 or float32 dtype, got {x.dtype} and {weight.dtype}"
        )
    if x.device != weight.device:
        raise ValueError(f"x is on {x.device}, weight is on {weight.device}")
    if bias is not None:
        if not isinstance(bias, torch.Tensor):
            raise TypeError("bias must be a torch.Tensor or None")
        if bias.dim() != 1 or bias.shape[0] != weight.shape[0]:
            raise ValueError(f"bias must be ({weight.shape[0]},), got {tuple(bias.shape)}")
        if bias.dtype != weight.dtype:
            raise TypeError(f"bias dtype {bias.dtype} must match weight dtype {weight.dtype}")
        if bias.device != weight.device:
            raise ValueError(f"bias is on {bias.device}, weight is on {weight.device}")


def wan_det_linear_reference_fp64(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    silu: bool = False,
) -> torch.Tensor:
    """Independent FP64 linear (+ optional SiLU) golden evaluated on same-source inputs."""
    validate_wan_det_linear(x, weight, bias, allow_fp64=True)
    with strict_fp32_context():
        b = None if bias is None else bias.double()
        out = F.linear(x.double(), weight.double(), b)
        if silu:
            out = out * torch.sigmoid(out)
        return out


def wan_timestep_mlp_reference_fp64(
    features: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor | None,
    w2: torch.Tensor,
    b2: torch.Tensor | None,
) -> torch.Tensor:
    """Independent FP64 golden for ``linear_2(silu(linear_1(features)))``."""
    h = wan_det_linear_reference_fp64(features, w1, b1, silu=True)
    b2_d = None if b2 is None else b2.double()
    return F.linear(h, w2.double(), b2_d)


def wan_time_proj_reference_fp64(
    temb: torch.Tensor,
    w_proj: torch.Tensor,
    b_proj: torch.Tensor | None,
) -> torch.Tensor:
    """Independent FP64 golden for ``time_proj(silu(temb))``."""
    t_d = temb.double()
    act = t_d * torch.sigmoid(t_d)
    b_d = None if b_proj is None else b_proj.double()
    return F.linear(act, w_proj.double(), b_d)


def wan_timestep_condition_reference_fp64(
    timestep: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor | None,
    w2: torch.Tensor,
    b2: torch.Tensor | None,
    w_proj: torch.Tensor,
    b_proj: torch.Tensor | None,
    *,
    num_channels: int = WAN_FREQ_DIM,
    max_period: float = WAN_MAX_PERIOD,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP64 golden for the Wan timestep conditioning path.

    Matches Diffusers' cast of the FP32 sinusoidal features to ``w1.dtype``
    before the MLP so the comparison isolates kernel error rather than the
    feature input cast. Returns ``(temb, timestep_proj)`` in FP64.
    """
    features = wan_timestep_sinusoid_diffusers_fp32(
        timestep, num_channels=num_channels, max_period=max_period
    ).to(w1.dtype)
    temb = wan_timestep_mlp_reference_fp64(features, w1, b1, w2, b2)
    temb_act = temb * torch.sigmoid(temb)
    b_proj_d = None if b_proj is None else b_proj.double()
    proj = F.linear(temb_act, w_proj.double(), b_proj_d)
    return temb, proj
