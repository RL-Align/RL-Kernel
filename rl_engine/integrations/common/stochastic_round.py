# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Stochastic rounding for FP32 optimizer masters.

Training keeps FP32 master weights, but the model and rollout consume BF16 (or
FP16) parameters. Round-to-nearest can leave the low-precision parameter
unchanged for many optimizer steps when the update is below one destination
ulp. :func:`copy_stochastic_` chooses between the two destination-format values
that bracket the FP32 input with probability proportional to their distance,
which is unbiased and lets the update accumulate.

The seed is derived from ``(run_seed, step, parameter_index)`` by the caller, so
runs are reproducible and replicated parameters can share a stream. This module
only changes the FP32 to BF16/FP16 write; it is not part of any forward or
backward numerical contract.
"""

from __future__ import annotations

import torch

from rl_engine.backends.shared.triton.optim.stochastic_round import triton_stochastic_round_
from rl_engine.utils.logger import logger

__all__ = [
    "copy_parameter_masters_",
    "copy_stochastic_",
    "derive_seed",
    "stochastic_round",
]

_FALLBACK_CHUNK_ELEMENTS = 1 << 22
_FALLBACK_WARNED = False


def derive_seed(run_seed: int, step: int, parameter_index: int) -> int:
    """Stable 31-bit RNG seed for one parameter at one optimizer step.

    Python's ``hash`` is salted per process and must not be used here. The
    splitmix32 finalizer keeps nearby indices from sharing a stream.
    """

    value = (
        int(run_seed) ^ (int(step) * 0x9E3779B1) ^ (int(parameter_index) * 0x85EBCA6B)
    ) & 0xFFFFFFFF
    value = ((value ^ (value >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    value = ((value ^ (value >> 15)) * 0x846CA68B) & 0xFFFFFFFF
    value ^= value >> 16
    return (value & 0x7FFFFFFF) or 1


def _mix_seed(seed: int, offset: int) -> int:
    value = (int(seed) ^ (int(offset) * 0x9E3779B1)) & 0xFFFFFFFF
    value ^= value >> 16
    return (value & 0x7FFFFFFF) or 1


def _is_low_precision(dtype: torch.dtype) -> bool:
    return dtype in {torch.bfloat16, torch.float16}


def _fallback_stochastic_round(
    src: torch.Tensor,
    dtype: torch.dtype,
    *,
    seed: int,
    offset: int,
) -> torch.Tensor:
    flat = src.reshape(-1)
    out = torch.empty_like(flat, dtype=dtype)
    try:
        generator = torch.Generator(device=src.device)
        generator.manual_seed(_mix_seed(seed, offset))
    except (RuntimeError, TypeError, ValueError):
        global _FALLBACK_WARNED
        if not _FALLBACK_WARNED:
            logger.warning("stochastic rounding fell back to round-to-nearest on %s", src.device)
            _FALLBACK_WARNED = True
        out.copy_(flat.to(dtype))
        return out.view(src.shape)

    try:
        for start in range(0, flat.numel(), _FALLBACK_CHUNK_ELEMENTS):
            stop = min(flat.numel(), start + _FALLBACK_CHUNK_ELEMENTS)
            chunk = flat[start:stop]
            nearest = chunk.to(dtype)
            nearest_fp32 = nearest.to(torch.float32)
            upper = torch.nextafter(nearest, torch.full_like(nearest, float("inf")))
            lower = torch.nextafter(nearest, torch.full_like(nearest, float("-inf")))
            lower_value = torch.where(nearest_fp32 > chunk, lower, nearest)
            upper_value = torch.where(nearest_fp32 < chunk, upper, nearest)
            span = upper_value.to(torch.float32) - lower_value.to(torch.float32)
            fraction = torch.where(
                span > 0,
                (chunk - lower_value.to(torch.float32)) / span,
                torch.zeros_like(chunk),
            )
            random = torch.rand(
                chunk.shape,
                generator=generator,
                device=src.device,
                dtype=torch.float32,
            )
            rounded = torch.where(random < fraction, upper_value, lower_value)
            rounded = torch.where(torch.isfinite(chunk), rounded, chunk.to(dtype))
            out[start:stop].copy_(rounded)
    except (RuntimeError, TypeError, NotImplementedError):
        if not _FALLBACK_WARNED:
            logger.warning("stochastic rounding fell back to round-to-nearest on %s", src.device)
            _FALLBACK_WARNED = True
        out.copy_(flat.to(dtype))
    return out.view(src.shape)


def stochastic_round(
    src: torch.Tensor,
    dtype: torch.dtype,
    *,
    seed: int,
    offset: int = 0,
) -> torch.Tensor:
    """Return ``src`` rounded to ``dtype`` with stochastic rounding."""

    if not _is_low_precision(dtype):
        return src.to(dtype)
    source = src.detach().to(torch.float32)
    if not source.is_contiguous():
        source = source.contiguous()
    out = torch.empty_like(source, dtype=dtype)
    if triton_stochastic_round_(out, source, seed, offset):
        return out
    return _fallback_stochastic_round(source, dtype, seed=seed, offset=offset)


def copy_stochastic_(
    dst: torch.Tensor,
    src: torch.Tensor,
    *,
    seed: int,
    offset: int = 0,
) -> torch.Tensor:
    """Copy FP32 ``src`` into ``dst``, rounding stochastically when needed.

    ``dst`` is usually a BF16 model parameter used by both the training forward
    and the rollout export. Returns ``dst`` for convenience.
    """

    if dst.shape != src.shape:
        raise ValueError(f"stochastic round shape mismatch: {dst.shape} vs {src.shape}")
    if dst.device != src.device:
        raise ValueError(f"stochastic round device mismatch: {dst.device} vs {src.device}")

    with torch.no_grad():
        if dst.numel() == 0:
            return dst
        if not _is_low_precision(dst.dtype):
            dst.copy_(src.to(dst.dtype))
            return dst

        source = src.detach().to(torch.float32)
        if (
            dst.is_contiguous()
            and source.is_contiguous()
            and triton_stochastic_round_(dst, source, seed, offset)
        ):
            return dst

        dst.copy_(stochastic_round(source, dst.dtype, seed=seed, offset=offset))
        return dst


def copy_parameter_masters_(
    parameters: list[torch.Tensor],
    masters: list[torch.Tensor],
    *,
    enabled: bool,
    base_seed: int,
    step: int,
) -> None:
    """Write FP32 ``masters`` back into ``parameters`` for one optimizer step."""

    if enabled:
        for index, (parameter, master) in enumerate(zip(parameters, masters, strict=True)):
            copy_stochastic_(
                parameter,
                master,
                seed=derive_seed(base_seed, step, index),
            )
        return
    for parameter, master in zip(parameters, masters, strict=True):
        parameter.copy_(master.to(parameter.dtype))
