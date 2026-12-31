# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Interleaved multi-axis RoPE with fixed FP32 tables and one output rounding.

The rotation accepts BSHD tensors and adjacent channel pairs. Tables are
immutable inputs built on the CPU from integer positions, so a caller can
share one CPU-built table across devices without changing its bits.
"""

from __future__ import annotations

import copy
import math
from functools import lru_cache

import torch

CONTRACT = "multi-axis-rope-interleaved-fp32-one-rounding-v1"


@lru_cache(maxsize=32)
def _axis_tables(
    axes_dims: tuple[int, ...],
    theta: float,
    min_position: int,
    max_position: int,
) -> tuple[torch.Tensor, ...]:
    """Build CPU complex64 axis tables in positive-then-negative order.

    Axis widths, theta, and position bounds come from the caller. The
    construction uses ``torch.outer`` and ``torch.polar`` on CPU FP32.
    """
    pos_index = torch.arange(max_position + 1, dtype=torch.long, device="cpu")
    neg_count = -min_position
    neg_index = torch.arange(neg_count, dtype=torch.long, device="cpu").flip(0) * -1 - 1
    tables = []
    for dim in axes_dims:
        if dim <= 0 or dim % 2:
            raise ValueError(f"axis width must be a positive even integer, got {dim}")
        inv_freq = 1.0 / torch.pow(
            theta,
            torch.arange(0, dim, 2, dtype=torch.float32, device="cpu").div(dim),
        )
        pos_phase = torch.outer(pos_index.to(torch.float32), inv_freq)
        neg_phase = torch.outer(neg_index.to(torch.float32), inv_freq)
        tables.append(
            torch.cat(
                (
                    torch.polar(torch.ones_like(pos_phase), pos_phase),
                    torch.polar(torch.ones_like(neg_phase), neg_phase),
                ),
                dim=0,
            )
        )
    return tuple(tables)


def build_multi_axis_cos_sin(
    positions: torch.Tensor,
    *,
    axes_dims: tuple[int, ...],
    theta: float,
    min_position: int,
    max_position: int,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather canonical FP32 cos/sin tables for integer positions.

    ``positions`` is int32/int64 ``[S, A]`` or ``[B, S, A]``, where ``A`` is
    ``len(axes_dims)``. Every coordinate must lie in ``[min_position,
    max_position]``. The output has shape ``[..., sum(axis_dims) // 2]`` and
    is contiguous FP32 on ``device`` (default: ``positions.device``). Axis
    widths, theta and position bounds are caller-supplied so the shared operator
    carries no model-specific defaults.
    """
    if positions.dtype not in (torch.int32, torch.int64):
        raise TypeError("positions must be int32 or int64")
    if positions.ndim not in (2, 3):
        raise ValueError("positions must be [S, A] or [B, S, A]")
    axes_dims_tuple = tuple(int(dim) for dim in axes_dims)
    if len(axes_dims_tuple) != positions.shape[-1]:
        raise ValueError(
            f"positions last dimension {positions.shape[-1]} does not match "
            f"len(axes_dims)={len(axes_dims_tuple)}"
        )
    if not axes_dims_tuple or any(dim <= 0 or dim % 2 for dim in axes_dims_tuple):
        raise ValueError("axes_dims must contain positive even integers")
    theta_value = float(theta)
    if not math.isfinite(theta_value) or theta_value <= 0.0:
        raise ValueError(f"theta must be a positive finite number, got {theta!r}")
    if min_position > -1 or max_position < 0:
        raise ValueError("position range must include both negative and non-negative indices")
    cpu = positions.detach().to(device="cpu", dtype=torch.long)
    if cpu.numel():
        low, high = int(min_position), int(max_position)
        if bool(((cpu < low) | (cpu > high)).any()):
            raise ValueError(f"positions exceed the pinned [{low}, {high}] range")
    tables = _axis_tables(axes_dims_tuple, theta_value, int(min_position), int(max_position))
    positive_count = int(max_position) + 1
    cos_parts: list[torch.Tensor] = []
    sin_parts: list[torch.Tensor] = []
    for axis, table in enumerate(tables):
        index = cpu[..., axis]
        lookup = torch.where(
            index >= 0,
            index,
            positive_count + (index - int(min_position)),
        )
        gathered = table.index_select(0, lookup.reshape(-1)).reshape(*lookup.shape, table.shape[-1])
        cos_parts.append(gathered.real.contiguous())
        sin_parts.append(gathered.imag.contiguous())
    cos = torch.cat(cos_parts, dim=-1)
    sin = torch.cat(sin_parts, dim=-1)
    target = positions.device if device is None else torch.device(device)
    return cos.contiguous().to(target), sin.contiguous().to(target)


def validate_inputs(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> None:
    if x.ndim != 4 or x.shape[2] <= 0 or x.shape[3] <= 0 or x.shape[3] % 2:
        raise ValueError("x must be [B, S, H, D] with H > 0 and positive even D")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("x must be float16, bfloat16 or float32")
    half = x.shape[3] // 2
    shared = (x.shape[1], half)
    batched = (x.shape[0], x.shape[1], half)
    if cos.shape not in (shared, batched) or sin.shape != cos.shape:
        raise ValueError(f"cos/sin must have matching [S, {half}] or [B, S, {half}] shapes")
    if cos.dtype != torch.float32 or sin.dtype != torch.float32:
        raise TypeError("cos/sin must be float32")
    if x.device != cos.device or x.device != sin.device:
        raise ValueError("x, cos and sin must be on the same device")
    if cos.requires_grad or sin.requires_grad:
        raise ValueError("cos/sin are fixed tables; table gradients are unsupported")


def get_multi_axis_rope_op(backend: str = "auto", *, device="cpu"):
    """Resolve an op exposing trace(); explicit backends never silently fall back."""
    if backend == "auto":
        from rl_engine.runtime.registry import kernel_registry

        return kernel_registry.get_op("multi_axis_rope", device=device)
    if backend == "cuda":
        from rl_engine.backends.cuda.rope.multi_axis_rope import MultiAxisRoPECudaOp

        return MultiAxisRoPECudaOp()
    if backend == "triton":
        from rl_engine.backends.shared.triton.rope.multi_axis_rope import MultiAxisRoPETritonOp

        return MultiAxisRoPETritonOp()
    if backend == "reference":
        from rl_engine.reference.rope.multi_axis_rope import NativeMultiAxisRoPEOp

        return NativeMultiAxisRoPEOp()
    raise ValueError(f"unknown multi_axis_rope backend: {backend!r}")


def multi_axis_rope(x, cos, sin, *, backend="auto"):
    return get_multi_axis_rope_op(backend, device=x.device)(x, cos, sin)


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).replace("torch.", "")


class MultiAxisRoPEMetadata:
    backend_id: str
    kernel_id: str
    backend_alias: str = "reference"
    default_architecture: str = "cpu"

    def bind_resolution(
        self, *, requested_backend: str, primary_backend: object, fallback: bool
    ) -> "MultiAxisRoPEMetadata":
        """Return a shallow copy carrying registry selection provenance."""
        resolved = copy.copy(self)
        resolved._resolution = {
            "requested_backend": str(requested_backend),
            "primary_backend": str(primary_backend),
            "fallback": bool(fallback),
        }
        return resolved

    def trace(
        self,
        *,
        requested_backend: str | None = None,
        dtype: str = "float32",
        shape: tuple[int, ...] | None = None,
        architecture: str | None = None,
        input_dtype: str | None = None,
        output_dtype: str | None = None,
        table_revision: str | None = None,
    ) -> dict:
        resolution = getattr(self, "_resolution", None)
        requested_arg = "auto" if requested_backend is None else str(requested_backend)
        if requested_arg == "auto" and resolution is not None:
            requested = resolution["requested_backend"]
            fallback = resolution["fallback"]
            if fallback:
                fallback_reason = (
                    f"primary backend {resolution['primary_backend']!r} unavailable; "
                    f"using {self.backend_id!r}"
                )
            else:
                fallback_reason = None
        else:
            requested = requested_arg
            fallback = requested not in ("auto", self.backend_alias)
            fallback_reason = (
                None
                if not fallback
                else f"requested backend {requested!r} does not match {self.backend_alias!r}"
            )
        actual_architecture = str(self.default_architecture)
        requested_architecture = actual_architecture if architecture is None else str(architecture)
        payload = {
            "operator": "rope",
            "contract": CONTRACT,
            "requested_backend": requested,
            "actual_backend": self.backend_id,
            "requested_architecture": requested_architecture,
            "actual_architecture": actual_architecture,
            "architecture": actual_architecture,
            "kernel": self.kernel_id,
            "kernel_id": self.kernel_id,
            "dtype": dtype,
            "working_dtype": dtype,
            "input_dtype": dtype if input_dtype is None else input_dtype,
            "output_dtype": dtype if output_dtype is None else output_dtype,
            "shape": None if shape is None else tuple(int(dim) for dim in shape),
            "topology": "bshd_adjacent_pairs",
            "compiled": False,
            "prefix_cache": False,
            "fallback": fallback,
            "fallback_reason": fallback_reason,
            "layout": "BSHD, adjacent channel pairs",
            "arithmetic": "fp32 separate multiply/add, one output cast, no reduction",
        }
        if table_revision is not None:
            payload["table_revision"] = str(table_revision)
        return payload

    def readback(
        self,
        x: torch.Tensor,
        *,
        requested_backend: str | None = None,
        table_revision: str | None = None,
    ) -> dict:
        # ``dtype`` is the FP32 working/compute dtype required by row 03;
        # input_dtype/output_dtype report the tensor storage dtype.
        return self.trace(
            requested_backend=requested_backend,
            dtype="float32",
            shape=(int(x.shape[-1]),),
            architecture=x.device.type,
            input_dtype=_dtype_name(x.dtype),
            output_dtype=_dtype_name(x.dtype),
            table_revision=table_revision,
        )


def multi_axis_rope_readback(
    x: torch.Tensor,
    *,
    backend: str = "auto",
    requested_backend: str | None = None,
    table_revision: str | None = None,
) -> dict:
    op = get_multi_axis_rope_op(backend, device=x.device)
    return op.readback(x, requested_backend=requested_backend, table_revision=table_revision)


__all__ = [
    "CONTRACT",
    "MultiAxisRoPEMetadata",
    "build_multi_axis_cos_sin",
    "get_multi_axis_rope_op",
    "multi_axis_rope",
    "multi_axis_rope_readback",
    "validate_inputs",
]
