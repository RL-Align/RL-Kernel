# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Canonical RoPE position rules, layout planning, and shared entry point.

All phases (Train, Prefill, Decode, Verify) must apply the exact same
GPT-NeoX / Hugging Face rotate-half transformation at the exact same logical
position. This module provides:

1. ``resolve_rotary_dim`` — fail-closed partial/full rotary dimension resolver.
2. ``build_rope_cos_sin`` — canonical FP32 ``[table_rows, rotary_dim // 2]``
   ``cos``/``sin`` cache builder for arbitrary integer position offsets.
3. ``plan_rope_layout`` / ``flatten_rotary_input`` / ``restore_rotary_output``
   — explicit layout canonicalization for ``bhsd``, ``bshd``, ``sbhd``, ``thd``
   (packed varlen ``[T, H, D]``), and backwards-compatible ``auto``.
4. ``apply_rope`` — hardware-independent RoPE entry point supporting partial
   RoPE, precomputed FP32 ``cos``/``sin`` caches, and empty tensors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor

ROPE_LAYOUTS: tuple[str, ...] = ("auto", "bhsd", "bshd", "sbhd", "thd")
RoPELayout = Literal["auto", "bhsd", "bshd", "sbhd", "thd"]

_SUPPORTED_ROPE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

# Explicit 4D layout descriptors: (batch_axis, seq_axis, perm_1d, perm_2d)
_EXPLICIT_4D_LAYOUTS: dict[str, tuple[int, int, tuple[int, ...] | None, tuple[int, ...]]] = {
    "bhsd": (0, 2, None, (1, 0, 2, 3)),
    "bshd": (0, 1, (0, 2, 1, 3), (2, 0, 1, 3)),
    "sbhd": (1, 0, (1, 2, 0, 3), (2, 1, 0, 3)),
}


@dataclass(frozen=True)
class RoPELayoutPlan:
    """Validated layout mapping between an input tensor and a 2D kernel view."""

    layout: RoPELayout
    x_shape: tuple[int, ...]
    head_dim: int
    rotary_dim: int
    table_rows: int
    pos_ndim: int
    permute_order: tuple[int, ...] | None
    inverse_order: tuple[int, ...] | None
    permuted_rot_shape: tuple[int, ...]


def _invert_permutation(order: tuple[int, ...]) -> tuple[int, ...]:
    inv = [0] * len(order)
    for dst, src in enumerate(order):
        inv[src] = dst
    return tuple(inv)


def _validate_theta(theta: float) -> float:
    if isinstance(theta, bool) or not isinstance(theta, (int, float)):
        raise TypeError(f"RoPE theta must be a positive finite number, got {type(theta).__name__}")
    resolved = float(theta)
    if not math.isfinite(resolved) or resolved <= 0.0:
        raise ValueError(f"RoPE theta must be a positive finite number, got {theta!r}")
    return resolved


def _validate_positions_tensor(
    positions: Tensor,
    *,
    validate_values: bool | None = None,
) -> None:
    if validate_values is not None and not isinstance(validate_values, bool):
        raise TypeError(
            f"validate_positions must be a bool or None, got {type(validate_values).__name__}"
        )
    if not isinstance(positions, Tensor):
        raise TypeError(f"positions must be a Tensor, got {type(positions).__name__}")
    if positions.ndim not in (1, 2):
        raise ValueError(f"positions must be [S]/[T] or [B, S], got shape {tuple(positions.shape)}")
    if positions.dtype == torch.bool or positions.is_floating_point() or positions.is_complex():
        raise TypeError(f"positions must have an integer dtype, got {positions.dtype}")
    if positions.device.type == "meta" or positions.numel() == 0:
        return
    # Default to value validation on CPU only; avoid per-call D2H stream syncs
    # (and ACL/CUDA Graph capture breaks) on accelerator hot paths unless opted in.
    should_validate = positions.device.type == "cpu" if validate_values is None else validate_values
    if should_validate and bool((positions < 0).any()):
        raise ValueError("positions must contain non-negative integers")


def resolve_rotary_dim(
    head_dim: int,
    *,
    rotary_dim: int | None = None,
    partial_rotary_factor: float | None = None,
) -> int:
    """Resolve and validate the rotary dimension for full or partial RoPE."""
    if isinstance(head_dim, bool) or not isinstance(head_dim, int):
        raise TypeError(f"head_dim must be a positive integer, got {head_dim!r}")
    if head_dim <= 0:
        raise ValueError(f"RoPE head_dim must be positive, got {head_dim}")

    factor_dim: int | None = None
    if partial_rotary_factor is not None:
        if isinstance(partial_rotary_factor, bool) or not isinstance(
            partial_rotary_factor, (int, float)
        ):
            raise TypeError(
                f"partial_rotary_factor must be a number in (0, 1], got {partial_rotary_factor!r}"
            )
        factor = float(partial_rotary_factor)
        if not math.isfinite(factor) or factor <= 0.0 or factor > 1.0:
            raise ValueError(
                f"partial_rotary_factor must be in (0, 1], got {partial_rotary_factor!r}"
            )
        raw = head_dim * factor
        rounded = round(raw)
        if abs(raw - rounded) > 1e-9:
            raise ValueError(
                f"partial_rotary_factor={partial_rotary_factor} does not produce an integer "
                f"rotary_dim for head_dim={head_dim} (got {raw})"
            )
        factor_dim = int(rounded)
        if factor_dim <= 0 or factor_dim > head_dim or factor_dim % 2 != 0:
            raise ValueError(
                f"partial_rotary_factor={partial_rotary_factor} produced invalid rotary_dim="
                f"{factor_dim} for head_dim={head_dim}; must be positive, even, and <= head_dim"
            )

    explicit_dim: int | None = None
    if rotary_dim is not None:
        if isinstance(rotary_dim, bool) or not isinstance(rotary_dim, int):
            raise TypeError(f"rotary_dim must be an integer, got {rotary_dim!r}")
        if rotary_dim <= 0 or rotary_dim > head_dim or rotary_dim % 2 != 0:
            raise ValueError(
                f"RoPE rotary_dim must be a positive even integer <= head_dim ({head_dim}), "
                f"got {rotary_dim}"
            )
        explicit_dim = rotary_dim

    if explicit_dim is not None and factor_dim is not None:
        if explicit_dim != factor_dim:
            raise ValueError(
                f"Conflicting rotary_dim={explicit_dim} and "
                f"partial_rotary_factor={partial_rotary_factor} "
                f"(implies {factor_dim} for head_dim={head_dim})"
            )
        return explicit_dim

    resolved = explicit_dim if explicit_dim is not None else (
        factor_dim if factor_dim is not None else head_dim
    )
    if resolved <= 0 or resolved % 2 != 0:
        raise ValueError(f"RoPE head_dim must be a positive even number, got {resolved}")
    return resolved


def build_rope_cos_sin(
    positions: Tensor,
    head_dim: int,
    *,
    theta: float = 1_000_000.0,
    rotary_dim: int | None = None,
    partial_rotary_factor: float | None = None,
    device: torch.device | str | None = None,
    validate_positions: bool | None = None,
) -> tuple[Tensor, Tensor]:
    """Build canonical FP32 ``cos``/``sin`` tables of shape ``[table_rows, rotary_dim // 2]``."""
    _validate_positions_tensor(positions, validate_values=validate_positions)
    resolved_theta = _validate_theta(theta)
    r_dim = resolve_rotary_dim(
        head_dim, rotary_dim=rotary_dim, partial_rotary_factor=partial_rotary_factor
    )
    half = r_dim // 2
    target_device = positions.device if device is None else torch.device(device)
    inv_freq = 1.0 / (
        resolved_theta ** (torch.arange(0, half, dtype=torch.float32, device=target_device) / half)
    )
    freqs = positions.to(device=target_device, dtype=torch.float32).reshape(-1, 1) * inv_freq
    return freqs.cos().contiguous(), freqs.sin().contiguous()


def validate_rope_cos_sin(
    cos: Tensor | None,
    sin: Tensor | None,
    *,
    table_rows: int,
    rotary_dim: int,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Validate precomputed FP32 ``cos``/``sin`` caches and return contiguous tensors."""
    if cos is None or sin is None:
        raise ValueError("cos and sin must either both be provided or both be None")
    if not isinstance(cos, Tensor) or not isinstance(sin, Tensor):
        raise TypeError("cos and sin must be torch.Tensor instances")
    if cos.dtype != torch.float32 or sin.dtype != torch.float32:
        raise TypeError(
            f"Precomputed RoPE cos/sin must be torch.float32, got cos={cos.dtype}, sin={sin.dtype}"
        )
    if cos.device != device or sin.device != device:
        raise ValueError(
            f"Precomputed RoPE cos/sin must match x device {device}, "
            f"got cos={cos.device}, sin={sin.device}"
        )
    expected_shape = (table_rows, rotary_dim // 2)
    if (
        cos.ndim != 2
        or sin.ndim != 2
        or tuple(cos.shape) != expected_shape
        or tuple(sin.shape) != expected_shape
    ):
        raise ValueError(
            f"Precomputed RoPE cos/sin must have shape {expected_shape}, "
            f"got cos={tuple(cos.shape)}, sin={tuple(sin.shape)}"
        )
    return cos.detach().contiguous(), sin.detach().contiguous()


def _make_plan(
    layout: RoPELayout,
    x_shape: tuple[int, ...],
    head_dim: int,
    rotary_dim: int,
    table_rows: int,
    pos_ndim: int,
    permute_order: tuple[int, ...] | None,
) -> RoPELayoutPlan:
    rot_shape = (*x_shape[:-1], rotary_dim)
    if permute_order is None:
        inverse_order = None
        permuted_rot_shape = rot_shape
    else:
        inverse_order = _invert_permutation(permute_order)
        permuted_rot_shape = tuple(rot_shape[i] for i in permute_order)
    return RoPELayoutPlan(
        layout=layout,
        x_shape=x_shape,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        table_rows=table_rows,
        pos_ndim=pos_ndim,
        permute_order=permute_order,
        inverse_order=inverse_order,
        permuted_rot_shape=permuted_rot_shape,
    )


def _infer_pos_ndim_from_cache(
    layout: RoPELayout, x_shape: tuple[int, ...], table_rows: int
) -> int:
    if layout == "thd":
        if len(x_shape) != 3:
            raise ValueError(f"layout='thd' requires 3D x [T, H, D], got shape {x_shape}")
        if table_rows != x_shape[0]:
            raise ValueError(
                f"Precomputed cos/sin rows ({table_rows}) incompatible with "
                f"layout='thd' x shape {x_shape} (expected T={x_shape[0]})"
            )
        return 1
    if layout in _EXPLICIT_4D_LAYOUTS:
        if len(x_shape) != 4:
            raise ValueError(f"layout={layout!r} requires 4D x, got shape {x_shape}")
        batch_axis, seq_axis, _, _ = _EXPLICIT_4D_LAYOUTS[layout]
        batch, seq = x_shape[batch_axis], x_shape[seq_axis]
        if table_rows == seq:
            return 1
        if table_rows == batch * seq:
            return 2
        raise ValueError(
            f"Precomputed cos/sin rows ({table_rows}) incompatible with layout={layout!r} "
            f"x shape {x_shape} (expected S={seq} or B*S={batch * seq})"
        )
    if len(x_shape) < 2:
        raise ValueError(f"x must have at least 2 dimensions, got shape {x_shape}")
    if table_rows == x_shape[-2]:
        return 1
    if len(x_shape) in (3, 4) and table_rows == x_shape[0] * x_shape[-2]:
        return 2
    raise ValueError(f"Precomputed cos/sin rows ({table_rows}) incompatible with x shape {x_shape}")


def plan_rope_layout(
    x: Tensor,
    positions: Tensor | None,
    *,
    layout: RoPELayout = "auto",
    rotary_dim: int | None = None,
    partial_rotary_factor: float | None = None,
    cos: Tensor | None = None,
    sin: Tensor | None = None,
    validate_positions: bool | None = None,
) -> RoPELayoutPlan:
    """Validate ``x``, ``positions``, ``layout``, and rotary dimensions and build a plan."""
    if not isinstance(x, Tensor):
        raise TypeError(f"x must be a Tensor, got {type(x).__name__}")
    if layout not in ROPE_LAYOUTS:
        raise ValueError(f"Unsupported RoPE layout {layout!r}; expected one of {ROPE_LAYOUTS}")
    if x.ndim < 2:
        raise ValueError(f"x must have at least 2 dimensions, got shape {tuple(x.shape)}")

    x_shape = tuple(int(dim) for dim in x.shape)
    head_dim = x_shape[-1]
    r_dim = resolve_rotary_dim(
        head_dim, rotary_dim=rotary_dim, partial_rotary_factor=partial_rotary_factor
    )

    if positions is None:
        if cos is None or sin is None:
            raise ValueError(
                "positions must be provided when precomputed cos/sin caches are not supplied"
            )
        if not isinstance(cos, Tensor) or cos.ndim != 2:
            raise ValueError("Precomputed cos must be a 2D [table_rows, rotary_dim // 2] tensor")
        table_rows = int(cos.shape[0])
        pos_ndim = _infer_pos_ndim_from_cache(layout, x_shape, table_rows)
        pos_shape: tuple[int, ...] | None = None
    else:
        _validate_positions_tensor(positions, validate_values=validate_positions)
        pos_ndim = int(positions.ndim)
        pos_shape = tuple(int(dim) for dim in positions.shape)
        table_rows = int(positions.numel())

    if layout == "thd":
        if x.ndim != 3:
            raise ValueError(f"layout='thd' requires 3D x [T, H, D], got shape {x_shape}")
        if pos_ndim not in (1, 2):
            raise ValueError(
                f"layout='thd' requires 1D [T] or 2D [B, S] positions, got shape {pos_shape}"
            )
        if table_rows != x_shape[0]:
            raise ValueError(
                f"positions shape {pos_shape} is incompatible with layout='thd' "
                f"x shape {x_shape} (expected T={x_shape[0]})"
            )
        return _make_plan(layout, x_shape, head_dim, r_dim, table_rows, pos_ndim, (1, 0, 2))

    if layout in _EXPLICIT_4D_LAYOUTS:
        if x.ndim != 4:
            raise ValueError(f"layout={layout!r} requires 4D x, got shape {x_shape}")
        batch_axis, seq_axis, perm_1d, perm_2d = _EXPLICIT_4D_LAYOUTS[layout]
        batch, seq = x_shape[batch_axis], x_shape[seq_axis]
        if pos_ndim == 1:
            if pos_shape is not None and pos_shape != (seq,):
                raise ValueError(
                    f"positions shape {pos_shape} is incompatible with layout={layout!r} "
                    f"x shape {x_shape} (expected ({seq},))"
                )
            return _make_plan(layout, x_shape, head_dim, r_dim, seq, 1, perm_1d)
        if pos_shape is not None and pos_shape != (batch, seq):
            raise ValueError(
                f"positions shape {pos_shape} is incompatible with layout={layout!r} "
                f"x shape {x_shape} (expected ({batch}, {seq}))"
            )
        return _make_plan(layout, x_shape, head_dim, r_dim, batch * seq, 2, perm_2d)

    # layout == "auto": backwards-compatible [S, D], [B, S, D], [B, H, S, D]
    if pos_ndim == 1:
        seq = x_shape[-2]
        if table_rows == 0:
            if x.numel() != 0:
                raise ValueError("positions cannot be empty when x contains rows")
            if seq != 0:
                raise ValueError(
                    f"positions length 0 is incompatible with x shape {x_shape} "
                    "(expected x.shape[-2]==0)"
                )
        elif seq != table_rows:
            raise ValueError(
                f"positions length {table_rows} is incompatible with x.shape[-2]={seq} "
                f"for layout='auto' (expected [..., S, D]); pass layout='thd' for packed "
                "[T, H, D] tensors or layout='bshd'/'sbhd' for 4D layouts."
            )
        return _make_plan(layout, x_shape, head_dim, r_dim, table_rows, 1, None)

    if x.ndim not in (3, 4):
        raise ValueError(
            f"RoPE [B, S] positions require x [B, S, D] or [B, H, S, D], got {x.ndim}D"
        )
    if pos_shape is not None:
        batch, seq = pos_shape
        if x_shape[0] != batch or x_shape[-2] != seq:
            raise ValueError(
                f"positions {pos_shape} is incompatible with x {x_shape}; "
                "expected x [B, ..., S, D]"
            )
    else:
        batch, seq = x_shape[0], x_shape[-2]
    permute_order = (1, 0, 2, 3) if x.ndim == 4 else None
    return _make_plan(layout, x_shape, head_dim, r_dim, batch * seq, 2, permute_order)


def prepare_rope_inputs(
    x: Tensor,
    positions: Tensor | None,
    *,
    theta: float = 1_000_000.0,
    layout: RoPELayout = "auto",
    rotary_dim: int | None = None,
    partial_rotary_factor: float | None = None,
    cos: Tensor | None = None,
    sin: Tensor | None = None,
    validate_positions: bool | None = None,
) -> tuple[RoPELayoutPlan, Tensor, Tensor]:
    """Validate inputs, build the layout plan, and obtain FP32 ``cos``/``sin`` tables."""
    plan = plan_rope_layout(
        x,
        positions,
        layout=layout,
        rotary_dim=rotary_dim,
        partial_rotary_factor=partial_rotary_factor,
        cos=cos,
        sin=sin,
        validate_positions=validate_positions,
    )
    if cos is not None or sin is not None:
        cos_t, sin_t = validate_rope_cos_sin(
            cos, sin, table_rows=plan.table_rows, rotary_dim=plan.rotary_dim, device=x.device
        )
    else:
        assert positions is not None
        cos_t, sin_t = build_rope_cos_sin(
            positions,
            plan.head_dim,
            theta=theta,
            rotary_dim=plan.rotary_dim,
            device=x.device,
            validate_positions=False,
        )
    return plan, cos_t, sin_t


def flatten_rotary_input(x: Tensor, plan: RoPELayoutPlan) -> Tensor:
    """Slice ``x[..., :rotary_dim]`` and flatten into ``[num_rows, rotary_dim]``."""
    rot = x if plan.rotary_dim == plan.head_dim else x[..., : plan.rotary_dim]
    if plan.permute_order is not None:
        rot = rot.permute(plan.permute_order)
    return rot.contiguous().reshape(-1, plan.rotary_dim)


def restore_rotary_output(out_rot_2d: Tensor, x: Tensor, plan: RoPELayoutPlan) -> Tensor:
    """Restore ``[num_rows, rotary_dim]`` output to ``x.shape``, keeping any pass-through tail."""
    out_rot = out_rot_2d.reshape(plan.permuted_rot_shape)
    if plan.inverse_order is not None:
        out_rot = out_rot.permute(plan.inverse_order).contiguous()
    if plan.rotary_dim == plan.head_dim:
        return out_rot
    return torch.cat((out_rot, x[..., plan.rotary_dim :]), dim=-1)


def apply_rope_2d_fp32(
    x_2d: Tensor, cos: Tensor, sin: Tensor, *, sin_sign: float = 1.0
) -> Tensor:
    """Apply rotate-half RoPE in FP32 to a contiguous ``[num_rows, rotary_dim]`` tensor."""
    if x_2d.shape[0] == 0:
        return torch.empty_like(x_2d)
    rotary_dim = x_2d.shape[-1]
    half = rotary_dim // 2
    x_3d = x_2d.reshape(-1, cos.shape[0], rotary_dim)
    x1, x2 = x_3d[..., :half].float(), x_3d[..., half:].float()
    c = cos.unsqueeze(0)
    s = sin.unsqueeze(0) * float(sin_sign)
    out1 = x1 * c - x2 * s
    out2 = x2 * c + x1 * s
    return torch.cat((out1, out2), dim=-1).reshape(-1, rotary_dim).to(dtype=x_2d.dtype)


def apply_rope_pytorch(
    x: Tensor,
    positions: Tensor | None = None,
    *,
    theta: float = 1_000_000.0,
    layout: RoPELayout = "auto",
    rotary_dim: int | None = None,
    partial_rotary_factor: float | None = None,
    cos: Tensor | None = None,
    sin: Tensor | None = None,
    validate_positions: bool | None = None,
) -> Tensor:
    """Pure-PyTorch FP32-internal RoPE using the canonical layout and position rules."""
    if x.dtype not in _SUPPORTED_ROPE_DTYPES:
        raise TypeError(f"apply_rope supports fp16, bf16, and fp32, got {x.dtype}.")
    plan, cos_t, sin_t = prepare_rope_inputs(
        x,
        positions,
        theta=theta,
        layout=layout,
        rotary_dim=rotary_dim,
        partial_rotary_factor=partial_rotary_factor,
        cos=cos,
        sin=sin,
        validate_positions=validate_positions,
    )
    if x.numel() == 0:
        return x.clone()
    out_rot_2d = apply_rope_2d_fp32(flatten_rotary_input(x, plan), cos_t, sin_t, sin_sign=1.0)
    return restore_rotary_output(out_rot_2d, x, plan)


def apply_rope(
    x: Tensor,
    positions: Tensor | None = None,
    *,
    theta: float = 1_000_000.0,
    layout: RoPELayout = "auto",
    rotary_dim: int | None = None,
    partial_rotary_factor: float | None = None,
    cos: Tensor | None = None,
    sin: Tensor | None = None,
    validate_positions: bool | None = None,
    backend: Any | None = None,
) -> Tensor:
    """Canonical RoPE entry point shared across Train, Prefill, Decode, and Verify."""
    kwargs: dict[str, Any] = {
        "theta": theta,
        "layout": layout,
        "rotary_dim": rotary_dim,
        "partial_rotary_factor": partial_rotary_factor,
        "cos": cos,
        "sin": sin,
    }
    if validate_positions is not None:
        kwargs["validate_positions"] = validate_positions
    if backend is not None:
        return backend(x, positions, **kwargs)
    if isinstance(x, Tensor) and x.device.type == "npu":
        from rl_engine.backends.ascend.rope.rope import apply_rope_ascend

        return apply_rope_ascend(x, positions, **kwargs)
    return apply_rope_pytorch(x, positions, **kwargs)


__all__ = [
    "ROPE_LAYOUTS",
    "RoPELayout",
    "RoPELayoutPlan",
    "apply_rope",
    "apply_rope_2d_fp32",
    "apply_rope_pytorch",
    "build_rope_cos_sin",
    "flatten_rotary_input",
    "plan_rope_layout",
    "prepare_rope_inputs",
    "resolve_rotary_dim",
    "restore_rotary_output",
    "validate_rope_cos_sin",
]
