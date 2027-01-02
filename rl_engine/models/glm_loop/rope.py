# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict interleaved (GPT-J pair) RoPE for GLM-5.4 MLA (RFC #1388 row 14).

Attention RoPE and DSA indexer RoPE are intentionally separate entry points
with separate tables and configurations. The table holds FP32 cos/sin values;
the rotation runs in FP32 and rounds once to the requested output dtype.
"""

from __future__ import annotations

import threading
from collections import OrderedDict

import torch
from torch import Tensor

from .config import IndexerRoPEConfig

# Default-table bound: positions must be in [0, DEFAULT_MAX_POSITION).
DEFAULT_MAX_POSITION = 1_048_576

# Bounded LRU cache of default RoPE tables, keyed by
# (namespace, rope_dim, theta, device). Attention and indexer tables use
# separate namespaces so they never alias even when dims/theta coincide.
# The stored table is grown on demand and sliced for smaller requests so
# repeated calls (per layer, Q and KV paths) do not allocate a fresh table.
# Retention is bounded both by entry count and total bytes.
_DEFAULT_TABLE_CACHE: OrderedDict[tuple[str, int, float, str], Tensor] = OrderedDict()
_DEFAULT_TABLE_CACHE_LOCK = threading.Lock()
_DEFAULT_TABLE_CACHE_MAX_ENTRIES = 4
_DEFAULT_TABLE_CACHE_MAX_BYTES = 512 * 1024 * 1024


def _validate_rope_dim(rope_dim: int) -> None:
    if not isinstance(rope_dim, int) or rope_dim <= 0 or rope_dim % 2 != 0:
        raise ValueError(f"rope_dim must be a positive even integer, got {rope_dim!r}")


def _validate_theta(theta: float) -> None:
    if not isinstance(theta, (int, float)) or theta <= 0:
        raise ValueError(f"rope theta must be positive, got {theta!r}")


def build_rope_cos_sin_table(
    max_len: int,
    rope_dim: int,
    theta: float,
    *,
    device: torch.device | str | None = None,
) -> Tensor:
    """Return FP32 ``[max_len, rope_dim]`` = ``cos | sin`` in GPT-J pair order.

    Pair ``i`` uses frequency ``1 / theta ** (2i / rope_dim)`` and covers
    ``(x[2i], x[2i + 1])``. Only the first ``max_len`` positions are stored.
    """
    _validate_rope_dim(rope_dim)
    _validate_theta(theta)
    if max_len < 0:
        raise ValueError(f"max_len must be non-negative, got {max_len}")
    dev = torch.device(device) if device is not None else torch.device("cpu")
    half = rope_dim // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=dev) / float(rope_dim))
    )
    positions = torch.arange(max_len, dtype=torch.float32, device=dev)
    freqs = positions[:, None] * inv_freq[None, :]
    cos = freqs.cos()
    sin = freqs.sin()
    assert cos.shape == (max_len, half)
    return torch.cat((cos, sin), dim=-1).contiguous()


def _positions_long(positions: Tensor) -> Tensor:
    if not isinstance(positions, Tensor):
        raise TypeError(f"positions must be a Tensor, got {type(positions)!r}")
    if positions.dim() != 1:
        raise ValueError(f"positions must be 1-D [T], got shape {tuple(positions.shape)}")
    if positions.dtype not in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    ):
        raise TypeError(f"positions must be an integer tensor, got {positions.dtype}")
    pos = positions.long()
    if pos.numel() and int(pos.min()) < 0:
        raise ValueError("positions must be non-negative")
    return pos


def _gather_cos_sin(positions: Tensor, table: Tensor, rope_dim: int) -> tuple[Tensor, Tensor]:
    if table.dtype != torch.float32:
        raise ValueError(
            f"RoPE table must be FP32 to keep the strict rounding contract, got {table.dtype}"
        )
    if table.dim() != 2 or table.shape[-1] != rope_dim:
        raise ValueError(
            f"RoPE table must be [max_len, {rope_dim}], got shape {tuple(table.shape)}"
        )
    if positions.numel() and int(positions.max()) >= table.shape[0]:
        raise ValueError(
            f"position {int(positions.max())} is outside the RoPE table "
            f"(max_len={table.shape[0]})"
        )
    cs = table[positions]
    half = rope_dim // 2
    return cs[:, :half], cs[:, half:]


def _align_cos_sin(
    x: Tensor, positions: Tensor, table: Tensor, rope_dim: int
) -> tuple[Tensor, Tensor]:
    cos, sin = _gather_cos_sin(positions, table, rope_dim)
    extra = x.dim() - 2
    if extra > 0:
        view = (cos.shape[0],) + (1,) * extra + (cos.shape[-1],)
        cos = cos.view(view)
        sin = sin.view(view)
    return cos, sin


def _rotate_pairs_fp32(x: Tensor, cos: Tensor, sin: Tensor, *, inverse: bool) -> Tensor:
    """Rotate GPT-J pairs on the last dimension in FP32 (no rounding here)."""
    half = x.shape[-1] // 2
    pairs = x.unflatten(-1, (half, 2))
    x0 = pairs[..., 0]
    x1 = pairs[..., 1]
    if inverse:
        out0 = x0 * cos + x1 * sin
        out1 = x1 * cos - x0 * sin
    else:
        out0 = x0 * cos - x1 * sin
        out1 = x1 * cos + x0 * sin
    return torch.stack((out0, out1), dim=-1).flatten(-2)


def _validate_max_position(max_position: int) -> None:
    if not isinstance(max_position, int) or max_position <= 0:
        raise ValueError(f"max_position must be a positive integer, got {max_position!r}")


def _resolve_table(
    positions: Tensor,
    rope_dim: int,
    theta: float,
    cos_sin_cache: Tensor | None,
    device: torch.device,
    max_position: int,
    table_namespace: str,
) -> Tensor:
    _validate_rope_dim(rope_dim)
    _validate_theta(theta)
    _validate_max_position(max_position)
    if cos_sin_cache is not None:
        if not isinstance(cos_sin_cache, Tensor):
            raise TypeError("cos_sin_cache must be a Tensor or None")
        if cos_sin_cache.device != device:
            raise ValueError(
                f"cos_sin_cache device {cos_sin_cache.device} does not match input {device}"
            )
        return cos_sin_cache
    max_len = int(positions.max()) + 1 if positions.numel() else 0
    if max_len > max_position:
        raise ValueError(
            f"position {max_len - 1} is outside the default-table range "
            f"[0, {max_position}); pass an explicit cos_sin_cache for longer contexts"
        )
    return _default_table(table_namespace, rope_dim, theta, device, max_len)


def _default_table(
    table_namespace: str,
    rope_dim: int,
    theta: float,
    device: torch.device,
    max_len: int,
) -> Tensor:
    """Return a shared default table covering ``[0, max_len)``.

    The cache holds at most one (largest) table per
    (namespace, rope_dim, theta, device) key, at most
    ``_DEFAULT_TABLE_CACHE_MAX_ENTRIES`` keys, and at most
    ``_DEFAULT_TABLE_CACHE_MAX_BYTES`` total bytes. Callers must treat the
    returned tensor as read-only.
    """
    key = (str(table_namespace), int(rope_dim), float(theta), str(device))
    with _DEFAULT_TABLE_CACHE_LOCK:
        cached = _DEFAULT_TABLE_CACHE.get(key)
        if cached is not None and cached.shape[0] >= max_len:
            _DEFAULT_TABLE_CACHE.move_to_end(key)
            return cached if cached.shape[0] == max_len else cached[:max_len]
        table = build_rope_cos_sin_table(max_len, rope_dim, theta, device=device)
        table_bytes = table.numel() * table.element_size()
        if table_bytes > _DEFAULT_TABLE_CACHE_MAX_BYTES:
            _DEFAULT_TABLE_CACHE.pop(key, None)
            return table
        while _DEFAULT_TABLE_CACHE and (
            len(_DEFAULT_TABLE_CACHE) >= _DEFAULT_TABLE_CACHE_MAX_ENTRIES
            or sum(t.numel() * t.element_size() for t in _DEFAULT_TABLE_CACHE.values())
            + table_bytes
            > _DEFAULT_TABLE_CACHE_MAX_BYTES
        ):
            _DEFAULT_TABLE_CACHE.popitem(last=False)
        _DEFAULT_TABLE_CACHE[key] = table
        _DEFAULT_TABLE_CACHE.move_to_end(key)
        return table


class _InterleavedRoPEFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        positions: Tensor,
        rope_dim: int,
        theta: float,
        cos_sin_cache: Tensor | None,
        inverse: bool,
        out_dtype: torch.dtype | None,
        max_position: int,
        table_namespace: str,
    ) -> Tensor:
        if x.dim() < 2:
            raise ValueError(f"RoPE input must have at least 2 dimensions, got {x.dim()}")
        if x.shape[0] != positions.shape[0]:
            raise ValueError(
                f"positions length {positions.shape[0]} does not match input rows {x.shape[0]}"
            )
        if rope_dim > x.shape[-1]:
            raise ValueError(f"rope_dim {rope_dim} exceeds input last dimension {x.shape[-1]}")
        target_dtype = x.dtype if out_dtype is None else out_dtype
        table = _resolve_table(
            positions,
            rope_dim,
            theta,
            cos_sin_cache,
            x.device,
            max_position,
            table_namespace,
        )
        cos, sin = _align_cos_sin(x, positions, table, rope_dim)
        rope = x[..., -rope_dim:].float()
        rotated = _rotate_pairs_fp32(rope, cos, sin, inverse=inverse).to(target_dtype)
        if rope_dim == x.shape[-1]:
            out = rotated
        else:
            out = torch.cat((x[..., :-rope_dim].to(target_dtype), rotated), dim=-1)
        ctx.save_for_backward(cos, sin)
        ctx.rope_dim = rope_dim
        ctx.inverse = inverse
        ctx.x_dtype = x.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        cos, sin = ctx.saved_tensors
        rope_dim = ctx.rope_dim
        grad = grad_out[..., -rope_dim:].float()
        grad_rope = _rotate_pairs_fp32(grad, cos, sin, inverse=not ctx.inverse)
        grad_rope = grad_rope.to(ctx.x_dtype)
        if rope_dim == grad_out.shape[-1]:
            grad_x = grad_rope
        else:
            grad_x = torch.cat((grad_out[..., :-rope_dim].to(ctx.x_dtype), grad_rope), dim=-1)
        return grad_x, None, None, None, None, None, None, None, None


def _apply_interleaved_rope_impl(
    x: Tensor,
    positions: Tensor,
    *,
    rope_dim: int,
    theta: float,
    cos_sin_cache: Tensor | None,
    inverse: bool,
    out_dtype: torch.dtype | None,
    max_position: int | None,
    table_namespace: str,
) -> Tensor:
    pos = _positions_long(positions)
    if pos.device != x.device:
        raise ValueError(
            f"positions are on {pos.device}, input is on {x.device}; "
            "move positions explicitly instead of relying on an implicit device copy"
        )
    limit = DEFAULT_MAX_POSITION if max_position is None else max_position
    return _InterleavedRoPEFunction.apply(
        x,
        pos,
        int(rope_dim),
        float(theta),
        cos_sin_cache,
        bool(inverse),
        out_dtype,
        int(limit),
        str(table_namespace),
    )


def apply_interleaved_rope(
    x: Tensor,
    positions: Tensor,
    *,
    rope_dim: int,
    theta: float,
    cos_sin_cache: Tensor | None = None,
    inverse: bool = False,
    out_dtype: torch.dtype | None = None,
    max_position: int | None = None,
) -> Tensor:
    """Apply interleaved RoPE to the last ``rope_dim`` channels of ``x``.

    ``x`` is ``[T, ..., D]`` (typically ``[T, H, qk_head_dim]``); ``positions``
    is int64 ``[T]``. The prefix ``x[..., :-rope_dim]`` is left untouched.
    ``out_dtype=None`` keeps ``x.dtype``; pass ``torch.float32`` to inspect the
    value before the single final rounding. When ``cos_sin_cache`` is not
    supplied, positions must be in ``[0, max_position)`` (default
    ``DEFAULT_MAX_POSITION``); pass an explicit table for longer contexts.
    """
    return _apply_interleaved_rope_impl(
        x,
        positions,
        rope_dim=rope_dim,
        theta=theta,
        cos_sin_cache=cos_sin_cache,
        inverse=inverse,
        out_dtype=out_dtype,
        max_position=max_position,
        table_namespace="attention",
    )


def build_indexer_rope_table(
    max_len: int,
    config: IndexerRoPEConfig,
    *,
    device: torch.device | str | None = None,
) -> Tensor:
    """Independent FP32 table for the DSA indexer rotation."""
    if config.head_dim < config.rope_dim:
        raise ValueError(
            f"indexer head_dim {config.head_dim} is smaller than rope_dim {config.rope_dim}"
        )
    return build_rope_cos_sin_table(max_len, config.rope_dim, config.theta, device=device)


def apply_indexer_rope(
    x: Tensor,
    positions: Tensor,
    config: IndexerRoPEConfig,
    *,
    cos_sin_cache: Tensor | None = None,
    inverse: bool = False,
    out_dtype: torch.dtype | None = None,
    max_position: int | None = None,
) -> Tensor:
    """Apply the DSA indexer rotation, separate from attention RoPE.

    ``x`` is ``[T, index_heads, index_head_dim]`` (or another layout whose last
    dimension is ``config.head_dim``). This function never shares a table with
    ``apply_interleaved_rope`` unless the caller explicitly passes one.
    """
    if x.dim() < 2 or x.shape[-1] != config.head_dim:
        raise ValueError(
            f"indexer RoPE expects last dimension {config.head_dim}, got {tuple(x.shape)}"
        )
    return _apply_interleaved_rope_impl(
        x,
        positions,
        rope_dim=config.rope_dim,
        theta=config.theta,
        cos_sin_cache=cos_sin_cache,
        inverse=inverse,
        out_dtype=out_dtype,
        max_position=max_position,
        table_namespace="indexer",
    )


__all__ = [
    "apply_indexer_rope",
    "apply_interleaved_rope",
    "build_indexer_rope_table",
    "build_rope_cos_sin_table",
]
