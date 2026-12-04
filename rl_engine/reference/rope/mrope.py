# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Pure PyTorch golden reference for interleaved partial-rotary mRoPE (QW4-20).

Qwen4-35B-A3B QSA full-attention layers use:
- head_dim = 256, partial_rotary_factor = 0.25 -> rotary_dim = 64 (half = 32)
- theta = 1e7
- interleaved 3-axis mRoPE section [11, 11, 10] (T / H / W, sum = 32)
- GPT-NeoX rotate-half on the leading `rotary_dim` dimensions and bitwise
  passthrough on `[rotary_dim, head_dim)`.

Supports both head-major training layout `[B, H, S, D]` (with positions `[S]`,
`[B, S]`, or `[3, B, S]`) and token-major packed / rollout layout `[T, H, D]`
(with positions `[T]` or `[3, T]`), plus optional precomputed FP32
`cos_sin_cache` (`[max_pos, rotary_dim]`, matching vLLM's cache format).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache

import torch
from torch import Tensor

QWEN4_HEAD_DIM = 256
QWEN4_ROTARY_DIM = 64
QWEN4_THETA = 10_000_000.0
QWEN4_MROPE_SECTION: tuple[int, int, int] = (11, 11, 10)
SUPPORTED_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def validate_mrope_config(
    head_dim: int,
    rotary_dim: int,
    theta: float,
    mrope_section: Sequence[int],
    *,
    interleaved: bool = False,
) -> tuple[int, int, int]:
    """Validate rotary geometry and return a normalized 3-tuple mRoPE section."""
    if head_dim <= 0:
        raise ValueError(f"head_dim must be positive, got {head_dim}")
    if rotary_dim <= 0 or rotary_dim % 2 != 0:
        raise ValueError(f"rotary_dim must be a positive even integer, got {rotary_dim}")
    if rotary_dim > head_dim:
        raise ValueError(f"rotary_dim ({rotary_dim}) must not exceed head_dim ({head_dim})")
    if not math.isfinite(theta) or theta <= 0.0:
        raise ValueError(f"theta must be a finite positive float, got {theta}")
    section = tuple(int(s) for s in mrope_section)
    if len(section) != 3 or any(s < 0 for s in section):
        raise ValueError(f"mrope_section must be 3 non-negative ints, got {mrope_section!r}")
    half = rotary_dim // 2
    if sum(section) != half:
        raise ValueError(f"sum(mrope_section) ({sum(section)}) must equal rotary_dim // 2 ({half})")
    if interleaved and (
        (section[1] > 0 and section[1] * 3 - 2 >= half)
        or (section[2] > 0 and section[2] * 3 - 1 >= half)
    ):
        raise ValueError(
            f"interleaved mrope_section {section!r} exceeds available H/W slots "
            f"for rotary_dim // 2 = {half}"
        )
    return (section[0], section[1], section[2])


def interleave_mrope_axes(
    x: Tensor,
    mrope_section: Sequence[int] = QWEN4_MROPE_SECTION,
    *,
    interleaved: bool = True,
) -> Tensor:
    """Select per-frequency T/H/W entries from a `[3, ..., half]` tensor.

    Matches vLLM's `apply_interleaved_rope` (interleaved) and standard Qwen2-VL
    section concatenation (non-interleaved) bit for bit.
    """
    if x.ndim < 2 or x.shape[0] != 3:
        raise ValueError(f"Expected 3-axis tensor [3, ..., half], got shape {tuple(x.shape)}")
    half = x.shape[-1]
    section = validate_mrope_config(half * 2, half * 2, 1.0, mrope_section, interleaved=interleaved)
    if not interleaved:
        return torch.cat(
            [chunk[axis] for axis, chunk in enumerate(x.split(section, dim=-1))],
            dim=-1,
        )

    channels = torch.arange(half, device=x.device)
    is_h = (channels % 3 == 1) & (channels < section[1] * 3)
    is_w = (channels % 3 == 2) & (channels < section[2] * 3)
    out = torch.where(is_h, x[1], x[0])
    return torch.where(is_w, x[2], out)


def resolve_mrope_layout(
    x: Tensor,
    positions: Tensor,
) -> tuple[bool, int, int, int, bool]:
    """Validate `(x, positions)` shapes unambiguously.

    Returns ``(token_major, num_heads, seq_len, table_batch, is_3axis)``:
    - 3-D ``x [T, H, D]`` (token-major): ``positions`` is ``[T]`` or ``[3, T]``.
    - 4-D ``x [B, H, S, D]`` (head-major): ``positions`` is ``[S]``, ``[B, S]``,
      or ``[3, B, S]``.
    """
    if not isinstance(x, Tensor):
        raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
    if not isinstance(positions, Tensor):
        raise TypeError(f"positions must be a torch.Tensor, got {type(positions).__name__}")
    if x.dtype not in SUPPORTED_DTYPES:
        raise TypeError(f"x dtype must be float32/bfloat16/float16, got {x.dtype}")
    if positions.is_floating_point() or positions.is_complex() or positions.dtype == torch.bool:
        raise TypeError(f"positions must have an integer dtype, got {positions.dtype}")

    if x.ndim == 3:
        num_tokens, num_heads, _ = x.shape
        if positions.ndim == 1:
            if positions.shape[0] != num_tokens:
                raise ValueError(
                    f"1-D positions length {positions.shape[0]} != num_tokens {num_tokens}"
                )
            return True, num_heads, num_tokens, 1, False
        if positions.ndim == 2:
            if positions.shape != (3, num_tokens):
                raise ValueError(
                    f"2-D positions for 3-D x [T, H, D] must have shape (3, {num_tokens}), "
                    f"got {tuple(positions.shape)}"
                )
            return True, num_heads, num_tokens, 1, True
        raise ValueError(
            f"positions for 3-D x [T, H, D] must be [T] or [3, T], got {tuple(positions.shape)}"
        )

    if x.ndim == 4:
        batch, num_heads, seq_len, _ = x.shape
        if positions.ndim == 1:
            if positions.shape[0] != seq_len:
                raise ValueError(f"1-D positions length {positions.shape[0]} != seq_len {seq_len}")
            return False, num_heads, seq_len, 1, False
        if positions.ndim == 2:
            if positions.shape != (batch, seq_len):
                raise ValueError(
                    f"2-D positions for 4-D x [B, H, S, D] must have shape "
                    f"({batch}, {seq_len}), got {tuple(positions.shape)}"
                )
            return False, num_heads, seq_len, batch, False
        if positions.ndim == 3:
            if positions.shape != (3, batch, seq_len):
                raise ValueError(
                    f"3-D positions for 4-D x [B, H, S, D] must have shape "
                    f"(3, {batch}, {seq_len}), got {tuple(positions.shape)}"
                )
            return False, num_heads, seq_len, batch, True
        raise ValueError(
            f"positions for 4-D x [B, H, S, D] must be [S], [B, S], or [3, B, S], "
            f"got {tuple(positions.shape)}"
        )

    raise ValueError(f"x must be 3-D [T, H, D] or 4-D [B, H, S, D], got shape {tuple(x.shape)}")


def _should_bypass_tensor_cache(dev: torch.device) -> bool:
    """Bypass global tensor caches during tracing, TorchDispatch modes, or CUDA graph capture."""
    if torch.compiler.is_compiling():
        return True
    # Private PyTorch hook. If a release drops it, bypass the caches instead of
    # risking fake tensors from an undetected FakeTensorMode being cached.
    dispatch_stack_len = getattr(torch._C, "_len_torch_dispatch_stack", None)
    if dispatch_stack_len is None or dispatch_stack_len() > 0:
        return True
    return dev.type == "cuda" and torch.cuda.is_current_stream_capturing()


def _make_axis_indices(
    section: tuple[int, int, int], interleaved: bool, dev: torch.device
) -> Tensor:
    half = sum(section)
    if not interleaved:
        return torch.cat(
            [
                torch.full((count,), axis, dtype=torch.long, device=dev)
                for axis, count in enumerate(section)
                if count > 0
            ]
        )
    channels = torch.arange(half, device=dev)
    is_h = (channels % 3 == 1) & (channels < section[1] * 3)
    is_w = (channels % 3 == 2) & (channels < section[2] * 3)
    axis = torch.where(is_h, 1, 0)
    return torch.where(is_w, 2, axis).to(dtype=torch.long)


def _make_inv_freq(half: int, theta: float, dev: torch.device) -> Tensor:
    return 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32, device=dev) / half))


def _make_col_indices(half: int, dev: torch.device) -> tuple[Tensor, Tensor]:
    col_cos = torch.arange(half, dtype=torch.long, device=dev)
    return col_cos, col_cos + half


# Small static geometry tables (half elements each; ~256 B for Qwen4). Clear
# via `_cached_*.cache_clear()` if resetting a CUDA context in-process.
@lru_cache(maxsize=64)
def _cached_axis_indices(
    section: tuple[int, int, int], interleaved: bool, device_str: str
) -> Tensor:
    return _make_axis_indices(section, interleaved, torch.device(device_str))


@lru_cache(maxsize=64)
def _cached_inv_freq(half: int, theta: float, device_str: str) -> Tensor:
    return _make_inv_freq(half, theta, torch.device(device_str))


@lru_cache(maxsize=64)
def _cached_col_indices(half: int, device_str: str) -> tuple[Tensor, Tensor]:
    return _make_col_indices(half, torch.device(device_str))


def _build_mrope_cos_sin_validated(
    positions: Tensor,
    *,
    rotary_dim: int,
    theta: float,
    section: tuple[int, int, int],
    interleaved: bool,
    is_3axis: bool,
    cos_sin_cache: Tensor | None,
    device: torch.device | None,
) -> tuple[Tensor, Tensor]:
    half = rotary_dim // 2
    dev = positions.device if device is None else device
    pos_dev = positions.to(device=dev)
    resolved_dev = pos_dev.device
    bypass_cache = _should_bypass_tensor_cache(resolved_dev)
    dev_key = str(resolved_dev)

    if cos_sin_cache is not None:
        if not isinstance(cos_sin_cache, Tensor):
            raise TypeError("cos_sin_cache must be a torch.Tensor")
        if cos_sin_cache.ndim != 2 or cos_sin_cache.shape[1] != rotary_dim:
            raise ValueError(
                f"cos_sin_cache must have shape [max_pos, {rotary_dim}], "
                f"got {tuple(cos_sin_cache.shape)}"
            )
        if cos_sin_cache.dtype != torch.float32:
            raise TypeError(f"cos_sin_cache must be float32, got {cos_sin_cache.dtype}")
        if cos_sin_cache.device != resolved_dev:
            raise RuntimeError(
                f"cos_sin_cache device ({cos_sin_cache.device}) must match target device "
                f"({resolved_dev})"
            )
        if is_3axis:
            axis_idx = (
                _make_axis_indices(section, interleaved, resolved_dev)
                if bypass_cache
                else _cached_axis_indices(section, interleaved, dev_key)
            )
            col_cos, col_sin = (
                _make_col_indices(half, resolved_dev)
                if bypass_cache
                else _cached_col_indices(half, dev_key)
            )
            sel_pos = (
                pos_dev.reshape(3, -1)
                .index_select(0, axis_idx)
                .transpose(0, 1)
                .to(dtype=torch.long)
            )
            return (
                cos_sin_cache[sel_pos, col_cos].contiguous(),
                cos_sin_cache[sel_pos, col_sin].contiguous(),
            )
        cos_sin = cos_sin_cache[pos_dev.reshape(-1).to(dtype=torch.long)]
        cos, sin = cos_sin.chunk(2, dim=-1)
        return cos.contiguous(), sin.contiguous()

    inv_freq = (
        _make_inv_freq(half, float(theta), resolved_dev)
        if bypass_cache
        else _cached_inv_freq(half, float(theta), dev_key)
    )
    if is_3axis:
        axis_idx = (
            _make_axis_indices(section, interleaved, resolved_dev)
            if bypass_cache
            else _cached_axis_indices(section, interleaved, dev_key)
        )
        sel_pos = pos_dev.reshape(3, -1).index_select(0, axis_idx).transpose(0, 1)
        freqs = sel_pos.to(dtype=torch.float32) * inv_freq
        return freqs.cos().contiguous(), freqs.sin().contiguous()

    freqs = pos_dev.reshape(-1).to(dtype=torch.float32).unsqueeze(-1) * inv_freq
    return freqs.cos().contiguous(), freqs.sin().contiguous()


def build_mrope_cos_sin(
    positions: Tensor,
    *,
    rotary_dim: int = QWEN4_ROTARY_DIM,
    theta: float = QWEN4_THETA,
    mrope_section: Sequence[int] = QWEN4_MROPE_SECTION,
    interleaved: bool = True,
    is_3axis: bool | None = None,
    cos_sin_cache: Tensor | None = None,
    device: torch.device | None = None,
) -> tuple[Tensor, Tensor]:
    """Compute or gather FP32 ``(cos, sin)`` tables of shape ``[table_len, rotary_dim // 2]``.

    ``is_3axis`` is inferred when ``positions`` rank is unambiguous:
    - 1-D ``[T]`` -> ``False`` (raises if ``is_3axis=True``).
    - 3-D ``[3, B, S]`` -> ``True`` (raises if ``shape[0] != 3`` or ``is_3axis=False``).
    - 2-D ``[3, T]`` vs ``[B, S]`` -> raises when ``shape[0] == 3`` and ``is_3axis is None``
      so 3-axis packed positions are never silently flattened as 1-axis batch positions.

    When ``cos_sin_cache`` is provided, ``positions`` must be non-negative indices
    in ``[0, cos_sin_cache.shape[0])``; bounds are not synchronized back to CPU on
    the GPU hot path.
    """
    if not isinstance(positions, Tensor):
        raise TypeError(f"positions must be a torch.Tensor, got {type(positions).__name__}")
    if positions.is_floating_point() or positions.is_complex() or positions.dtype == torch.bool:
        raise TypeError(f"positions must have an integer dtype, got {positions.dtype}")
    if is_3axis is not None and not isinstance(is_3axis, bool):
        raise TypeError(f"is_3axis must be a bool or None, got {type(is_3axis).__name__}")

    if positions.ndim == 1:
        if is_3axis is True:
            raise ValueError(
                f"is_3axis=True requires 2-D [3, T] or 3-D [3, B, S] positions, "
                f"got 1-D shape {tuple(positions.shape)}"
            )
        resolved_3axis = False
    elif positions.ndim == 2:
        if is_3axis is True:
            if positions.shape[0] != 3:
                raise ValueError(
                    f"2-D 3-axis positions must have shape [3, T], got {tuple(positions.shape)}"
                )
            resolved_3axis = True
        elif is_3axis is False:
            resolved_3axis = False
        else:
            if positions.shape[0] == 3:
                raise ValueError(
                    f"2-D positions with shape {tuple(positions.shape)} are ambiguous "
                    "between 3-axis [3, T] and 1-axis [B=3, S]; pass is_3axis explicitly"
                )
            resolved_3axis = False
    elif positions.ndim == 3:
        if positions.shape[0] != 3:
            raise ValueError(
                f"3-D positions must have shape [3, B, S], got {tuple(positions.shape)}"
            )
        if is_3axis is False:
            raise ValueError(
                f"3-D positions {tuple(positions.shape)} require is_3axis=True (or None)"
            )
        resolved_3axis = True
    else:
        raise ValueError(
            f"positions must be 1-D [T], 2-D [B, S]/[3, T], or 3-D [3, B, S], "
            f"got shape {tuple(positions.shape)}"
        )

    section = validate_mrope_config(
        rotary_dim, rotary_dim, theta, mrope_section, interleaved=interleaved
    )
    return _build_mrope_cos_sin_validated(
        positions,
        rotary_dim=rotary_dim,
        theta=theta,
        section=section,
        interleaved=interleaved,
        is_3axis=resolved_3axis,
        cos_sin_cache=cos_sin_cache,
        device=device,
    )


def build_mrope_cos_sin_cache(
    max_position_embeddings: int,
    *,
    rotary_dim: int = QWEN4_ROTARY_DIM,
    theta: float = QWEN4_THETA,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Build vLLM-compatible FP32 ``[max_pos, rotary_dim]`` ``cos | sin`` cache."""
    if max_position_embeddings <= 0:
        raise ValueError(f"max_position_embeddings must be positive, got {max_position_embeddings}")
    validate_mrope_config(rotary_dim, rotary_dim, theta, (rotary_dim // 2, 0, 0))
    half = rotary_dim // 2
    dev = torch.device(device)
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32, device=dev) / half))
    t = torch.arange(max_position_embeddings, dtype=torch.float32, device=dev)
    freqs = torch.outer(t, inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).contiguous()


class NativeMRoPEOp:
    """Pure PyTorch golden for interleaved partial-rotary mRoPE (QW4-20).

    Defaults match Qwen4-35B-A3B QSA layers: ``rotary_dim=64`` (on ``head_dim=256``),
    ``theta=1e7``, ``mrope_section=(11, 11, 10)``, ``interleaved=True``.
    """

    op_class = "elementwise"

    def __call__(
        self,
        x: Tensor,
        positions: Tensor,
        *,
        rotary_dim: int = QWEN4_ROTARY_DIM,
        theta: float = QWEN4_THETA,
        mrope_section: Sequence[int] = QWEN4_MROPE_SECTION,
        interleaved: bool = True,
        cos_sin_cache: Tensor | None = None,
    ) -> Tensor:
        return self.forward(
            x,
            positions,
            rotary_dim=rotary_dim,
            theta=theta,
            mrope_section=mrope_section,
            interleaved=interleaved,
            cos_sin_cache=cos_sin_cache,
        )

    def forward(
        self,
        x: Tensor,
        positions: Tensor,
        *,
        rotary_dim: int = QWEN4_ROTARY_DIM,
        theta: float = QWEN4_THETA,
        mrope_section: Sequence[int] = QWEN4_MROPE_SECTION,
        interleaved: bool = True,
        cos_sin_cache: Tensor | None = None,
    ) -> Tensor:
        """Apply partial interleaved mRoPE; compute rotation in fp32, return ``x.dtype``."""
        return self._apply(
            x,
            positions,
            rotary_dim=rotary_dim,
            theta=theta,
            mrope_section=mrope_section,
            interleaved=interleaved,
            cos_sin_cache=cos_sin_cache,
            out_fp32=False,
        )

    def forward_fp32(
        self,
        x: Tensor,
        positions: Tensor,
        *,
        rotary_dim: int = QWEN4_ROTARY_DIM,
        theta: float = QWEN4_THETA,
        mrope_section: Sequence[int] = QWEN4_MROPE_SECTION,
        interleaved: bool = True,
        cos_sin_cache: Tensor | None = None,
    ) -> Tensor:
        """FP32 golden reference: rotation and passthrough output are fp32."""
        return self._apply(
            x,
            positions,
            rotary_dim=rotary_dim,
            theta=theta,
            mrope_section=mrope_section,
            interleaved=interleaved,
            cos_sin_cache=cos_sin_cache,
            out_fp32=True,
        )

    @staticmethod
    def _apply(
        x: Tensor,
        positions: Tensor,
        *,
        rotary_dim: int,
        theta: float,
        mrope_section: Sequence[int],
        interleaved: bool,
        cos_sin_cache: Tensor | None,
        out_fp32: bool,
    ) -> Tensor:
        head_dim = x.shape[-1]
        section = validate_mrope_config(
            head_dim, rotary_dim, theta, mrope_section, interleaved=interleaved
        )
        token_major, _num_heads, seq_len, table_batch, is_3axis = resolve_mrope_layout(x, positions)
        half = rotary_dim // 2
        cos_2d, sin_2d = _build_mrope_cos_sin_validated(
            positions,
            rotary_dim=rotary_dim,
            theta=theta,
            section=section,
            interleaved=interleaved,
            is_3axis=is_3axis,
            cos_sin_cache=cos_sin_cache,
            device=x.device,
        )

        if token_major:
            cos = cos_2d.view(seq_len, 1, half)
            sin = sin_2d.view(seq_len, 1, half)
        else:
            cos = cos_2d.view(table_batch, 1, seq_len, half)
            sin = sin_2d.view(table_batch, 1, seq_len, half)

        x_rot = x[..., :rotary_dim].float()
        x1 = x_rot[..., :half]
        x2 = x_rot[..., half:]
        out1 = x1 * cos - x2 * sin
        out2 = x2 * cos + x1 * sin
        rot_out = torch.cat((out1, out2), dim=-1)

        if out_fp32:
            if rotary_dim == head_dim:
                return rot_out
            return torch.cat((rot_out, x[..., rotary_dim:].float()), dim=-1)

        rot_out = rot_out.to(dtype=x.dtype)
        if rotary_dim == head_dim:
            return rot_out
        return torch.cat((rot_out, x[..., rotary_dim:]), dim=-1)


__all__ = [
    "NativeMRoPEOp",
    "QWEN4_HEAD_DIM",
    "QWEN4_MROPE_SECTION",
    "QWEN4_ROTARY_DIM",
    "QWEN4_THETA",
    "build_mrope_cos_sin",
    "build_mrope_cos_sin_cache",
    "interleave_mrope_axes",
    "resolve_mrope_layout",
    "validate_mrope_config",
]
