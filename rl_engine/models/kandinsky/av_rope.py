# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kandinsky video/audio rotary position embeddings (RFC #1209 row 13).

The tables mirror the pinned Diffusers ``Kandinsky6RoPE1D`` and ``Kandinsky6RoPE3D``
modules: frequency tables and angles are FP32 buffers, the transform is applied in
FP32 and cast back to the input dtype.  Video positions support an explicit image
tail whose temporal index reuses position zero, the configured ``(1, 2, 2)`` axis
scales and the cross-attention stream pairing used when ``ca_rope`` is enabled.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from rl_engine.models.kandinsky.profiles import AUDIO_FREQS_SCALING

DEFAULT_MAX_PERIOD = 10000.0
DEFAULT_MAX_POS_1D = 2048
DEFAULT_MAX_POS_3D = (128, 128, 128)
KANDINSKY_LITE_AXES_DIMS = (16, 24, 24)
KANDINSKY_LITE_VIDEO_SCALE_FACTOR = (1.0, 2.0, 2.0)


class RoPEError(ValueError):
    """Raised when a Kandinsky rotary-position configuration or input is invalid."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RoPEError(message)


def _require_positive_int(value: object, name: str) -> int:
    _require(
        isinstance(value, int) and not isinstance(value, bool) and value > 0,
        f"{name} must be a positive integer, got {value!r}",
    )
    return value  # type: ignore[return-value]


def _require_even_positive_int(value: object, name: str) -> int:
    number = _require_positive_int(value, name)
    _require(number % 2 == 0, f"{name} must be even, got {number!r}")
    return number


def _require_positive_finite(value: object, name: str) -> float:
    _require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) > 0.0,
        f"{name} must be a positive finite number, got {value!r}",
    )
    return float(value)


def _validate_axes_dims(axes_dims: object) -> tuple[int, int, int]:
    _require(
        isinstance(axes_dims, (tuple, list)) and len(axes_dims) == 3,
        f"axes_dims must be a 3-tuple, got {axes_dims!r}",
    )
    return tuple(
        _require_even_positive_int(dim, f"axes_dims[{index}]")
        for index, dim in enumerate(axes_dims)  # type: ignore[arg-type]
    )  # type: ignore[return-value]


def _validate_max_pos(max_pos: object, *, rank: int) -> tuple[int, ...]:
    _require(
        isinstance(max_pos, (tuple, list)) and len(max_pos) == rank,
        f"max_pos must be a {rank}-tuple, got {max_pos!r}",
    )
    return tuple(
        _require_positive_int(entry, f"max_pos[{index}]")
        for index, entry in enumerate(max_pos)  # type: ignore[arg-type]
    )


def _validate_scale_factor(scale_factor: object) -> tuple[float, float, float]:
    _require(
        isinstance(scale_factor, (tuple, list)) and len(scale_factor) == 3,
        f"scale_factor must be a 3-tuple, got {scale_factor!r}",
    )
    return tuple(
        _require_positive_finite(entry, f"scale_factor[{index}]")
        for index, entry in enumerate(scale_factor)  # type: ignore[arg-type]
    )  # type: ignore[return-value]


def _validate_positions(
    pos: object,
    *,
    max_pos: tuple[int, ...],
    name: str,
) -> tuple[Tensor, ...]:
    if isinstance(pos, Tensor):
        positions = (pos,)
    elif isinstance(pos, (tuple, list)):
        positions = tuple(pos)
    else:
        raise RoPEError(f"{name} must be a tensor or tuple of tensors, got {type(pos)!r}")
    _require(
        len(positions) == len(max_pos),
        f"{name} must provide {len(max_pos)} axis position tensors, got {len(positions)}",
    )
    normalized: list[Tensor] = []
    for axis, (positions_for_axis, limit) in enumerate(zip(positions, max_pos, strict=True)):
        _require(
            isinstance(positions_for_axis, Tensor),
            f"{name}[{axis}] must be a torch.Tensor",
        )
        _require(
            positions_for_axis.dim() == 1,
            f"{name}[{axis}] must be 1D, got shape {tuple(positions_for_axis.shape)}",
        )
        _require(
            not positions_for_axis.is_floating_point()
            and not positions_for_axis.is_complex()
            and positions_for_axis.dtype != torch.bool,
            f"{name}[{axis}] must have an integer dtype, got {positions_for_axis.dtype}",
        )
        positions_for_axis = positions_for_axis.to(dtype=torch.long)
        if positions_for_axis.numel() > 0:
            _require(
                bool((positions_for_axis >= 0).all().item())
                and bool((positions_for_axis < limit).all().item()),
                f"{name}[{axis}] entries must lie in [0, {limit})",
            )
        normalized.append(positions_for_axis)
    return tuple(normalized)


def get_freqs(
    dim: int,
    max_period: float = DEFAULT_MAX_PERIOD,
    *,
    device: torch.device | str | None = None,
) -> Tensor:
    """Return FP32 inverse frequencies matching the pinned Diffusers formula."""
    dim = _require_positive_int(dim, "dim")
    max_period = _require_positive_finite(max_period, "max_period")
    return torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=dim, dtype=torch.float32, device=device)
        / dim
    )


def _rope_2x2(angles: Tensor) -> Tensor:
    """Build the ``[..., 2, 2]`` rotation matrix from FP32 angles."""
    cos, sin = torch.cos(angles), torch.sin(angles)
    rope = torch.stack([cos, -sin, sin, cos], dim=-1)
    return rope.view(*rope.shape[:-1], 2, 2)


class KandinskyRoPE1D(nn.Module):
    """FP32 1-D rotary tables for temporal audio/text sequences."""

    def __init__(
        self,
        dim: int,
        *,
        max_pos: int = DEFAULT_MAX_POS_1D,
        max_period: float = DEFAULT_MAX_PERIOD,
        freqs_scaling: float = 1.0,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        dim = _require_even_positive_int(dim, "dim")
        max_pos = _require_positive_int(max_pos, "max_pos")
        max_period = _require_positive_finite(max_period, "max_period")
        freqs_scaling = _require_positive_finite(freqs_scaling, "freqs_scaling")
        self.dim = dim
        self.max_pos = max_pos
        self.max_period = max_period
        self.freqs_scaling = freqs_scaling
        angles = self._build_angles(device=device)
        self.register_buffer("angles", angles, persistent=False)

    def _build_angles(self, *, device: torch.device | str | None = None) -> Tensor:
        # Pinned modules always compute the angles on CPU; exp rounds differently
        # on GPU, which would make table bits depend on how the module was created.
        # `device="cpu"` is explicit so a surrounding default device (for example
        # `with torch.device("cuda"):` in inference engines) cannot move the math.
        freq = get_freqs(self.dim // 2, self.max_period, device="cpu") * self.freqs_scaling
        angles = torch.outer(
            torch.arange(self.max_pos, dtype=torch.float32, device="cpu"),
            freq,
        )
        # A bare factory call resolves the device factories currently target,
        # which follows a surrounding `with torch.device(...)` context.
        return angles.to(device=device if device is not None else torch.empty(0).device)

    def _apply(self, fn, recurse: bool = True):  # type: ignore[override]
        was_meta = self.angles.is_meta
        original_angles = self.angles.clone()
        super()._apply(fn, recurse=recurse)
        # RoPE tables are precision-critical buffers and keep their exact FP32 values
        # when the module is moved to a device or cast to a lower dtype.
        target_device = self.angles.device
        if was_meta:
            self.angles = self._build_angles(device=target_device)
        else:
            self.angles = original_angles.to(device=target_device, dtype=torch.float32)
        return self

    @property
    def half_dim(self) -> int:
        return self.dim // 2

    def angles_for(self, pos: Tensor) -> Tensor:
        positions = _validate_positions(pos, max_pos=(self.max_pos,), name="pos")[0]
        return self.angles.to(device=positions.device)[positions]

    def forward(self, pos: Tensor) -> Tensor:
        angles = self.angles_for(pos)
        rope = _rope_2x2(angles)
        # Diffusers returns [1, S, D/2, 2, 2].
        return rope.unsqueeze(-4)


class KandinskyRoPE3D(nn.Module):
    """FP32 3-D rotary tables for visual ``(t, h, w)`` patch tokens."""

    def __init__(
        self,
        axes_dims: tuple[int, int, int] = KANDINSKY_LITE_AXES_DIMS,
        *,
        max_pos: tuple[int, int, int] = DEFAULT_MAX_POS_3D,
        max_period: float = DEFAULT_MAX_PERIOD,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        axes_dims = _validate_axes_dims(axes_dims)
        max_pos = tuple(_validate_max_pos(max_pos, rank=3))  # type: ignore[assignment]
        max_period = _require_positive_finite(max_period, "max_period")
        self.axes_dims = axes_dims
        self.max_pos = max_pos
        self.max_period = max_period
        for axis in range(3):
            self.register_buffer(
                f"angles_{axis}",
                self._build_axis_angles(axis, device=device),
                persistent=False,
            )

    def _build_axis_angles(
        self,
        axis: int,
        *,
        device: torch.device | str | None = None,
    ) -> Tensor:
        dim = self.axes_dims[axis]
        limit = self.max_pos[axis]
        # Compute on CPU for bit-identical tables across CPU/GPU/meta creation.
        # `device="cpu"` is explicit so a surrounding default device (for example
        # `with torch.device("cuda"):` in inference engines) cannot move the math.
        freq = get_freqs(dim // 2, self.max_period, device="cpu")
        angles = torch.outer(
            torch.arange(limit, dtype=torch.float32, device="cpu"),
            freq,
        )
        # A bare factory call resolves the device factories currently target,
        # which follows a surrounding `with torch.device(...)` context.
        return angles.to(device=device if device is not None else torch.empty(0).device)

    def _apply(self, fn, recurse: bool = True):  # type: ignore[override]
        was_meta = [getattr(self, f"angles_{axis}").is_meta for axis in range(3)]
        originals = [getattr(self, f"angles_{axis}").clone() for axis in range(3)]
        super()._apply(fn, recurse=recurse)
        for axis, original in enumerate(originals):
            target_device = getattr(self, f"angles_{axis}").device
            table = (
                self._build_axis_angles(axis, device=target_device)
                if was_meta[axis]
                else original.to(device=target_device, dtype=torch.float32)
            )
            setattr(self, f"angles_{axis}", table)
        return self

    @property
    def head_dim(self) -> int:
        return sum(self.axes_dims)

    @property
    def half_dim(self) -> int:
        return self.head_dim // 2

    def angles_for(
        self,
        pos: tuple[Tensor, Tensor, Tensor],
        scale_factor: tuple[float, float, float] = KANDINSKY_LITE_VIDEO_SCALE_FACTOR,
    ) -> Tensor:
        positions = _validate_positions(pos, max_pos=self.max_pos, name="pos")
        scale_factor = _validate_scale_factor(scale_factor)
        num_frames, height, width = (int(axis_pos.shape[0]) for axis_pos in positions)
        angles_t = self.angles_0.to(device=positions[0].device)[positions[0]] / scale_factor[0]
        angles_h = self.angles_1.to(device=positions[1].device)[positions[1]] / scale_factor[1]
        angles_w = self.angles_2.to(device=positions[2].device)[positions[2]] / scale_factor[2]
        half_t = self.axes_dims[0] // 2
        half_h = self.axes_dims[1] // 2
        half_w = self.axes_dims[2] // 2
        return torch.cat(
            [
                angles_t.view(num_frames, 1, 1, half_t).expand(num_frames, height, width, half_t),
                angles_h.view(1, height, 1, half_h).expand(num_frames, height, width, half_h),
                angles_w.view(1, 1, width, half_w).expand(num_frames, height, width, half_w),
            ],
            dim=-1,
        )

    def forward(
        self,
        pos: tuple[Tensor, Tensor, Tensor],
        scale_factor: tuple[float, float, float] = KANDINSKY_LITE_VIDEO_SCALE_FACTOR,
    ) -> Tensor:
        angles = self.angles_for(pos, scale_factor)
        rope = _rope_2x2(angles)
        # Diffusers returns [T, H, W, 1, D/2, 2, 2].
        return rope.unsqueeze(-4)


def apply_rotary(x: Tensor, rope: Tensor) -> Tensor:
    """Apply an FP32 rotary table to ``x`` and cast back to ``x.dtype``."""
    _require(isinstance(x, Tensor), f"x must be a torch.Tensor, got {type(x)!r}")
    _require(isinstance(rope, Tensor), f"rope must be a torch.Tensor, got {type(rope)!r}")
    _require(x.is_floating_point(), f"x must be floating point, got {x.dtype}")
    _require(rope.is_floating_point(), f"rope must be floating point, got {rope.dtype}")
    _require(
        rope.dim() >= 3 and x.shape[-1] // 2 == rope.shape[-3],
        f"rope half-dimension {rope.shape[-3] if rope.dim() >= 3 else None} does not match "
        f"x last dimension {x.shape[-1] if x.dim() >= 1 else None}",
    )
    x_float = x if x.dtype == torch.float32 else x.to(dtype=torch.float32)
    rope_float = rope if rope.dtype == torch.float32 else rope.to(dtype=torch.float32)
    x_pairs = x_float.reshape(*x.shape[:-1], x.shape[-1] // 2, 1, 2)
    rotated = (rope_float * x_pairs).sum(dim=-1).reshape(*x.shape)
    return rotated if rotated.dtype == x.dtype else rotated.to(dtype=x.dtype)


def apply_cross_attention_rope(
    query: Tensor,
    key: Tensor,
    *,
    query_rope: Tensor,
    key_rope: Tensor,
    enabled: bool = True,
) -> tuple[Tensor, Tensor]:
    """Rotate cross-attention Q/K with their own stream tables when ``ca_rope`` is enabled."""
    if not isinstance(enabled, bool):
        raise RoPEError(f"enabled must be a boolean, got {enabled!r}")
    if not enabled:
        return query, key
    return apply_rotary(query, query_rope), apply_rotary(key, key_rope)


@dataclass(frozen=True)
class AVTransformerRoPEPair:
    """Video and audio rotary tables for one transformer step."""

    video: Tensor
    audio: Tensor


class KandinskyAVRoPE(nn.Module):
    """Video 3-D and audio 1-D rotary tables for the Kandinsky Lite transformer."""

    def __init__(
        self,
        axes_dims: tuple[int, int, int] = KANDINSKY_LITE_AXES_DIMS,
        *,
        audio_axes_dims: tuple[int, int, int] | None = None,
        audio_freqs_scaling: float = AUDIO_FREQS_SCALING,
        video_scale_factor: tuple[float, float, float] = KANDINSKY_LITE_VIDEO_SCALE_FACTOR,
        max_pos_video: tuple[int, int, int] = DEFAULT_MAX_POS_3D,
        max_pos_audio: int = DEFAULT_MAX_POS_1D,
        max_period: float = DEFAULT_MAX_PERIOD,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        axes_dims = _validate_axes_dims(axes_dims)
        audio_axes_dims = (
            axes_dims if audio_axes_dims is None else _validate_axes_dims(audio_axes_dims)
        )
        self.audio_freqs_scaling = _require_positive_finite(
            audio_freqs_scaling, "audio_freqs_scaling"
        )
        self.video_scale_factor = _validate_scale_factor(video_scale_factor)
        self.video_rope = KandinskyRoPE3D(
            axes_dims,
            max_pos=max_pos_video,
            max_period=max_period,
            device=device,
        )
        self.audio_rope = KandinskyRoPE1D(
            sum(audio_axes_dims),
            max_pos=max_pos_audio,
            max_period=max_period,
            freqs_scaling=self.audio_freqs_scaling,
            device=device,
        )

    def video_table(
        self,
        pos: tuple[Tensor, Tensor, Tensor],
        scale_factor: tuple[float, float, float] | None = None,
    ) -> Tensor:
        table = self.video_rope(
            pos,
            self.video_scale_factor if scale_factor is None else scale_factor,
        )
        return table.flatten(0, 2)

    def audio_table(self, pos: Tensor) -> Tensor:
        return self.audio_rope(pos)

    def tables(
        self,
        video_pos: tuple[Tensor, Tensor, Tensor],
        audio_pos: Tensor,
    ) -> AVTransformerRoPEPair:
        return AVTransformerRoPEPair(
            video=self.video_table(video_pos, self.video_scale_factor),
            audio=self.audio_table(audio_pos),
        )


__all__ = [
    "DEFAULT_MAX_PERIOD",
    "DEFAULT_MAX_POS_1D",
    "DEFAULT_MAX_POS_3D",
    "KANDINSKY_LITE_AXES_DIMS",
    "KANDINSKY_LITE_VIDEO_SCALE_FACTOR",
    "AVTransformerRoPEPair",
    "KandinskyAVRoPE",
    "KandinskyRoPE1D",
    "KandinskyRoPE3D",
    "RoPEError",
    "apply_cross_attention_rope",
    "apply_rotary",
    "get_freqs",
]
