# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen-Image 2.1 three-axis RoPE positions and CPU-built tables (RFC #1475 row 06).

Positions follow ``QwenImage21Rope.forward`` in Diffusers ``423ab90580b2``:
text advances the shared position on all three axes, each image block uses
the current position on the frame axis and Diffusers' height/width grid
(zero-centred for even sizes, with the extra coordinate on the negative side
for odd sizes), and the text after an image block continues after
``max(height, width)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch

from rl_engine.ops.rope.multi_axis_rope import (
    build_multi_axis_cos_sin,
    multi_axis_rope,
    multi_axis_rope_readback,
)

AXES_DIMS = (16, 56, 56)
THETA = 10000
MIN_POSITION = -1024
MAX_POSITION = 8191
HEAD_WIDTH = 128
UPSTREAM_REVISION = "423ab90580b2"
OPERATOR_TABLE = "rope_table"
OPERATOR_ROPE = "rope"
TABLE_KERNEL_ID = "rl_engine.ops.rope.multi_axis_rope.build_multi_axis_cos_sin"

Segment = tuple[str, int] | tuple[str, int, int]


def rope_positions(segments: Sequence[Segment]) -> torch.Tensor:
    """Return CPU int64 ``[S, 3]`` positions for one text/image sequence.

    A segment is ``("text", length)`` or ``("image", height, width)``. Image
    dimensions are the packed latent token grid without padding slots.
    """
    if isinstance(segments, (str, bytes)) or not isinstance(segments, Sequence):
        raise TypeError("segments must be a sequence of ('text', n) or ('image', h, w)")
    frame: list[int] = []
    height: list[int] = []
    width: list[int] = []
    position = 0
    for segment in segments:
        if not isinstance(segment, (tuple, list)) or not segment:
            raise ValueError(f"invalid RoPE segment: {segment!r}")
        kind = segment[0]
        if kind == "text":
            if len(segment) != 2:
                raise ValueError(f"text segment must be ('text', length), got {segment!r}")
            length = segment[1]
            if isinstance(length, bool) or not isinstance(length, int) or length < 0:
                raise ValueError(f"text length must be a nonnegative integer, got {length!r}")
            frame.extend(range(position, position + length))
            height.extend(range(position, position + length))
            width.extend(range(position, position + length))
            position += length
        elif kind == "image":
            if len(segment) != 3:
                raise ValueError(f"image segment must be ('image', height, width), got {segment!r}")
            h, w = segment[1], segment[2]
            if (
                isinstance(h, bool)
                or isinstance(w, bool)
                or not isinstance(h, int)
                or not isinstance(w, int)
                or h < 1
                or w < 1
            ):
                raise ValueError(
                    f"image height and width must be positive integers, got {segment!r}"
                )
            # Exact QwenImage21Rope.forward formula: odd sizes keep the extra
            # coordinate on the negative side (n=1 -> [-1], n=3 -> [-2, -1, 0]).
            h_coords = range(-(h - h // 2), h // 2)
            w_coords = range(-(w - w // 2), w // 2)
            for hh in h_coords:
                for ww in w_coords:
                    frame.append(position)
                    height.append(hh)
                    width.append(ww)
            position += max(h, w)
        else:
            raise ValueError(f"unknown RoPE segment kind: {kind!r}")
    if not frame:
        return torch.empty((0, 3), dtype=torch.int64, device="cpu")
    return torch.stack(
        (
            torch.tensor(frame, dtype=torch.int64, device="cpu"),
            torch.tensor(height, dtype=torch.int64, device="cpu"),
            torch.tensor(width, dtype=torch.int64, device="cpu"),
        ),
        dim=-1,
    )


def rope_positions_batch(
    segments_batch: Sequence[Sequence[Segment]],
    *,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return CPU int64 ``[B, S, 3]`` positions for per-sample segment lists.

    ``attention_mask`` is optional bool/integer ``[B, S]`` with True/1 marking
    real tokens and False/0 marking padding. Padded slots receive the neutral
    position ``(0, 0, 0)`` and never advance text or image positions. Without
    a mask, every sample must produce the same sequence length.
    """
    if isinstance(segments_batch, (str, bytes)) or not isinstance(segments_batch, Sequence):
        raise TypeError("segments_batch must be a sequence of segment sequences")
    batch = len(segments_batch)
    mask: torch.Tensor | None = None
    if attention_mask is not None:
        if not isinstance(attention_mask, torch.Tensor):
            raise TypeError("attention_mask must be a torch.Tensor")
        if attention_mask.ndim != 2:
            raise ValueError(f"attention_mask must be [B, S], got {tuple(attention_mask.shape)}")
        if attention_mask.shape[0] != batch:
            raise ValueError(
                f"attention_mask batch {attention_mask.shape[0]} != segments batch {batch}"
            )
        if attention_mask.dtype not in (
            torch.bool,
            torch.int8,
            torch.int32,
            torch.int64,
            torch.uint8,
        ):
            raise TypeError(f"attention_mask must be bool or integer, got {attention_mask.dtype}")
        mask = attention_mask.detach().to(device="cpu")
        if mask.dtype != torch.bool:
            if bool(((mask != 0) & (mask != 1)).any()):
                raise ValueError("attention_mask values must be 0/1 or bool")
            mask = mask.bool()

    per_sample = [rope_positions(sample) for sample in segments_batch]
    if mask is None:
        if not per_sample:
            return torch.empty((0, 0, 3), dtype=torch.int64, device="cpu")
        lengths = {int(pos.shape[0]) for pos in per_sample}
        if len(lengths) != 1:
            raise ValueError("samples have different valid lengths; pass attention_mask to pad")
        seq = lengths.pop()
        if seq == 0:
            return torch.empty((batch, 0, 3), dtype=torch.int64, device="cpu")
        return torch.stack(per_sample, dim=0).to(device="cpu", dtype=torch.int64)

    seq = int(mask.shape[1])
    output = torch.zeros((batch, seq, 3), dtype=torch.int64, device="cpu")
    for index, positions in enumerate(per_sample):
        valid = mask[index]
        valid_count = int(valid.sum())
        if valid_count != int(positions.shape[0]):
            raise ValueError(
                f"sample {index} has {positions.shape[0]} valid positions, "
                f"but attention_mask marks {valid_count} valid tokens"
            )
        if positions.shape[0] > seq:
            raise ValueError(
                f"sample {index} has {positions.shape[0]} tokens, longer than attention_mask {seq}"
            )
        if positions.shape[0]:
            output[index, valid] = positions
    return output


@dataclass(frozen=True)
class Rope3AxisTable:
    """CPU-built FP32 cos/sin table and positions prepared once for reuse."""

    cos: torch.Tensor
    sin: torch.Tensor
    positions: torch.Tensor
    requested_architecture: str = "cpu"
    _device_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = field(
        default_factory=dict, repr=False, compare=False, hash=False
    )

    def tensors_for_device(self, device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cached cos/sin tensors on ``device`` without changing the CPU source."""
        target = torch.device(device)
        if self.cos.device == target and self.sin.device == target:
            return self.cos, self.sin
        key = str(target)
        cached = self._device_cache.get(key)
        if cached is None:
            cached = (self.cos.to(target), self.sin.to(target))
            self._device_cache[key] = cached
        return cached

    def trace(self) -> dict:
        return rope_table_readback(
            self.positions,
            self.cos,
            self.sin,
            requested_device=self.requested_architecture,
        )

    def readback(self) -> dict:
        return self.trace()


def rope_table_readback(
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    requested_device: torch.device | str = "cpu",
) -> dict:
    """Stable row-03 readback for the CPU table construction."""
    if cos.shape != sin.shape:
        raise ValueError("cos and sin table shapes must match")
    if cos.device != sin.device:
        raise ValueError("cos and sin table devices must match")
    if positions.ndim not in (2, 3) or positions.shape[-1] != len(AXES_DIMS):
        raise ValueError(
            f"positions must be [S, {len(AXES_DIMS)}] or [B, S, {len(AXES_DIMS)}], "
            f"got {tuple(positions.shape)}"
        )
    if cos.ndim not in (2, 3) or cos.shape[-1] != HEAD_WIDTH // 2:
        raise ValueError(
            f"cos/sin table must be [S, {HEAD_WIDTH // 2}] or "
            f"[B, S, {HEAD_WIDTH // 2}], got {tuple(cos.shape)}"
        )
    if cos.shape[:-1] != positions.shape[:-1]:
        raise ValueError(
            f"cos/sin leading shape {tuple(cos.shape[:-1])} does not match "
            f"positions leading shape {tuple(positions.shape[:-1])}"
        )
    actual_architecture = cos.device.type
    actual_dtype = str(cos.dtype).replace("torch.", "")
    requested_architecture = torch.device(requested_device).type
    fallback_reason = None
    if requested_architecture != "cpu":
        fallback_reason = f"requested rope_table device {requested_architecture!r} is not cpu"
    elif actual_architecture != "cpu":
        fallback_reason = f"rope_table must reside on cpu, got {actual_architecture}"
    elif actual_dtype != "float32":
        fallback_reason = f"rope_table must be float32, got {actual_dtype}"
    fallback = fallback_reason is not None
    return {
        "operator": OPERATOR_TABLE,
        "kernel": TABLE_KERNEL_ID,
        "kernel_id": TABLE_KERNEL_ID,
        "dtype": actual_dtype,
        "working_dtype": actual_dtype,
        "shape": (2 * int(cos.shape[-1]),),
        "table_shape": tuple(int(dim) for dim in cos.shape),
        "positions_shape": tuple(int(dim) for dim in positions.shape),
        "architecture": actual_architecture,
        "requested_architecture": requested_architecture,
        "actual_architecture": actual_architecture,
        "topology": (f"axes={AXES_DIMS},theta={THETA}," f"range=[{MIN_POSITION},{MAX_POSITION}]"),
        "compiled": False,
        "prefix_cache": False,
        "fallback": fallback,
        "fallback_reason": fallback_reason,
        "table_revision": UPSTREAM_REVISION,
    }


def build_rope_table(
    positions: torch.Tensor,
    *,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the CPU FP32 cos/sin table for Qwen-Image 2.1 positions."""
    return build_multi_axis_cos_sin(
        positions,
        axes_dims=AXES_DIMS,
        theta=THETA,
        min_position=MIN_POSITION,
        max_position=MAX_POSITION,
        device=device,
    )


def prepare_rope_table(
    segments: Sequence[Segment],
    *,
    device: torch.device | str | None = None,
) -> Rope3AxisTable:
    """Build a fixed table once for one sequence; reuse it across Q/K and layers."""
    positions = rope_positions(segments)
    cos, sin = build_rope_table(positions, device=device)
    requested_architecture = "cpu" if device is None else torch.device(device).type
    return Rope3AxisTable(
        cos=cos,
        sin=sin,
        positions=positions,
        requested_architecture=requested_architecture,
    )


def prepare_rope_table_batch(
    segments_batch: Sequence[Sequence[Segment]],
    *,
    attention_mask: torch.Tensor | None = None,
    device: torch.device | str | None = None,
) -> Rope3AxisTable:
    """Build per-sample tables once for a padded or shared-length batch."""
    positions = rope_positions_batch(segments_batch, attention_mask=attention_mask)
    cos, sin = build_rope_table(positions, device=device)
    requested_architecture = "cpu" if device is None else torch.device(device).type
    return Rope3AxisTable(
        cos=cos,
        sin=sin,
        positions=positions,
        requested_architecture=requested_architecture,
    )


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor | Rope3AxisTable,
    sin: torch.Tensor | None = None,
    *,
    backend: str = "auto",
) -> torch.Tensor:
    """Rotate already-normalized Q or K ``[B, S, H, 128]`` tensors."""
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    if x.ndim != 4:
        raise ValueError(f"x must be [B, S, H, {HEAD_WIDTH}], got {tuple(x.shape)}")
    if x.shape[-1] != HEAD_WIDTH:
        raise ValueError(f"x head width must be {HEAD_WIDTH}, got {x.shape[-1]}")
    if isinstance(cos, Rope3AxisTable):
        if sin is not None:
            raise TypeError("apply_rope takes either a Rope3AxisTable or cos/sin, not both")
        cos_tensor, sin_tensor = cos.tensors_for_device(x.device)
    else:
        if sin is None:
            raise TypeError("apply_rope requires sin when cos is a tensor")
        cos_tensor, sin_tensor = cos, sin
    if not isinstance(cos_tensor, torch.Tensor) or not isinstance(sin_tensor, torch.Tensor):
        raise TypeError("cos and sin must be torch.Tensor values")
    if sin_tensor.shape != cos_tensor.shape:
        raise ValueError(
            f"cos/sin table shapes must match, got {tuple(cos_tensor.shape)} and "
            f"{tuple(sin_tensor.shape)}"
        )
    if sin_tensor.dtype != cos_tensor.dtype or sin_tensor.device != cos_tensor.device:
        raise ValueError("cos and sin must share dtype and device")
    if cos_tensor.ndim not in (2, 3) or cos_tensor.shape[-1] != HEAD_WIDTH // 2:
        raise ValueError(
            f"cos/sin table must be [S, {HEAD_WIDTH // 2}] or "
            f"[B, S, {HEAD_WIDTH // 2}], got {tuple(cos_tensor.shape)}"
        )
    if cos_tensor.shape[-2] != x.shape[1]:
        raise ValueError(
            f"table sequence length {cos_tensor.shape[-2]} != x sequence length {x.shape[1]}"
        )
    if cos_tensor.ndim == 3 and cos_tensor.shape[0] != x.shape[0]:
        raise ValueError(f"table batch size {cos_tensor.shape[0]} != x batch size {x.shape[0]}")
    return multi_axis_rope(x, cos_tensor, sin_tensor, backend=backend)


def rope_3axis(
    x: torch.Tensor,
    table: Rope3AxisTable,
    *,
    backend: str = "auto",
) -> torch.Tensor:
    """Apply a prepared fixed table to ``x`` [B, S, H, 128]."""
    if x.ndim != 4:
        raise ValueError(f"x must be [B, S, H, 128], got {tuple(x.shape)}")
    if not isinstance(table, Rope3AxisTable):
        raise TypeError(
            "rope_3axis expects a prepared Rope3AxisTable; call prepare_rope_table once "
            "and reuse the table instead of rebuilding per call"
        )
    return apply_rope(x, table, backend=backend)


def rope_readback(
    x: torch.Tensor,
    *,
    backend: str = "auto",
    requested_backend: str | None = None,
) -> dict:
    """Stable row-03 readback for one rope application."""
    return multi_axis_rope_readback(
        x,
        backend=backend,
        requested_backend=requested_backend,
        table_revision=UPSTREAM_REVISION,
    )


__all__ = [
    "AXES_DIMS",
    "HEAD_WIDTH",
    "MAX_POSITION",
    "MIN_POSITION",
    "OPERATOR_ROPE",
    "OPERATOR_TABLE",
    "Rope3AxisTable",
    "THETA",
    "UPSTREAM_REVISION",
    "apply_rope",
    "build_rope_table",
    "prepare_rope_table",
    "prepare_rope_table_batch",
    "rope_3axis",
    "rope_positions",
    "rope_positions_batch",
    "rope_readback",
    "rope_table_readback",
]
