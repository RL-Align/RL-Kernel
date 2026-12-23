# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""SANA-Video 2.5 base video layout and attention routing (RFC #1177, row 05).

Reference: NVlabs/Sana@21146e6d9b154bb9e5821d8c8f4f22afec7746d6,
diffusion/model/nets/{sana_video25,sana_video2,sana_blocks}.py.
Packing describes the layout after projection, without applying learned weights.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch

VIDEO_DEPTH = 40
VIDEO_HIDDEN_SIZE = 4096
VIDEO_IN_CHANNELS = 128
PATCH_SIZE = (1, 1, 1)
RELEASED_GRID = (16, 24, 42)
LINEAR_HEAD_DIM = 128
SOFTMAX_HEAD_DIM = 256
SOFTMAX_RATIO = 0.25
ROPE_THETA = 10000.0
ROPE_MAX_SEQ_LEN = 1024


@dataclass(frozen=True)
class VideoGridSpec:
    """A unit-patch BCTHW grid. Channels describe the tensor being rearranged."""

    batch: int
    channels: int
    frames: int
    height: int
    width: int
    patch_size: tuple[int, int, int] = PATCH_SIZE

    def __post_init__(self) -> None:
        for name, size in zip("BCTHW", self.shape, strict=True):
            if type(size) is not int or size <= 0:
                raise ValueError(f"{name} must be a positive integer, got {size!r}")
        if self.patch_size != PATCH_SIZE or any(type(p) is not int for p in self.patch_size):
            raise ValueError(f"expected unit patch_size {PATCH_SIZE}, got {self.patch_size!r}")
        if max(self.thw) > ROPE_MAX_SEQ_LEN:
            raise ValueError(f"THW {self.thw} exceeds per-axis RoPE limit {ROPE_MAX_SEQ_LEN}")

    @classmethod
    def from_shape(cls, shape: Sequence[int]) -> VideoGridSpec:
        if len(shape) != 5:
            raise ValueError(f"expected rank-5 BCTHW video, got {tuple(shape)}")
        return cls(*shape)

    @classmethod
    def released_768p_5s(cls) -> VideoGridSpec:
        return cls(1, VIDEO_IN_CHANNELS, *RELEASED_GRID)

    @property
    def thw(self) -> tuple[int, int, int]:
        return self.frames, self.height, self.width

    @property
    def shape(self) -> tuple[int, int, int, int, int]:
        return self.batch, self.channels, *self.thw

    @property
    def num_tokens(self) -> int:
        return self.frames * self.height * self.width

    def validate_tokens(self, tokens: torch.Tensor) -> None:
        expected = (self.batch, self.num_tokens, self.channels)
        if tokens.shape != expected:
            raise ValueError(
                f"expected BNC {expected} for THW {self.thw}, got {tuple(tokens.shape)}"
            )


def pack_video_tokens_thw(x: torch.Tensor, grid: VideoGridSpec) -> torch.Tensor:
    """BCTHW -> BNC with n = (t * H + h) * W + w, as in PatchEmbedMS3D."""
    if x.shape != grid.shape:
        raise ValueError(f"expected BCTHW {grid.shape}, got {tuple(x.shape)}")
    return x.flatten(2).transpose(1, 2)


def unpack_video_tokens_thw(tokens: torch.Tensor, grid: VideoGridSpec) -> torch.Tensor:
    """Restore BCTHW for unit patches, including non-contiguous BNC inputs."""
    grid.validate_tokens(tokens)
    return tokens.transpose(1, 2).reshape(grid.shape)


def build_video_positions(grid: VideoGridSpec, device: torch.device | str = "cpu") -> torch.Tensor:
    """Return [N, 3] integer video coordinates in token order, not AV timestamps."""
    axes = [torch.arange(size, device=device) for size in grid.thw]
    return torch.cartesian_prod(*axes)


@dataclass(frozen=True)
class RopeGridSpec:
    """Default WanRotaryPosEmbed axis split for the two released video heads."""

    head_dim: int

    def __post_init__(self) -> None:
        supported = (LINEAR_HEAD_DIM, SOFTMAX_HEAD_DIM)
        if type(self.head_dim) is not int or self.head_dim not in supported:
            raise ValueError(f"unsupported video RoPE head_dim: {self.head_dim!r}")

    @property
    def thw_dims(self) -> tuple[int, int, int]:
        spatial = 2 * (self.head_dim // 6)
        return self.head_dim - 2 * spatial, spatial, spatial


def build_rope_frequencies(
    grid: VideoGridSpec,
    rope_spec: RopeGridSpec,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build complex128 frequencies [1, 1, N, D/2] shared across batches and heads."""
    parts = []
    # Upstream builds the FP64 phases and complex tables on CPU before device transfer.
    for axis, (size, dim) in enumerate(zip(grid.thw, rope_spec.thw_dims, strict=True)):
        powers = torch.arange(0, dim, 2, dtype=torch.float64, device="cpu") / dim
        inv_freq = 1.0 / (ROPE_THETA**powers)
        phase = torch.outer(torch.arange(size, device="cpu"), inv_freq)
        table = torch.polar(torch.ones_like(phase), phase).to(device)
        shape = [1, 1, 1, dim // 2]
        shape[axis] = size
        parts.append(table.view(shape).expand(*grid.thw, -1))
    return torch.cat(parts, dim=-1).reshape(1, 1, grid.num_tokens, rope_spec.head_dim // 2)


@dataclass(frozen=True)
class LayerRouteEntry:
    """Choose the attention path and its matching RoPE from a single layer role."""

    layer_idx: int
    attention_type: Literal["linear", "softmax"]

    def __post_init__(self) -> None:
        if type(self.layer_idx) is not int or not 0 <= self.layer_idx < VIDEO_DEPTH:
            raise ValueError(f"invalid video layer index: {self.layer_idx!r}")
        if self.attention_type not in ("linear", "softmax"):
            raise ValueError(f"unknown attention type: {self.attention_type!r}")

    @property
    def rope_kind(self) -> Literal["rope_linear", "rope_softmax"]:
        return "rope_softmax" if self.attention_type == "softmax" else "rope_linear"

    @property
    def rope_spec(self) -> RopeGridSpec:
        dim = SOFTMAX_HEAD_DIM if self.attention_type == "softmax" else LINEAR_HEAD_DIM
        return RopeGridSpec(dim)


def get_softmax_layer_indices() -> tuple[int, ...]:
    """Zero-based anchor indices from the pinned SanaVideo2 constructor."""
    count = max(1, int(VIDEO_DEPTH * SOFTMAX_RATIO))
    step = VIDEO_DEPTH / count
    return tuple(int((i + 1) * step) - 1 for i in range(count))


def build_attention_routing_table() -> tuple[LayerRouteEntry, ...]:
    """Return one immutable entry per video block in execution order."""
    anchors = set(get_softmax_layer_indices())
    return tuple(
        LayerRouteEntry(i, "softmax" if i in anchors else "linear") for i in range(VIDEO_DEPTH)
    )
