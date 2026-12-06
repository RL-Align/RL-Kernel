# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA Qwen4 mRoPE vision position ids for a packed batch (QW4-59).

Fail-closed wrapper around ``_C.mrope_vision_positions_cuda``
(``csrc/cuda/rope/mrope_positions_cuda.cu``). On packed ``input_ids`` it
returns the same int64 ``positions`` and ``deltas`` as
``rl_engine.reference.rope.mrope_vision_positions`` and raises ``ValueError``
on the input the reference rejects.
"""

from __future__ import annotations

import torch
from torch import Tensor

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.reference.rope.mrope_positions import (
    QWEN4_IMAGE_TOKEN_ID,
    QWEN4_SPATIAL_MERGE_SIZE,
    QWEN4_VIDEO_TOKEN_ID,
    _check_index_tensor,
    _validate_token_ids,
)

# Bit i of the kernel's error word means _ERRORS[i].
_ERRORS = (
    "cu_seqlens must start at 0, end at the number of tokens and give every sequence "
    "at least one token",
    "image_grid_thw rows need t == 1 and video_grid_thw rows t >= 1, with h and w "
    "positive multiples of spatial_merge_size",
    "a pad run does not match its merged grid",
    "found more image pad runs than images",
    "found more video pad runs than video frames",
    "some image grids have no pad run in input_ids",
    "some video grids have no pad run in input_ids",
)


def _require_kernel():
    if torch.version.hip is not None or not torch.cuda.is_available():
        raise RuntimeError("mrope_vision_positions_cuda requires NVIDIA CUDA")
    if not _EXT_AVAILABLE or _C is None or not hasattr(_C, "mrope_vision_positions_cuda"):
        raise RuntimeError(
            "CUDA kernel mrope_vision_positions_cuda is not compiled into rl_engine._C. "
            "Rebuild the extension with pip install --no-build-isolation -e .."
        )
    return _C.mrope_vision_positions_cuda


def _device_grid(name: str, grid: Tensor | None, device: torch.device) -> Tensor:
    if grid is None:
        return torch.empty((0, 3), dtype=torch.long, device=device)
    _check_index_tensor(name, grid, (2,))
    if grid.shape[1] != 3:
        raise ValueError(f"{name} must have shape [N, 3], got {tuple(grid.shape)}")
    return grid.to(device=device, dtype=torch.long).contiguous()


def mrope_vision_positions_cuda(
    input_ids: Tensor,
    image_grid_thw: Tensor | None = None,
    video_grid_thw: Tensor | None = None,
    *,
    cu_seqlens: Tensor | None = None,
    image_token_id: int = QWEN4_IMAGE_TOKEN_ID,
    video_token_id: int = QWEN4_VIDEO_TOKEN_ID,
    spatial_merge_size: int = QWEN4_SPATIAL_MERGE_SIZE,
) -> tuple[Tensor, Tensor]:
    """Return Qwen4 mRoPE ``(positions, deltas)`` of packed ``input_ids`` on CUDA.

    ``input_ids`` is a CUDA ``[T]`` tensor, one sequence or several split by
    ``cu_seqlens`` ``[B + 1]``. ``positions`` is int64 ``[3, T]`` and
    ``deltas`` int64 ``[B]``, as in the reference. Checking the kernel's error
    word synchronizes the stream once.
    """
    kernel = _require_kernel()
    _check_index_tensor("input_ids", input_ids, (1,))
    if not input_ids.is_cuda:
        raise ValueError(f"input_ids must be a CUDA tensor, got device {input_ids.device}")
    _validate_token_ids(image_token_id, video_token_id, spatial_merge_size)
    device = input_ids.device
    if cu_seqlens is None:
        cu_seqlens = torch.tensor([0, input_ids.shape[0]], dtype=torch.long, device=device)
    _check_index_tensor("cu_seqlens", cu_seqlens, (1,))
    if cu_seqlens.shape[0] < 2:
        raise ValueError(f"cu_seqlens must hold at least one sequence, got {cu_seqlens.tolist()}")

    positions, deltas, error = kernel(
        input_ids.to(dtype=torch.long).contiguous(),
        cu_seqlens.to(device=device, dtype=torch.long).contiguous(),
        _device_grid("image_grid_thw", image_grid_thw, device),
        _device_grid("video_grid_thw", video_grid_thw, device),
        image_token_id,
        video_token_id,
        spatial_merge_size,
    )
    bits = int(error.item())
    if bits:
        raise ValueError("; ".join(msg for i, msg in enumerate(_ERRORS) if bits >> i & 1))
    return positions, deltas


__all__ = ["mrope_vision_positions_cuda"]
