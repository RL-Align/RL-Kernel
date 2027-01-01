# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Position IDs and rotary tables of FLUX.3 Image Klein (RFC #1477 row 06).

The table arithmetic follows ``rope_cos_sin`` in the trainer model of Miles 300da2ae
(radixark/miles_diffusion, ``miles/backends/fsdp_utils/models/native/flux3_image/modeling.py``,
Apache-2.0). The position IDs follow those of SGLang 9ac3a64545c4 (sgl-project/sglang,
Apache-2.0).
"""

from __future__ import annotations

import torch

AXES_DIMS = (32, 32, 32, 32)
THETA = 10000
IMAGE_ROPE_SCALE = 0.5


def _check_size(name: str, size: int) -> None:
    if type(size) is not int:
        raise TypeError(f"rope_4axis: {name} must be int, got {size!r}")
    if size < 1:
        raise ValueError(f"rope_4axis: {name} must be positive, got {size}")


def image_position_ids(
    height: int, width: int, device: torch.device | str, scale: float = IMAGE_ROPE_SCALE
) -> torch.Tensor:
    """Return FP32 ``[height * width, 4]`` position IDs of a latent grid, row by row.

    ``height`` and ``width`` count latent tokens, and ``scale`` multiplies the row and column.
    """
    _check_size("height", height)
    _check_size("width", width)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise TypeError(f"rope_4axis: scale must be int or float, got {scale!r}")
    fp32 = torch.finfo(torch.float32)
    smallest, largest = fp32.tiny, fp32.max / max(height, width)
    if not smallest <= scale <= largest:
        raise ValueError(f"rope_4axis: scale must be in [{smallest}, {largest}], got {scale}")
    rows, columns = torch.meshgrid(
        torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij"
    )
    zeros = torch.zeros_like(rows)
    ids = torch.stack((zeros, rows, columns, zeros), dim=-1).reshape(-1, 4).float()
    ids[:, 1:3] *= float(scale)
    return ids


def text_position_ids(length: int, device: torch.device | str) -> torch.Tensor:
    """Return int64 ``[length, 4]`` position IDs of text tokens, counted on the fourth axis."""
    _check_size("length", length)
    ids = torch.zeros((length, 4), dtype=torch.int64, device=device)
    ids[:, 3] = torch.arange(length, device=device)
    return ids


def rope_table(position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 ``(cos, sin)``, each ``[..., 64]``, for ``[S, 4]`` or ``[B, S, 4]`` positions.

    The IDs are finite int64 or FP32. The tables are on their device and can be saved for a
    backward, also when they are built under ``torch.inference_mode``.
    Whether the IDs are the scaled, global positions of the sample is not checked.
    Not handled: on CPU, the first multi-threaded ``cos`` or ``sin`` of a process can be inexact.
    Not handled: CPU and CUDA tables can differ in the last bit.
    Not handled: ``torch.compile(fullgraph=True)`` fails on the finite check.
    """
    shape = tuple(position_ids.shape)
    if len(shape) not in (2, 3) or shape[-1] != 4 or not position_ids.numel():
        raise ValueError(f"rope_4axis: position_ids needs shape [S, 4] or [B, S, 4], got {shape}")
    if position_ids.dtype not in (torch.int64, torch.float32):
        raise TypeError(f"rope_4axis: position_ids must be int64 or float32, {position_ids.dtype}")
    if position_ids.requires_grad:
        raise ValueError("rope_4axis: position_ids get no gradient")
    if not torch.isfinite(position_ids).all():
        raise ValueError("rope_4axis: position_ids must be finite")
    return _fp64_table(position_ids)


# Compiled code would drop inference_mode(False); torch.compile(f) removes this from f itself.
@torch.compiler.disable
def _fp64_table(position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.inference_mode(False):
        angles = []
        for axis, dim in enumerate(AXES_DIMS):
            exponent = (
                torch.arange(0, dim, 2, dtype=torch.float64, device=position_ids.device) / dim
            )
            angles.append(position_ids[..., axis, None].double() * (1.0 / THETA**exponent))
        angles = torch.cat(angles, dim=-1)
        return angles.cos().float(), angles.sin().float()
