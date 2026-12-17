# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Position-independent RoPE frequency table cache shared by GPU backends."""

from __future__ import annotations

from threading import Lock

import torch
from torch import Tensor

_INV_FREQ_CACHE: dict[tuple, Tensor] = {}
_INV_FREQ_LOCK = Lock()
POSITION_DTYPES = (torch.int64, torch.int32, torch.float32)
_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)


def normalize_device(device: torch.device | str) -> torch.device:
    """Resolve ``cuda`` to an explicit device index so cache keys are stable."""

    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def _stream_key(dev: torch.device):
    """Cheap identity of the current stream for the cache key."""

    if dev.type != "cuda":
        return None
    if _RAW_STREAM is not None:
        try:
            return _RAW_STREAM(dev.index)
        except Exception:
            pass
    return torch.cuda.current_stream(dev)


def cached_inv_freq(half: int, theta: float, device: torch.device | str) -> Tensor:
    """Return the position-independent FP32 ``inv_freq`` table for (half, theta).

    Same arithmetic as the reference (``1.0 / (theta ** (arange / half))``).
    Keyed by (device, current stream, half, theta) so a table tensor built on
    one stream is never consumed on another. The dict never evicts: values stay
    alive for graph replay (same policy as the ROCm RoPE table cache).
    """

    dev = device if isinstance(device, torch.device) else normalize_device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = normalize_device(dev)
    theta_f = float(theta)
    # ``float.hex`` keeps +0.0 and -0.0 distinct, unlike float equality.
    key = (dev, _stream_key(dev), half, theta_f.hex())
    cached = _INV_FREQ_CACHE.get(key)
    if cached is not None:
        return cached
    inv_freq = 1.0 / (theta_f ** (torch.arange(0, half, dtype=torch.float32, device=dev) / half))
    with _INV_FREQ_LOCK:
        return _INV_FREQ_CACHE.setdefault(key, inv_freq)


def build_cos_sin_torch(
    positions: Tensor, inv_freq: Tensor, device: torch.device | str
) -> tuple[Tensor, Tensor]:
    """Reference FP32 cos/sin build from positions and a cached inv_freq."""

    pos = positions.to(device=device, dtype=torch.float32).reshape(-1, 1)
    freqs = pos * inv_freq
    return freqs.cos().contiguous(), freqs.sin().contiguous()


def build_cos_sin(
    positions: Tensor,
    half: int,
    theta: float,
    device: torch.device | str,
    *,
    fused_builder=None,
) -> tuple[Tensor, Tensor]:
    """Build FP32 cos/sin [S, half] tables, using the fused CUDA builder when available.

    ``fused_builder(positions, inv_freq)`` must return (cos, sin) with the same
    fp32 bits as ``build_cos_sin_torch`` (verified bitwise on GPU).
    """

    dev = device if isinstance(device, torch.device) else normalize_device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = normalize_device(dev)
    inv_freq = cached_inv_freq(half, float(theta), dev)
    if (
        fused_builder is not None
        and dev.type == "cuda"
        and torch.version.hip is None
        and positions.dtype in POSITION_DTYPES
    ):
        pos = positions if positions.device == dev else positions.to(device=dev)
        pos = pos.reshape(-1)
        if not pos.is_contiguous():
            pos = pos.contiguous()
        cos, sin = fused_builder(pos, inv_freq)
        return cos, sin
    return build_cos_sin_torch(positions, inv_freq, dev)
