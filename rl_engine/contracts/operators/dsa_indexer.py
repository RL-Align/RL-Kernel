# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1-Pro DSA indexer geometry, precision profiles and row ranges."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

BF16_PROFILE = "dsa-indexer-bf16-v1"
FP8_CACHE_PROFILE = "dsa-indexer-fp8-cache-v1"
NUM_HEADS = 32
HEAD_DIM = 128
PAGE_SIZE = 64
_MAX_WIDTH = torch.iinfo(torch.int32).max

_DSA_FIELDS = {
    "index_num_heads": NUM_HEADS,
    "index_head_dim": HEAD_DIM,
    "index_rope_dim": 0,
    "index_k_norm_type": "layernorm",
    "index_topk": 2048,
    "index_topk_freq": 1,
    "index_skip_topk_offset": 1,
}
_TEXT_FIELDS = {"q_lora_rank": 1536, "hidden_size": 7168}
_MISSING = object()


def _get(config: object, name: str, default: object = _MISSING) -> Any:
    value = (
        config.get(name, default) if isinstance(config, Mapping) else getattr(config, name, default)
    )
    if value is _MISSING:
        raise ValueError(f"Kimi-K3.1 indexer config requires {name}")
    return value


@dataclass(frozen=True)
class DSAIndexerContract:
    """Frozen NoPE indexer for the pinned Kimi-K3.1-Pro checkpoint geometry."""

    profile: str = BF16_PROFILE
    scale_fmt: str | None = None
    index_num_heads: int = NUM_HEADS
    index_head_dim: int = HEAD_DIM
    index_rope_dim: int = 0
    index_k_norm_type: str = "layernorm"
    index_topk: int = 2048
    index_topk_freq: int = 1
    index_skip_topk_offset: int = 1
    q_lora_rank: int = 1536
    hidden_size: int = 7168
    selector: str = "stable_topk"

    def __post_init__(self) -> None:
        for name, expected in {**_DSA_FIELDS, **_TEXT_FIELDS}.items():
            value = getattr(self, name)
            if type(value) is not type(expected) or value != expected:
                raise ValueError(f"{name} must be {expected!r} for Kimi-K3.1, got {value!r}")
        if self.profile not in (BF16_PROFILE, FP8_CACHE_PROFILE):
            raise ValueError(f"unsupported DSA indexer profile {self.profile!r}")
        if self.selector not in ("stable_topk", "item16"):
            raise ValueError("selector must be stable_topk or item16")
        if self.scale_fmt is not None:
            raise ValueError("DSA indexer scale_fmt must be None (SM90 linear FP32 scales)")

    @classmethod
    def kimi_k31(
        cls,
        *,
        profile: str = BF16_PROFILE,
        scale_fmt: str | None = None,
        selector: str = "stable_topk",
    ) -> DSAIndexerContract:
        """Build from the pinned release values without a model-package dependency."""
        return cls(profile=profile, scale_fmt=scale_fmt, selector=selector)

    @classmethod
    def from_text_config(
        cls,
        text_config: object,
        *,
        profile: str = BF16_PROFILE,
        scale_fmt: str | None = None,
        selector: str = "stable_topk",
    ) -> DSAIndexerContract:
        """Accept nested text config or a flat DSA/architecture config."""
        dsa = _get(text_config, "dsa_config", text_config)
        if scale_fmt is None:
            scale_fmt = _get(dsa, "scale_fmt", _get(text_config, "scale_fmt", None))
        return cls(
            profile=profile,
            scale_fmt=scale_fmt,
            selector=selector,
            **{name: _get(dsa, name) for name in _DSA_FIELDS},
            **{name: _get(text_config, name, default) for name, default in _TEXT_FIELDS.items()},
        )

    @classmethod
    def from_config(
        cls,
        cfg: object,
        *,
        profile: str = BF16_PROFILE,
        scale_fmt: str | None = None,
        selector: str = "stable_topk",
    ) -> DSAIndexerContract:
        """Accept a release mapping or a duck-typed full, text, or DSA config."""
        if scale_fmt is None:
            scale_fmt = _get(cfg, "scale_fmt", None)
        return cls.from_text_config(
            _get(cfg, "text_config", cfg), profile=profile, scale_fmt=scale_fmt, selector=selector
        )

    @property
    def qk_dtype(self) -> torch.dtype:
        return torch.float8_e4m3fn if self.profile == FP8_CACHE_PROFILE else torch.bfloat16


def validate_row_ranges(
    row_starts: Tensor,
    row_ends: Tensor,
    *,
    rows: int,
    width: int,
    device: torch.device,
    check: bool = True,
) -> tuple[Tensor, Tensor]:
    """Validate the exact half-open ranges and normalize to the selector's int32 ABI."""
    if type(check) is not bool:
        raise TypeError("check must be a bool")
    if not 0 <= width <= _MAX_WIDTH:
        raise ValueError("score width must fit in nonnegative int32")
    for name, tensor in (("row_starts", row_starts), ("row_ends", row_ends)):
        if tensor.shape != (rows,) or tensor.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"{name} must be int32 or int64 [{rows}]")
        if tensor.device != device:
            raise ValueError(f"{name} must be on {device}")
        if not check and (tensor.dtype != torch.int32 or not tensor.is_contiguous()):
            raise ValueError(f"check=False requires contiguous int32 {name}")
    if not check:
        return row_starts, row_ends
    if bool(((row_starts < 0) | (row_ends < row_starts) | (row_ends > width)).any()):
        raise ValueError(f"row ranges must satisfy 0 <= start <= end <= {width}")
    return row_starts.to(torch.int32).contiguous(), row_ends.to(torch.int32).contiguous()


def packed_causal_ranges(
    cu_seqlens: Tensor, *, rows: int, width: int, device: torch.device, query_start: int = 0
) -> tuple[Tensor, Tensor]:
    """Map packed query positions to their document start and causal end."""
    if (
        cu_seqlens.ndim != 1
        or cu_seqlens.numel() == 0
        or cu_seqlens.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("cu_seqlens must be a nonempty int32 or int64 vector")
    boundaries = cu_seqlens.cpu()
    if (
        not 0 <= width <= _MAX_WIDTH
        or boundaries[0].item() != 0
        or boundaries[-1].item() != width
        or bool((boundaries[1:] < boundaries[:-1]).any())
    ):
        raise ValueError("cu_seqlens must be nondecreasing and span all packed keys [0, W]")
    if type(query_start) is not int or not 0 <= query_start <= query_start + rows <= width:
        raise ValueError("packed query slice must lie within [0, W]")
    positions = torch.arange(
        query_start, query_start + rows, dtype=boundaries.dtype, device=boundaries.device
    )
    sequence = torch.bucketize(positions, boundaries[1:].contiguous(), right=True)
    return (
        boundaries[sequence].to(device=device, dtype=torch.int32),
        (positions + 1).to(device=device, dtype=torch.int32),
    )


def validate_fp8_cache(buf: Tensor, page_size: int) -> None:
    """Validate the page-level SoA layout and FP32 scale alignment."""
    if type(page_size) is not int or not 0 < page_size <= _MAX_WIDTH // (HEAD_DIM + 4):
        raise ValueError("invalid DSA index cache page_size")
    page_bytes = page_size * (HEAD_DIM + 4)
    if buf.ndim != 2 or buf.dtype != torch.uint8 or buf.size(1) != page_bytes:
        raise ValueError(f"FP8 index cache must be uint8 [num_pages, {page_bytes}]")
    if buf.data_ptr() % 4:
        raise ValueError("FP8 index cache base pointer must be 4-byte aligned")
    if buf.stride(1) != 1 or buf.stride(0) < page_bytes or buf.stride(0) % 4:
        raise ValueError("FP8 index cache requires unit byte stride and 4-byte aligned page stride")
