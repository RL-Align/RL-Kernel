# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 attention-residual (AttnRes) block-of-12 contract and layer schedule.

RFC #924 work item 24 (``attnres_residual``). The contract is device-neutral and pure Python;
the arithmetic is frozen by ``csrc/cuda/norm/attn_res.cu`` (``attn-res-cuda-v1``) and documented
in ``docs/contracts/attn_res.md``. The schedule helpers mirror NeMo AutoModel's
``KimiK3DecoderLayer._forward_attn_residual`` and ``_partition_attn_residual_blocks``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

__all__ = [
    "ATTN_RES_PROFILE",
    "KERNEL_MAX_BLOCK_ENTRIES",
    "AttnResContract",
    "AttnResLayerStep",
    "attn_res_layer_schedule",
    "attn_res_max_entries",
    "kimi_k31_attn_res_contract",
    "partition_attn_residual_blocks",
]

#: Numeric profile of the strict CUDA kernel.
ATTN_RES_PROFILE = "attn-res-cuda-v1"
#: Largest number of block-residual entries (excluding the prefix sum) the kernel accepts.
#: Kimi-K3.1 (93 layers, block size 12) reaches 8.
KERNEL_MAX_BLOCK_ENTRIES = 16

_IO_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_WEIGHT_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def _positive_int(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class AttnResContract:
    """Geometry and numeric profile of one AttnRes mix family (``attn-res-cuda-v1``)."""

    hidden: int
    eps: float
    block_size: int = 12
    profile: str = ATTN_RES_PROFILE

    def __post_init__(self) -> None:
        _positive_int("hidden", self.hidden)
        _positive_int("block_size", self.block_size)
        if self.hidden > (1 << 24):
            raise ValueError("hidden must be at most 2**24 (exact in FP32)")
        if (
            isinstance(self.eps, bool)
            or not isinstance(self.eps, (int, float))
            or not math.isfinite(self.eps)
            or self.eps < 0
        ):
            raise ValueError("eps must be a finite non-negative real number")
        if self.profile != ATTN_RES_PROFILE:
            raise ValueError(
                f"profile must be {ATTN_RES_PROFILE!r}; other providers are unqualified"
            )

    def validate(
        self,
        prefix_sum: torch.Tensor,
        block_residual: torch.Tensor,
        norm_weight: torch.Tensor,
        proj_weight: torch.Tensor,
    ) -> int:
        """Validate shapes/dtypes/devices and return ``k`` (the number of block entries).

        ``prefix_sum``: ``[T, hidden]``; ``block_residual``: ``[T, k, hidden]`` with
        ``1 <= k <= KERNEL_MAX_BLOCK_ENTRIES`` and the dtype of ``prefix_sum`` (BF16/FP16/FP32);
        ``norm_weight`` and ``proj_weight``: ``[hidden]``, FP32/BF16/FP16, same device. NeMo skips
        the mix when ``k == 0``; so does this contract (such a call is rejected, not an identity).
        Nothing is silently converted.
        """
        H = self.hidden
        if prefix_sum.ndim != 2 or prefix_sum.shape[1] != H:
            raise ValueError(f"prefix_sum must have shape [T, {H}]")
        if prefix_sum.dtype not in _IO_DTYPES:
            raise ValueError("prefix_sum must be FP32, BF16 or FP16")
        tokens = prefix_sum.shape[0]
        if block_residual.ndim != 3 or block_residual.shape[0] != tokens:
            raise ValueError(f"block_residual must have shape [{tokens}, k, {H}]")
        if block_residual.shape[2] != H:
            raise ValueError(f"block_residual must have shape [{tokens}, k, {H}]")
        k = block_residual.shape[1]
        if not 1 <= k <= KERNEL_MAX_BLOCK_ENTRIES:
            raise ValueError(f"block_residual needs 1 <= k <= {KERNEL_MAX_BLOCK_ENTRIES}, got {k}")
        if block_residual.dtype != prefix_sum.dtype or block_residual.device != prefix_sum.device:
            raise ValueError("block_residual must match prefix_sum in dtype and device")
        for name, w in (("norm_weight", norm_weight), ("proj_weight", proj_weight)):
            if w.shape != (H,) or w.dtype not in _WEIGHT_DTYPES or w.device != prefix_sum.device:
                raise ValueError(
                    f"{name} must be a [{H}] FP32/BF16/FP16 tensor on the input device"
                )
        return k

    def provenance(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "hidden": self.hidden,
            "eps": self.eps,
            "block_size": self.block_size,
        }


def kimi_k31_attn_res_contract(text_config: Any) -> AttnResContract:
    """Build the contract from the pinned Kimi-K3.1 text config (object or mapping).

    ``moonshotai/Kimi-K3.1-Pro@80aff651e9b2d2f5b9f70f92a0a7a77054418e16``: ``hidden_size=7168``,
    ``rms_norm_eps=1e-5``, ``attn_res_block_size=12``. A mapping with a ``text_config`` key is
    unwrapped.
    """
    if isinstance(text_config, Mapping) and "text_config" in text_config:
        text_config = text_config["text_config"]

    def get(name: str) -> Any:
        if isinstance(text_config, Mapping):
            return text_config.get(name)
        return getattr(text_config, name, None)

    for name in ("hidden_size", "rms_norm_eps", "attn_res_block_size"):
        if get(name) is None:
            raise ValueError(f"text config has no {name}; AttnRes is not enabled")
    return AttnResContract(
        hidden=get("hidden_size"),
        eps=float(get("rms_norm_eps")),
        block_size=get("attn_res_block_size"),
    )


@dataclass(frozen=True)
class AttnResLayerStep:
    """Block-entry bookkeeping of one decoder layer.

    ``entries_in`` block starts reach the layer. The attention-side mix runs over
    ``entries_in + 1`` entries (blocks + prefix sum) iff ``entries_in > 0``; if the layer pushes
    a block start (``layer_idx % block_size == 0``) the *unmixed* prefix sum becomes entry
    ``entries_in`` and the running prefix is reset, so ``entries_out = entries_in + 1``. The
    MLP-side mix always runs. ``mlp_mix_entries`` counts the stored blocks only,
    excluding the running prefix that participates in the mix.
    """

    layer_idx: int
    entries_in: int
    pushes_block: bool

    @property
    def entries_out(self) -> int:
        return self.entries_in + int(self.pushes_block)

    @property
    def attn_mix(self) -> bool:
        return self.entries_in > 0

    @property
    def mlp_mix_entries(self) -> int:
        return self.entries_out


def attn_res_layer_schedule(num_layers: int, block_size: int = 12) -> tuple[AttnResLayerStep, ...]:
    """Per-layer schedule of ``num_layers`` decoder layers starting from layer 0 / empty blocks."""
    _positive_int("num_layers", num_layers)
    _positive_int("block_size", block_size)
    steps = []
    entries = 0
    for layer_idx in range(num_layers):
        step = AttnResLayerStep(layer_idx, entries, layer_idx % block_size == 0)
        steps.append(step)
        entries = step.entries_out
    return tuple(steps)


def attn_res_max_entries(num_layers: int, block_size: int = 12) -> int:
    """Number of block starts at the end of the stack (= entries of the final output mix)."""
    return attn_res_layer_schedule(num_layers, block_size)[-1].entries_out


def partition_attn_residual_blocks(
    num_layers: int,
    block_size: int,
    num_stages: int,
    *,
    allow_output_only_stage: bool = False,
) -> list[range]:
    """Layer ranges per pipeline stage that never split an attention-residual block.

    Verbatim semantics of NeMo's ``_partition_attn_residual_blocks``; the stage handoff itself
    (item 33) is out of scope here.
    """
    if num_layers < 1:
        raise ValueError("K3 pipeline parallelism requires at least one decoder layer.")
    if block_size < 1:
        raise ValueError("K3 attention-residual block size must be positive.")
    if num_stages < 1:
        raise ValueError("K3 pipeline parallelism requires at least one stage.")
    num_blocks = math.ceil(num_layers / block_size)
    if num_stages > num_blocks:
        if allow_output_only_stage and num_stages == num_blocks + 1:
            block_ranges = partition_attn_residual_blocks(num_layers, block_size, num_blocks)
            return [*block_ranges, range(num_layers, num_layers)]
        raise ValueError(
            f"K3 has {num_blocks} attention-residual blocks, so it cannot be split into "
            f"{num_stages} pipeline stages without splitting a block."
        )
    blocks_per_stage, extra_blocks = divmod(num_blocks, num_stages)
    ranges: list[range] = []
    first_block = 0
    for stage_idx in range(num_stages):
        stage_blocks = blocks_per_stage + (stage_idx < extra_blocks)
        first_layer = first_block * block_size
        last_layer = min((first_block + stage_blocks) * block_size, num_layers)
        ranges.append(range(first_layer, last_layer))
        first_block += stage_blocks
    return ranges
