# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Public operators for frozen Kimi K3.1 MXFP4 routed-expert weights."""

from __future__ import annotations

import torch

from rl_engine.backends.cuda.moe import mxfp4_weight_dequant as cuda
from rl_engine.contracts.operators.mxfp4_weight import (
    K31MXFP4WeightContract,
    MXFP4ContractError,
    ValidatedE8M0Scale,
    ValidatedFiniteScale,
    ValidatedK31MXFP4Weight,
    validate_e8m0_scale,
    validate_finite_scale,
    validate_k31_mxfp4_weight_pair,
)
from rl_engine.moe.mx_format import MXTensor
from rl_engine.reference.moe.mxfp4_weight_dequant import _checkpoint_or_fixture

__all__ = [
    "K31MXFP4WeightContract",
    "MXFP4ContractError",
    "ValidatedE8M0Scale",
    "ValidatedFiniteScale",
    "ValidatedK31MXFP4Weight",
    "mxfp4_apply_epilogue",
    "mxfp4_dequant_provenance",
    "mxfp4_dequant_weight",
    "stack_k31_expert_mxfp4_weights",
    "validate_e8m0_scale",
    "validate_finite_scale",
    "validate_k31_mxfp4_weight_pair",
]


def mxfp4_dequant_weight(
    packed: torch.Tensor | ValidatedK31MXFP4Weight,
    scales: torch.Tensor | None = None,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize on Hopper. Validate once at load time and reuse the owned handle.

    Raw tensors are for one-off calls. Checking their E8M0 codes synchronizes
    the CUDA stream on each call. Only validated handles support graph replay.
    """
    return cuda.dequant_weight(packed, scales, dtype)


def mxfp4_apply_epilogue(
    acc: torch.Tensor,
    row_scale: torch.Tensor | ValidatedE8M0Scale | None = None,
    col_scale: torch.Tensor | ValidatedE8M0Scale | None = None,
    delta: torch.Tensor | None = None,
    lora_scale: float = 1.0,
    out_scale_vec: torch.Tensor | ValidatedFiniteScale | None = None,
    out_scale: float = 1.0,
    requant: bool = False,
    out_nonfinite_flag: torch.Tensor | None = None,
    allow_dynamic_routing_in_graph: bool = False,
) -> torch.Tensor | MXTensor:
    """Apply the staged FP32 epilogue and optionally requantize BF16 to MXFP8.

    Row and column scales apply only to an accumulator with one scale per
    output row and column, e.g. a single K=32 block. Apply varying block
    scales inside the GEMM reduction and omit both arguments afterwards.
    Reuse validated static vectors to avoid eager device-to-host checks.
    Retain static handles for the graph lifetime. For dynamic routing, zero the
    flag before the replay window and check it after synchronization before
    consuming results. Replays can set the flag and preserve an earlier fault.
    """
    return cuda.apply_epilogue(
        acc,
        row_scale,
        col_scale,
        delta,
        lora_scale,
        out_scale_vec,
        out_scale,
        requant,
        out_nonfinite_flag,
        allow_dynamic_routing_in_graph,
    )


def stack_k31_expert_mxfp4_weights(
    source: object,
    *,
    projection: str = "w13",
    contract: K31MXFP4WeightContract | None = None,
    layer: int | None = None,
) -> ValidatedK31MXFP4Weight:
    """Load packed checkpoint experts or an Item 07 fixture into an owned handle."""
    weight = _checkpoint_or_fixture(source, projection, contract or K31MXFP4WeightContract(), layer)
    return validate_k31_mxfp4_weight_pair(weight.codes, weight.scales)


def mxfp4_dequant_provenance() -> dict[str, str]:
    return cuda.provenance()
