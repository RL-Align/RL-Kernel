# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""SM90 dispatch for the Kimi K3.1 packed weight and epilogue contract."""

from __future__ import annotations

from types import ModuleType

import torch

from rl_engine.backends.extension import _C
from rl_engine.contracts.operators.mxfp4_weight import (
    MXFP4ContractError,
    ValidatedE8M0Scale,
    ValidatedFiniteScale,
    ValidatedK31MXFP4Weight,
    _check_e8m0_values,
    _check_weight_metadata,
    _prepare_epilogue,
)
from rl_engine.moe.mx_format import MXTensor


def _require_sm90(device: torch.device) -> ModuleType:
    if device.type != "cuda" or torch.version.hip is not None:
        raise MXFP4ContractError("K31 MXFP4 operators require NVIDIA CUDA Hopper SM90")
    if torch.cuda.get_device_capability(device) != (9, 0):
        raise MXFP4ContractError("K31 MXFP4 operators require NVIDIA CUDA Hopper SM90")
    required = ("k31_mxfp4_dequant_bf16", "k31_mxfp4_dequant_fp32", "k31_mxfp4_epilogue")
    missing = [name for name in required if not callable(getattr(_C, name, None))]
    if missing:
        raise RuntimeError(f"Rebuild rl_engine._C with the K31 MXFP4 operators, missing {missing}")
    return _C


def _is_capturing(device: torch.device) -> bool:
    with torch.cuda.device(device):
        return torch.cuda.is_current_stream_capturing()


def dequant_weight(
    packed: torch.Tensor | ValidatedK31MXFP4Weight, scales: torch.Tensor | None, dtype: torch.dtype
) -> torch.Tensor:
    if dtype not in (torch.bfloat16, torch.float32):
        raise MXFP4ContractError("dequant dtype must be BF16 or FP32")
    if isinstance(packed, ValidatedK31MXFP4Weight):
        if scales is not None:
            raise MXFP4ContractError("scales must be omitted when using a validated weight")
        ext = _require_sm90(packed.device)
        codes, scales = packed._packed, packed._scales
    else:
        if scales is None:
            raise MXFP4ContractError("raw packed weights require E8M0 scales")
        _check_weight_metadata(packed, scales)
        ext = _require_sm90(packed.device)
        if _is_capturing(packed.device):
            raise MXFP4ContractError("CUDA Graph capture requires a validated MXFP4 weight")
        codes, scales = packed.resolve_neg().contiguous(), scales.resolve_neg().contiguous()
        _check_e8m0_values(scales)
    kernel = ext.k31_mxfp4_dequant_bf16 if dtype == torch.bfloat16 else ext.k31_mxfp4_dequant_fp32
    return kernel(codes, scales)


def apply_epilogue(
    acc: torch.Tensor,
    row_scale: torch.Tensor | ValidatedE8M0Scale | None,
    col_scale: torch.Tensor | ValidatedE8M0Scale | None,
    delta: torch.Tensor | None,
    lora_scale: float,
    out_scale_vec: torch.Tensor | ValidatedFiniteScale | None,
    out_scale: float,
    requant: bool,
    out_nonfinite_flag: torch.Tensor | None,
    allow_dynamic_routing_in_graph: bool,
) -> torch.Tensor | MXTensor:
    if not isinstance(acc, torch.Tensor):
        raise MXFP4ContractError("acc must be a tensor")
    ext = _require_sm90(acc.device)
    capturing = _is_capturing(acc.device)
    if capturing and (
        requant
        or isinstance(row_scale, torch.Tensor)
        or isinstance(col_scale, torch.Tensor)
        or (isinstance(out_scale_vec, torch.Tensor) and not allow_dynamic_routing_in_graph)
    ):
        raise MXFP4ContractError("CUDA Graph capture requires validated scales or dynamic routing")
    rows, cols, routing, lora32, out32 = _prepare_epilogue(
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
        capturing=capturing,
    )
    result = ext.k31_mxfp4_epilogue(
        acc.resolve_neg().contiguous(),
        rows,
        cols,
        delta.resolve_neg().contiguous() if delta is not None else None,
        lora32,
        routing,
        out32,
        requant,
        out_nonfinite_flag,
    )
    if isinstance(result, torch.Tensor):
        return result
    codes, scales = result
    return MXTensor(codes, scales, "e4m3", tuple(acc.shape))


def provenance() -> dict[str, str]:
    return {
        "platform": "cuda",
        "architecture": "sm90",
        "dequant_profile": "k31-mxfp4-dequant-v1",
        "epilogue_profile": "k31-mxfp4-epilogue-v1",
        "dequant_kernel": "k31-mxfp4-dequant-cuda-v1",
        "epilogue_kernel": "k31-mxfp4-epilogue-cuda-v1",
    }
