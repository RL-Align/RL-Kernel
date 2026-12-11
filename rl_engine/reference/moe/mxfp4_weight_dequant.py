# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Reference arithmetic and packed checkpoint adapters for Kimi K3.1 MXFP4."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from rl_engine.contracts.operators.mxfp4_weight import (
    K31MXFP4WeightContract,
    MXFP4ContractError,
    ValidatedE8M0Scale,
    ValidatedFiniteScale,
    _check_e8m0_values,
    _check_weight_metadata,
    _field,
    _prepare_epilogue,
)
from rl_engine.moe.mx_format import (
    E8M0_BIAS,
    MX_BLOCK,
    NIBBLE_PACKING,
    MXTensor,
    mx_dequantize,
    mx_quantize,
    pack_nibbles,
    unpack_nibbles,
)


def _mx_weight(packed: torch.Tensor, scales: torch.Tensor) -> MXTensor:
    _check_weight_metadata(packed, scales)
    return MXTensor(packed, scales, "e2m1", (*packed.shape[:-1], packed.shape[-1] * 2))


def mxfp4_dequant_fp32(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    return mx_dequantize(_mx_weight(packed, scales))


def mxfp4_dequant_bf16(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    return mxfp4_dequant_fp32(packed, scales).to(torch.bfloat16)


def _epilogue(
    acc: torch.Tensor,
    row_scale: torch.Tensor | ValidatedE8M0Scale | None,
    col_scale: torch.Tensor | ValidatedE8M0Scale | None,
    delta: torch.Tensor | None,
    lora_scale: float,
    out_scale_vec: torch.Tensor | ValidatedFiniteScale | None,
    out_scale: float,
    dtype: torch.dtype,
    *,
    requant: bool = False,
) -> torch.Tensor:
    rows, cols, routing, lora32, out32 = _prepare_epilogue(
        acc, row_scale, col_scale, delta, lora_scale, out_scale_vec, out_scale, requant
    )
    y = acc.to(dtype)
    if rows is not None:
        scale = torch.ldexp(torch.ones_like(rows, dtype=dtype), rows.int() - E8M0_BIAS)
        y = y * scale[:, None]
    if cols is not None:
        scale = torch.ldexp(torch.ones_like(cols, dtype=dtype), cols.int() - E8M0_BIAS)
        y = y * scale[None, :]
    if delta is not None:
        scaled_delta = delta.to(dtype) * lora32
        y = y + scaled_delta
    if routing is not None:
        y = y * routing.to(dtype)[:, None]
    if out32 != 1.0:
        y = y * out32
    return y


def mxfp4_epilogue_fp32_ref(
    acc: torch.Tensor,
    row_scale: torch.Tensor | ValidatedE8M0Scale | None = None,
    col_scale: torch.Tensor | ValidatedE8M0Scale | None = None,
    delta: torch.Tensor | None = None,
    lora_scale: float = 1.0,
    out_scale_vec: torch.Tensor | ValidatedFiniteScale | None = None,
    out_scale: float = 1.0,
) -> torch.Tensor:
    """Return the staged non-FMA result before the BF16 cast."""
    return _epilogue(
        acc, row_scale, col_scale, delta, lora_scale, out_scale_vec, out_scale, torch.float32
    )


def mxfp4_epilogue_fp64_ref(
    acc: torch.Tensor,
    row_scale: torch.Tensor | ValidatedE8M0Scale | None = None,
    col_scale: torch.Tensor | ValidatedE8M0Scale | None = None,
    delta: torch.Tensor | None = None,
    lora_scale: float = 1.0,
    out_scale_vec: torch.Tensor | ValidatedFiniteScale | None = None,
    out_scale: float = 1.0,
) -> torch.Tensor:
    """Evaluate in FP64 from the contract's FP32/BF16 inputs for error audits."""
    return _epilogue(
        acc, row_scale, col_scale, delta, lora_scale, out_scale_vec, out_scale, torch.float64
    )


def mxfp4_epilogue(
    acc: torch.Tensor,
    row_scale: torch.Tensor | ValidatedE8M0Scale | None = None,
    col_scale: torch.Tensor | ValidatedE8M0Scale | None = None,
    delta: torch.Tensor | None = None,
    lora_scale: float = 1.0,
    out_scale_vec: torch.Tensor | ValidatedFiniteScale | None = None,
    out_scale: float = 1.0,
    requant: bool = False,
) -> torch.Tensor | MXTensor:
    y = _epilogue(
        acc,
        row_scale,
        col_scale,
        delta,
        lora_scale,
        out_scale_vec,
        out_scale,
        torch.float32,
        requant=requant,
    )
    out = y.to(torch.bfloat16).contiguous()
    out.view(torch.int16).masked_fill_(torch.isnan(y), 0x7FFF)
    return mx_quantize(out, "e4m3") if requant else out


def pack_mxfp4_weight(nibbles: torch.Tensor, scales: torch.Tensor) -> MXTensor:
    """Pack already quantized E2M1 nibbles and E8M0 scales losslessly."""
    if not isinstance(nibbles, torch.Tensor) or nibbles.dtype != torch.uint8:
        raise MXFP4ContractError("nibbles must be uint8")
    if nibbles.ndim not in (2, 3) or nibbles.shape[-1] % MX_BLOCK:
        raise MXFP4ContractError("nibbles must be rank 2 or 3 with K divisible by 32")
    _check_weight_metadata(nibbles[..., ::2], scales)
    if (nibbles > 15).any().item():
        raise MXFP4ContractError("E2M1 nibbles must be in [0, 15]")
    _check_e8m0_values(scales)
    return _mx_weight(pack_nibbles(nibbles), scales)


def unpack_mxfp4_weight(weight: MXTensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return lossless nibbles and the associated E8M0 scale codes."""
    actual = _mx_weight(weight.codes, weight.scales)
    if (
        weight.elem_format != "e2m1"
        or weight.packing != NIBBLE_PACKING
        or weight.shape != actual.shape
    ):
        raise MXFP4ContractError("expected an E2M1 nibble-lo-first weight with matching shape")
    _check_e8m0_values(weight.scales)
    return unpack_nibbles(weight.codes), weight.scales


def _reject_group_index_keys(entry: Mapping[str, object]) -> None:
    for key in entry:
        if isinstance(key, str) and (
            key.endswith(".weight_g_idx")
            or key.endswith(".g_idx")
            or key in ("weight_g_idx", "g_idx")
        ):
            raise MXFP4ContractError(
                f"actorder / group-index remapping key {key!r} is not supported"
            )


def _validate_requested_layer(layer: int | None, schema: K31MXFP4WeightContract) -> None:
    if layer is not None and (
        type(layer) is not int
        or not schema.first_k_dense_replace <= layer < schema.num_hidden_layers
    ):
        raise MXFP4ContractError(f"requested routed MoE layer out of range: {layer!r}")


def _projection_pair(
    entry: Mapping[str, torch.Tensor], projection: str, schema: K31MXFP4WeightContract
) -> tuple[str, int | None, int | None, torch.Tensor, torch.Tensor]:
    _reject_group_index_keys(entry)
    suffix = f".{projection}.weight_packed"
    matches = [
        key[: -len(suffix)] for key in entry if isinstance(key, str) and key.endswith(suffix)
    ]
    if f"{projection}.weight_packed" in entry:
        matches.append("")
    if len(matches) != 1:
        raise MXFP4ContractError(f"expected exactly one packed {projection} weight")
    prefix = f"{matches[0]}." if matches[0] else ""
    packed_key = f"{prefix}{projection}.weight_packed"
    entry_layer: int | None = None
    entry_expert: int | None = None
    if prefix:
        entry_layer, entry_expert, _ = schema.parse_checkpoint_key(packed_key)
    scale_key = f"{prefix}{projection}.weight_scale"
    if scale_key not in entry or f"{prefix}{projection}.weight" in entry:
        raise MXFP4ContractError(f"{projection} requires weight_packed and weight_scale")
    packed, scales = entry[packed_key], entry[scale_key]
    _check_weight_metadata(packed, scales)
    packed_shape, scale_shape = schema.packed_shapes(projection)
    if packed.shape != packed_shape or scales.shape != scale_shape:
        raise MXFP4ContractError(f"{projection} requires {packed_shape} and {scale_shape}")
    return prefix, entry_layer, entry_expert, packed, scales


def _stack_checkpoint(
    experts: Sequence[Mapping[str, torch.Tensor]],
    projection: str,
    schema: K31MXFP4WeightContract,
    layer: int | None,
) -> MXTensor:
    if not 1 <= len(experts) <= schema.num_experts:
        raise MXFP4ContractError("expected a nonempty local subset of routed experts")
    projections = ("w1", "w3") if projection == "w13" else (projection,)
    pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    seen_layer: int | None = None
    seen_experts: set[int] = set()
    saw_qualified = False
    saw_relative = False
    for entry in experts:
        expert_pairs = [_projection_pair(entry, p, schema) for p in projections]
        if len({prefix for prefix, _, _, _, _ in expert_pairs}) != 1:
            raise MXFP4ContractError("fused w1/w3 must belong to the same checkpoint expert")
        _, entry_layer, entry_expert, _, _ = expert_pairs[0]
        if entry_layer is not None and entry_expert is not None:
            saw_qualified = True
            if layer is not None and entry_layer != layer:
                raise MXFP4ContractError(
                    f"checkpoint expert belongs to layer {entry_layer}, expected layer {layer}"
                )
            if seen_layer is None:
                seen_layer = entry_layer
            elif entry_layer != seen_layer:
                raise MXFP4ContractError(
                    f"cannot mix experts from layers {seen_layer} and {entry_layer}"
                )
            if entry_expert in seen_experts:
                raise MXFP4ContractError(f"duplicate routed expert id {entry_expert}")
            seen_experts.add(entry_expert)
        else:
            saw_relative = True
        if saw_qualified and saw_relative:
            raise MXFP4ContractError("cannot mix qualified and relative checkpoint expert keys")
        pairs.extend((packed, scales) for _, _, _, packed, scales in expert_pairs)
    if any(packed.device != pairs[0][0].device for packed, _ in pairs):
        raise MXFP4ContractError("all experts must be on the same device")
    packed_shape, scale_shape = schema.packed_shapes(projection)
    codes = torch.stack([packed for packed, _ in pairs]).view(len(experts), *packed_shape)
    scales = torch.stack([scale for _, scale in pairs]).view(len(experts), *scale_shape)
    return _mx_weight(codes, scales)


def _fixture_weight(
    source: object,
    projection: str,
    schema: K31MXFP4WeightContract,
    expected_layer: int | None = None,
) -> MXTensor:
    if _field(source, "weight_g_idx") is not None or _field(source, "g_idx") is not None:
        raise MXFP4ContractError("actorder / group-index remapping is not supported in fixtures")
    name = _field(source, "name")
    packed = _field(source, "tensor")
    scales = _field(source, "scales")
    if (
        not isinstance(name, str)
        or _field(source, "dtype") != "mxfp4"
        or not isinstance(packed, torch.Tensor)
        or not isinstance(scales, torch.Tensor)
    ):
        raise MXFP4ContractError(f"expected an Item 07 MXFP4 {projection} entry")
    entry_layer, entry_projection = schema.parse_fixture_key(name)
    if entry_projection != projection:
        raise MXFP4ContractError(f"expected an Item 07 MXFP4 {projection} entry")
    if expected_layer is not None and entry_layer != expected_layer:
        raise MXFP4ContractError(
            f"fixture entry layer {entry_layer} does not match expected layer {expected_layer}"
        )
    weight = _mx_weight(packed, scales)
    n, k = schema.logical_shape(projection)
    if (
        len(weight.shape) != 3
        or not 1 <= weight.shape[0] <= schema.num_experts
        or weight.shape[1:] != (n, k)
        or _field(source, "materialized_shape") != weight.shape
        or _field(source, "full_shape") != (schema.num_experts, n, k)
    ):
        raise MXFP4ContractError(f"invalid Item 07 {projection} fixture geometry")
    return weight


def _checkpoint_or_fixture(
    source: object,
    projection: str,
    schema: K31MXFP4WeightContract,
    layer: int | None,
) -> MXTensor:
    schema.logical_shape(projection)
    _validate_requested_layer(layer, schema)
    if isinstance(source, Sequence):
        if not all(isinstance(expert, Mapping) for expert in source):
            raise MXFP4ContractError("each expert must map checkpoint keys to tensors")
        return _stack_checkpoint(source, projection, schema, layer)
    entries = _field(source, "tensors")
    if isinstance(entries, Mapping):
        if layer is None:
            raise MXFP4ContractError("Item 07 bundles require a zero-based layer")
        projections = ("w1", "w3") if projection == "w13" else (projection,)
        weights = []
        for p in projections:
            key = f"layers.{layer}.block_sparse_moe.experts.{p}"
            if key not in entries:
                raise MXFP4ContractError(f"fixture bundle is missing {key}")
            weights.append(_fixture_weight(entries[key], p, schema, expected_layer=layer))
        if len(weights) == 1:
            return weights[0]
        w1, w3 = weights
        if w1.shape != w3.shape or w1.codes.device != w3.codes.device:
            raise MXFP4ContractError("fixture w1 and w3 must have the same geometry and device")
        return _mx_weight(
            torch.cat((w1.codes, w3.codes), dim=1),
            torch.cat((w1.scales, w3.scales), dim=1),
        )
    if isinstance(source, Mapping) and "tensor" not in source:
        return _stack_checkpoint([source], projection, schema, layer)
    return _fixture_weight(source, projection, schema, expected_layer=layer)


def stack_expert_w1_w3_mxfp4(
    source: object,
    *,
    projection: str = "w13",
    contract: K31MXFP4WeightContract | None = None,
    layer: int | None = None,
) -> MXTensor:
    """Stack checkpoint experts or consume an Item 07 entry/bundle in packed form.

    Each checkpoint expert provides projection.weight_packed/weight_scale keys
    (relative or fully qualified). w13 orders gate rows before up rows per expert.
    """
    weight = _checkpoint_or_fixture(source, projection, contract or K31MXFP4WeightContract(), layer)
    _check_e8m0_values(weight.scales)
    return weight
