# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Checkpoint schema and owned, eagerly validated tensors for Kimi K3.1 MXFP4."""

from __future__ import annotations

import ctypes
import hashlib
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TypeVar

import torch

from rl_engine.moe.mx_format import MX_BLOCK

_FORMAT = "mxfp4-pack-quantized"
_IGNORE = (
    r"re:.*self_attn.*",
    r"re:.*shared_experts.*",
    r"re:.*mlp\.(gate|up|gate_up|down)_proj.*",
    r"re:.*block_sparse_moe\.gate$",
    r"re:.*block_sparse_moe\.routed_expert_(up|down)_proj.*",
    r"re:.*lm_head.*",
    r"re:.*vision_tower.*",
    r"re:.*mm_projector.*",
)
_LAYER_PREFIX = r"(?:(?:language_model\.)?model\.)?layers\.([0-9]+)\.block_sparse_moe\.experts"
_CHECKPOINT_KEY = re.compile(_LAYER_PREFIX + r"\.([0-9]+)\.(w[123])(?:\.weight_(?:packed|scale))?")
_FIXTURE_KEY = re.compile(_LAYER_PREFIX + r"\.(w[123])")


class MXFP4ContractError(ValueError):
    """The input breaches the Kimi K3.1 MXFP4 weight or epilogue contract."""


def _field(config: object, key: str, default: object = None) -> object:
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


def _require_fields(config: object, expected: Mapping[str, object]) -> None:
    for key, value in expected.items():
        actual = _field(config, key, ...)
        if isinstance(value, tuple) and isinstance(actual, list):
            actual = tuple(actual)
        if type(actual) is not type(value) or actual != value:
            raise MXFP4ContractError(f"expected {key}={value!r}, got {actual!r}")


@dataclass(frozen=True, slots=True)
class K31MXFP4WeightContract:
    """Pinned routed-expert geometry with optional reduced layer/expert counts."""

    num_hidden_layers: int = 93
    num_experts: int = 896
    routed_expert_hidden_size: int = 3584
    moe_intermediate_size: int = 3072
    first_k_dense_replace: int = 1

    def __post_init__(self) -> None:
        _require_fields(
            self,
            {
                "routed_expert_hidden_size": 3584,
                "moe_intermediate_size": 3072,
                "first_k_dense_replace": 1,
            },
        )
        if type(self.num_hidden_layers) is not int or not 1 <= self.num_hidden_layers <= 93:
            raise MXFP4ContractError("num_hidden_layers must be in [1, 93]")
        if type(self.num_experts) is not int or not 1 <= self.num_experts <= 896:
            raise MXFP4ContractError("num_experts must be in [1, 896]")

    @staticmethod
    def validate_quantization_metadata(quantization: object, *, normalized: bool = False) -> None:
        """Validate raw compressed-tensors metadata or Item 05's validated spec."""
        _require_fields(
            quantization,
            {
                "quant_method": "compressed-tensors",
                "format": _FORMAT,
                "quantization_status": "compressed",
                "ignore": _IGNORE,
            },
        )
        expected_weights: dict[str, object] = {
            "num_bits": 4,
            "symmetric": True,
            "group_size": MX_BLOCK,
            "scale_dtype": "torch.uint8",
            "dynamic": False,
        }
        if normalized:
            _require_fields(
                quantization, {**expected_weights, "weight_type": "float", "targets": ("Linear",)}
            )
            if (
                _field(quantization, "actorder") is not None
                or _field(quantization, "block_structure") is not None
            ):
                raise MXFP4ContractError("actorder and block_structure must be None")
        else:
            groups = _field(quantization, "config_groups")
            if not isinstance(groups, Mapping) or groups.keys() != {"group_0"}:
                raise MXFP4ContractError("quantization_config requires exactly group_0")
            group = groups["group_0"]
            _require_fields(
                group,
                {
                    "format": _FORMAT,
                    "targets": ("Linear",),
                    "input_activations": None,
                    "output_activations": None,
                },
            )
            weights_cfg = _field(group, "weights")
            _require_fields(
                weights_cfg,
                {
                    **expected_weights,
                    "type": "float",
                    "strategy": "group",
                    "zp_dtype": None,
                },
            )
            if _field(weights_cfg, "actorder") is not None:
                raise MXFP4ContractError(
                    f"expected actorder=None, got {_field(weights_cfg, 'actorder')!r}"
                )
            if _field(weights_cfg, "block_structure") is not None:
                raise MXFP4ContractError(
                    f"expected block_structure=None, got {_field(weights_cfg, 'block_structure')!r}"
                )

    @classmethod
    def from_text_config(cls, text_config: object) -> K31MXFP4WeightContract:
        raw = _field(text_config, "quantization_config", ...)
        if raw is ...:
            cls.validate_quantization_metadata(_field(text_config, "quantization"), normalized=True)
        else:
            cls.validate_quantization_metadata(raw)

        dimensions = {}
        for key in (
            "num_hidden_layers",
            "num_experts",
            "routed_expert_hidden_size",
            "moe_intermediate_size",
            "first_k_dense_replace",
        ):
            value = _field(text_config, key)
            if type(value) is not int:
                raise MXFP4ContractError(f"{key} must be an integer")
            dimensions[key] = value
        return cls(**dimensions)

    @classmethod
    def from_config(cls, config: object) -> K31MXFP4WeightContract:
        return cls.from_text_config(_field(config, "text_config", config))

    def logical_shape(self, projection: str) -> tuple[int, int]:
        if projection in ("w1", "w3"):
            return self.moe_intermediate_size, self.routed_expert_hidden_size
        if projection == "w2":
            return self.routed_expert_hidden_size, self.moe_intermediate_size
        if projection == "w13":
            return 2 * self.moe_intermediate_size, self.routed_expert_hidden_size
        raise MXFP4ContractError(f"unknown expert projection {projection!r}")

    def packed_shapes(self, projection: str) -> tuple[tuple[int, int], tuple[int, int]]:
        n, k = self.logical_shape(projection)
        return (n, k // 2), (n, k // MX_BLOCK)

    def parse_checkpoint_key(self, key: str) -> tuple[int, int, str]:
        """Parse and validate a routed MXFP4 expert module or packed/scale key."""
        match = _CHECKPOINT_KEY.fullmatch(key)
        if match is None:
            raise MXFP4ContractError(f"not a routed MXFP4 expert key: {key!r}")
        layer_str, expert_str, projection = match.groups()
        layer, expert = int(layer_str), int(expert_str)
        if not self.first_k_dense_replace <= layer < self.num_hidden_layers or not (
            0 <= expert < self.num_experts
        ):
            raise MXFP4ContractError(f"routed expert key out of range: {key!r}")
        return layer, expert, projection

    def checkpoint_projection(self, key: str) -> str:
        """Accept only a quantized, routed expert module or packed/scale key."""
        return self.parse_checkpoint_key(key)[2]

    def parse_fixture_key(self, key: str) -> tuple[int, str]:
        match = _FIXTURE_KEY.fullmatch(key)
        if match is None:
            raise MXFP4ContractError(f"not a routed MXFP4 fixture key: {key!r}")
        layer = int(match[1])
        if not self.first_k_dense_replace <= layer < self.num_hidden_layers:
            raise MXFP4ContractError(f"not a routed MXFP4 fixture key: {key!r}")
        return layer, match[2]

    def fixture_projection(self, key: str) -> str:
        return self.parse_fixture_key(key)[1]


def _check_weight_metadata(packed: torch.Tensor, scales: torch.Tensor) -> None:
    if not isinstance(packed, torch.Tensor) or not isinstance(scales, torch.Tensor):
        raise MXFP4ContractError("packed and scales must be tensors")
    if packed.dtype != torch.uint8 or scales.dtype != torch.uint8:
        raise MXFP4ContractError("packed and scales must both be uint8")
    if packed.ndim not in (2, 3) or packed.ndim != scales.ndim:
        raise MXFP4ContractError("packed and scales must have the same rank (2 or 3)")
    if packed.shape[:-1] != scales.shape[:-1]:
        raise MXFP4ContractError("packed and scales leading dimensions must match exactly")
    if packed.device != scales.device:
        raise MXFP4ContractError("packed and scales must be on the same device")
    if packed.shape[-1] == 0 or packed.shape[-1] * 2 != scales.shape[-1] * MX_BLOCK:
        raise MXFP4ContractError("packed and scales must describe the same positive block-32 K")
    if packed.layout != torch.strided or scales.layout != torch.strided:
        raise MXFP4ContractError("packed and scales must have strided layout")


def _check_dtype_shape(
    tensor: torch.Tensor,
    dtype: torch.dtype | tuple[torch.dtype, ...],
    shape: tuple[int, ...],
    device: torch.device,
    name: str,
) -> None:
    dtypes = dtype if isinstance(dtype, tuple) else (dtype,)
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.dtype not in dtypes
        or tensor.shape != shape
        or tensor.device != device
        or tensor.layout != torch.strided
    ):
        raise MXFP4ContractError(
            f"{name} must have shape {shape}, dtype {dtype}, and device {device}"
        )


def _check_e8m0_values(scales: torch.Tensor) -> None:
    if scales.numel() and scales.amax().item() == 255:
        raise MXFP4ContractError("E8M0 NaN code 255 is not allowed")


def _check_finite_values(tensor: torch.Tensor, name: str) -> None:
    if not torch.isfinite(tensor).all().item():
        raise MXFP4ContractError(f"non-finite values in {name}")


# A complete K3.1 W13 bank is over 9 GiB. Bound the host copy made at
# checkpoint load without changing the byte sequence hashed by older handles.
_FINGERPRINT_CHUNK_BYTES = 64 << 20


def _fingerprint(*tensors: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        raw = tensor.detach().view(torch.uint8).reshape(-1)
        for chunk in raw.split(_FINGERPRINT_CHUNK_BYTES):
            digest.update(chunk.cpu().numpy())
    return digest.hexdigest()


@dataclass(frozen=True, slots=True, eq=False, init=False)
class ValidatedK31MXFP4Weight:
    """Frozen packed weights. Only immutable metadata is public."""

    _packed: torch.Tensor = field(repr=False)
    _scales: torch.Tensor = field(repr=False)
    fingerprint: str

    def __init__(self, packed: torch.Tensor, scales: torch.Tensor) -> None:
        _check_weight_metadata(packed, scales)
        owned_packed = packed.resolve_neg().clone().contiguous()
        owned_scales = scales.resolve_neg().clone().contiguous()
        _check_e8m0_values(owned_scales)
        object.__setattr__(self, "_packed", owned_packed)
        object.__setattr__(self, "_scales", owned_scales)
        object.__setattr__(self, "fingerprint", _fingerprint(owned_packed, owned_scales))

    @property
    def shape(self) -> tuple[int, ...]:
        return (*self._packed.shape[:-1], self._packed.shape[-1] * 2)

    @property
    def device(self) -> torch.device:
        return self._packed.device


@dataclass(frozen=True, slots=True, eq=False, init=False)
class ValidatedE8M0Scale:
    """Owned one-dimensional E8M0 scale for a row or column axis."""

    _tensor: torch.Tensor = field(repr=False)
    fingerprint: str

    def __init__(self, scale: torch.Tensor) -> None:
        _check_scale_vector(scale, torch.uint8)
        owned = scale.resolve_neg().clone().contiguous()
        _check_e8m0_values(owned)
        object.__setattr__(self, "_tensor", owned)
        object.__setattr__(self, "fingerprint", _fingerprint(owned))


@dataclass(frozen=True, slots=True, eq=False, init=False)
class ValidatedFiniteScale:
    """Owned one-dimensional finite FP32 routing scale."""

    _tensor: torch.Tensor = field(repr=False)
    fingerprint: str

    def __init__(self, scale: torch.Tensor) -> None:
        _check_scale_vector(scale, torch.float32)
        owned = scale.resolve_neg().clone().contiguous().detach()
        _check_finite_values(owned, "out_scale_vec")
        object.__setattr__(self, "_tensor", owned)
        object.__setattr__(self, "fingerprint", _fingerprint(owned))


def _check_scale_vector(scale: torch.Tensor, dtype: torch.dtype) -> None:
    if not isinstance(scale, torch.Tensor) or scale.ndim != 1:
        raise MXFP4ContractError("scale must be a 1D tensor")
    _check_dtype_shape(scale, dtype, (scale.numel(),), scale.device, "scale")


def validate_k31_mxfp4_weight_pair(
    packed: torch.Tensor,
    scales: torch.Tensor,
    *,
    module_key: str | None = None,
    contract: K31MXFP4WeightContract | None = None,
) -> ValidatedK31MXFP4Weight:
    """Snapshot a pair before checking E8M0 codes and hashing its packed bytes."""
    if module_key is not None:
        schema = contract or K31MXFP4WeightContract()
        projection = schema.checkpoint_projection(module_key)
        packed_shape, scale_shape = schema.packed_shapes(projection)
        if (
            not isinstance(packed, torch.Tensor)
            or not isinstance(scales, torch.Tensor)
            or packed.shape != packed_shape
            or scales.shape != scale_shape
        ):
            raise MXFP4ContractError(f"{module_key} requires {packed_shape} and {scale_shape}")
    return ValidatedK31MXFP4Weight(packed, scales)


def validate_e8m0_scale(scale: torch.Tensor) -> ValidatedE8M0Scale:
    return ValidatedE8M0Scale(scale)


def validate_finite_scale(scale: torch.Tensor) -> ValidatedFiniteScale:
    return ValidatedFiniteScale(scale)


_FloatInput = (torch.float32, torch.bfloat16)
_Scale = TypeVar("_Scale", ValidatedE8M0Scale, ValidatedFiniteScale)


def _epilogue_vector(
    value: torch.Tensor | _Scale | None,
    handle_type: type[_Scale],
    acc: torch.Tensor,
    length: int,
    dtype: torch.dtype,
    name: str,
    *,
    dynamic: bool = False,
) -> torch.Tensor | None:
    if value is None:
        return None
    validated = isinstance(value, handle_type)
    tensor = value._tensor if isinstance(value, handle_type) else value
    if not isinstance(tensor, torch.Tensor):
        raise MXFP4ContractError(f"{name} requires a tensor or {handle_type.__name__}")
    _check_dtype_shape(tensor, dtype, (length,), acc.device, name)
    tensor = tensor.resolve_neg().contiguous()
    if not validated and not dynamic:
        if dtype == torch.uint8:
            _check_e8m0_values(tensor)
        else:
            _check_finite_values(tensor, name)
    return tensor


def _fp32_scalar(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise MXFP4ContractError(f"{name} must be a finite FP32 scalar")
    try:
        result = ctypes.c_float(value).value
    except OverflowError as exc:
        raise MXFP4ContractError(f"{name} must be a finite FP32 scalar") from exc
    if not math.isfinite(result):
        raise MXFP4ContractError(f"{name} must be a finite FP32 scalar")
    return result


def _prepare_epilogue(
    acc: torch.Tensor,
    row_scale: torch.Tensor | ValidatedE8M0Scale | None,
    col_scale: torch.Tensor | ValidatedE8M0Scale | None,
    delta: torch.Tensor | None,
    lora_scale: float,
    out_scale_vec: torch.Tensor | ValidatedFiniteScale | None,
    out_scale: float,
    requant: bool,
    out_nonfinite_flag: torch.Tensor | None = None,
    allow_dynamic_routing_in_graph: bool = False,
    *,
    capturing: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, float, float]:
    if not isinstance(acc, torch.Tensor) or acc.ndim != 2 or acc.shape[1] < 1:
        raise MXFP4ContractError("acc must be [M, N] with N > 0")
    m, n = acc.shape
    _check_dtype_shape(acc, _FloatInput, (m, n), acc.device, "acc")
    if requant and n % MX_BLOCK:
        raise MXFP4ContractError("requant requires N divisible by 32")
    if delta is not None:
        _check_dtype_shape(delta, _FloatInput, (m, n), acc.device, "delta")
    if allow_dynamic_routing_in_graph and (
        not isinstance(out_scale_vec, torch.Tensor) or out_nonfinite_flag is None
    ):
        raise MXFP4ContractError(
            "dynamic routing requires raw out_scale_vec and out_nonfinite_flag"
        )
    if out_nonfinite_flag is not None:
        if out_scale_vec is None:
            raise MXFP4ContractError("out_nonfinite_flag requires out_scale_vec")
        _check_dtype_shape(
            out_nonfinite_flag, (torch.uint8, torch.int32), (1,), acc.device, "out_nonfinite_flag"
        )
    lora32 = _fp32_scalar(lora_scale, "lora_scale")
    out32 = _fp32_scalar(out_scale, "out_scale")
    rows = _epilogue_vector(row_scale, ValidatedE8M0Scale, acc, m, torch.uint8, "row_scale")
    cols = _epilogue_vector(col_scale, ValidatedE8M0Scale, acc, n, torch.uint8, "col_scale")
    routing = _epilogue_vector(
        out_scale_vec,
        ValidatedFiniteScale,
        acc,
        m,
        torch.float32,
        "out_scale_vec",
        dynamic=capturing and allow_dynamic_routing_in_graph and not requant,
    )
    return rows, cols, routing, lora32, out32
