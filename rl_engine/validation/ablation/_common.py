# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Shared primitives for the fixed-input AReaL ablation package."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

import torch

from rl_engine.validation.cross_config._json import strict_json_loads
from rl_engine.validation.cross_config.schema import SerializableModel

__all__ = [
    "BATCH_TENSOR_KEYS",
    "SUPPORTED_SCORE_DTYPES",
    "canonical_model_sha256",
    "complete_summary",
    "freeze_json_value",
    "freeze_str_mapping",
    "parse_score_dtype",
    "read_json_object",
    "score_dtype_name",
    "thaw_json_value",
]

SUPPORTED_SCORE_DTYPES = ("float32", "bfloat16", "float16")
BATCH_TENSOR_KEYS = (
    "input_ids",
    "selected_token_ids",
    "active_mask",
    "attention_mask",
    "position_ids",
)

_SCORE_DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
}

_NAME_BY_SCORE_DTYPE: dict[torch.dtype, str] = {
    torch.float32: "float32",
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
}


def parse_score_dtype(name: str, *, error_cls: type[Exception] = ValueError) -> torch.dtype:
    if not isinstance(name, str):
        raise error_cls(f"score_dtype must be a string, got {type(name).__name__}")
    resolved = _SCORE_DTYPE_BY_NAME.get(name)
    if resolved is None:
        raise error_cls(
            f"unsupported score_dtype {name!r}; expected one of {SUPPORTED_SCORE_DTYPES}"
        )
    return resolved


def score_dtype_name(dtype: torch.dtype, *, error_cls: type[Exception] = ValueError) -> str:
    resolved = _NAME_BY_SCORE_DTYPE.get(dtype)
    if resolved is None:
        raise error_cls(
            f"unsupported score_dtype {dtype!r}; expected one of {SUPPORTED_SCORE_DTYPES}"
        )
    return resolved


def freeze_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): freeze_json_value(item) for key, item in value.items()})
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return tuple(freeze_json_value(item) for item in value)
    return value


def thaw_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): thaw_json_value(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [thaw_json_value(item) for item in value]
    return value


def freeze_str_mapping(mapping: Mapping[str, Any]) -> Mapping[str, str]:
    if not isinstance(mapping, Mapping):
        raise TypeError(f"expected Mapping, got {type(mapping).__name__}")
    return MappingProxyType({str(key): str(value) for key, value in mapping.items()})


def read_json_object(path: Path, *, error_cls: type[Exception] = ValueError) -> dict[str, Any]:
    target = Path(path)
    try:
        payload = strict_json_loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise error_cls(f"JSON object is unreadable: {target}") from exc
    if not isinstance(payload, dict):
        raise error_cls(f"JSON file must contain an object: {target}")
    return payload


def canonical_model_sha256(model: SerializableModel) -> str:
    payload = json.dumps(model.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def complete_summary(
    case_id: str,
    attempt_id: str,
    status: str,
    **extra: Any,
) -> dict[str, Any]:
    return {
        **extra,
        "schema_version": "cross_config.complete.v1",
        "case_id": case_id,
        "attempt_id": attempt_id,
        "status": status,
    }
