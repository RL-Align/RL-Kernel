# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Raw-bit and high-level train/rollout capture comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch

from rl_engine.contracts.numerical import load_contract, resolve_comparison_roles
from rl_engine.validation.capture.artifacts import (
    LoadedCapture,
    anti_copy_report,
    load_capture_dir,
    reconstruct_tensor,
)
from rl_engine.validation.capture.schema import (
    CAPTURE_COMPARE_SCHEMA_VERSION,
    CAPTURE_REPORT_KIND,
    CPU_CAPTURE_DTYPE_NAMES,
    FLOATING_CAPTURE_DTYPE_NAMES,
    INTEGER_CAPTURE_DTYPE_NAMES,
    SYNTHETIC_DISCLAIMER,
    Axis,
    CaptureManifest,
    CaptureSide,
    CompareStatus,
    OperatorProvenance,
    TensorSpec,
    WorkloadIdentity,
)

_FLOAT_TO_RAW = {
    torch.bfloat16: torch.int16,
    torch.float16: torch.int16,
    torch.float32: torch.int32,
    torch.float64: torch.int64,
}
_INTEGER_DTYPES = tuple(getattr(torch, name) for name in INTEGER_CAPTURE_DTYPE_NAMES)
_FLOATING_CAPTURE_DTYPES = FLOATING_CAPTURE_DTYPE_NAMES
_SUPPORTED_CAPTURE_DTYPES = CPU_CAPTURE_DTYPE_NAMES


def raw_bit_view(tensor: torch.Tensor) -> torch.Tensor:
    """Return a CPU contiguous flattened integer view of tensor bits."""

    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"expected torch.Tensor, got {type(tensor)!r}")
    if tensor.layout != torch.strided or tensor.is_sparse:
        raise ValueError("sparse tensors are unsupported for raw-bit comparison")
    if tensor.is_quantized:
        raise ValueError("quantized tensors are unsupported for raw-bit comparison")
    if tensor.is_complex():
        raise ValueError("complex tensors are unsupported for raw-bit comparison")
    if "float8" in str(tensor.dtype):
        raise ValueError("float8 tensors are unsupported for raw-bit comparison")
    dtype = tensor.dtype
    if dtype in _FLOAT_TO_RAW:
        flattened = tensor.detach().to(device="cpu").contiguous().reshape(-1)
        return flattened.view(_FLOAT_TO_RAW[dtype])
    if dtype is torch.bool or dtype in _INTEGER_DTYPES:
        return tensor.detach().to(device="cpu").contiguous().reshape(-1)
    raise ValueError(f"unsupported dtype for raw-bit comparison: {dtype}")


def raw_bit_mismatch_mask(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Return an elementwise mask where raw bits differ, preserving input shape."""

    if not isinstance(lhs, torch.Tensor) or not isinstance(rhs, torch.Tensor):
        raise TypeError("raw_bit_mismatch_mask requires torch.Tensor inputs")
    if lhs.dtype != rhs.dtype:
        raise ValueError(f"dtype mismatch: {lhs.dtype} vs {rhs.dtype}")
    if lhs.shape != rhs.shape:
        raise ValueError(f"shape mismatch: {tuple(lhs.shape)} vs {tuple(rhs.shape)}")
    lhs_bits = raw_bit_view(lhs)
    rhs_bits = raw_bit_view(rhs)
    return (lhs_bits != rhs_bits).reshape(lhs.shape)


def _bits_width(dtype: torch.dtype) -> int:
    if dtype is torch.bool:
        return 1
    raw_dtype = _FLOAT_TO_RAW.get(dtype, dtype)
    return int(torch.iinfo(raw_dtype).bits)


def _format_bits(raw_value: int, dtype: torch.dtype) -> str:
    width = _bits_width(dtype)
    if dtype is torch.bool:
        return "0x1" if raw_value else "0x0"
    mask = (1 << width) - 1
    hex_width = max(1, (width + 3) // 4)
    return f"0x{raw_value & mask:0{hex_width}x}"


def _unravel_index(flat_index: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    coords = [0] * len(shape)
    remainder = flat_index
    for dimension in range(len(shape) - 1, -1, -1):
        size = shape[dimension]
        coords[dimension] = remainder % size
        remainder //= size
    return tuple(coords)


def _resolved_operator_provenance(operator: OperatorProvenance) -> dict[str, Any]:
    serialized = operator.to_dict()
    instance = serialized.pop("instance")
    provenance = dict(instance)
    provenance.update(
        {
            "name": serialized["name"],
            "semantic_op": serialized["semantic_op"],
            "fallback": serialized["fallback"],
            "fallback_reason": serialized["fallback_reason"],
        }
    )
    return provenance


def _model_identity_errors(rollout: CaptureManifest, train: CaptureManifest) -> list[str]:
    errors = []
    for field_name in ("model_name", "revision", "dtype"):
        rollout_value = getattr(rollout.model, field_name)
        train_value = getattr(train.model, field_name)
        if rollout_value != train_value:
            errors.append(
                f"model.{field_name} mismatch: rollout={rollout_value!r}, train={train_value!r}"
            )
    return errors


def _static_coordinate_errors(
    rollout_spec: TensorSpec,
    train_spec: TensorSpec,
) -> list[str]:
    errors = []
    for field_name in ("layer", "token", "expert", "slot"):
        rollout_value = getattr(rollout_spec, field_name)
        train_value = getattr(train_spec, field_name)
        if rollout_value != train_value:
            errors.append(
                f"{field_name} mismatch for tensor {rollout_spec.name!r}: "
                f"rollout={rollout_value!r}, train={train_value!r}"
            )
    return errors


def _workload_identity_errors(rollout: CaptureManifest, train: CaptureManifest) -> list[str]:
    errors = []
    if rollout.workload.workload_id != train.workload.workload_id:
        errors.append(
            "workload.workload_id mismatch: "
            f"rollout={rollout.workload.workload_id!r}, "
            f"train={train.workload.workload_id!r}"
        )
    if rollout.workload.active_token_keys != train.workload.active_token_keys:
        errors.append("workload.active_token_keys mismatch")
    return errors


def _coverage_errors(rollout: CaptureManifest, train: CaptureManifest) -> list[str]:
    errors = []
    rollout_operators = rollout.operator_by_name()
    train_operators = train.operator_by_name()
    missing_on_train = sorted(set(rollout_operators) - set(train_operators))
    missing_on_rollout = sorted(set(train_operators) - set(rollout_operators))
    if missing_on_train or missing_on_rollout:
        errors.append(
            "operator coverage mismatch: "
            f"missing_on_train={missing_on_train}, missing_on_rollout={missing_on_rollout}"
        )
    for name in sorted(set(rollout_operators) & set(train_operators)):
        if rollout_operators[name].semantic_op != train_operators[name].semantic_op:
            errors.append(
                f"operator {name!r} semantic_op mismatch: "
                f"rollout={rollout_operators[name].semantic_op!r}, "
                f"train={train_operators[name].semantic_op!r}"
            )
    rollout_tensors = set(rollout.tensor_by_name())
    train_tensors = set(train.tensor_by_name())
    missing_tensors_on_train = sorted(rollout_tensors - train_tensors)
    missing_tensors_on_rollout = sorted(train_tensors - rollout_tensors)
    if missing_tensors_on_train or missing_tensors_on_rollout:
        errors.append(
            "tensor coverage mismatch: "
            f"missing_on_train={missing_tensors_on_train}, "
            f"missing_on_rollout={missing_tensors_on_rollout}"
        )
    return errors


def _base_report(comparison_roles: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": CAPTURE_COMPARE_SCHEMA_VERSION,
        "status": CompareStatus.INVALID.value,
        "passed": False,
        "disclaimer": SYNTHETIC_DISCLAIMER,
        "comparison_roles": dict(comparison_roles),
        "route_tag": None,
        "model": None,
        "workload_id": None,
        "rollout": None,
        "train": None,
        "tensors": [],
        "anti_copy": {"ok": True, "errors": []},
        "identity_errors": [],
        "artifact_errors": [],
        "locator": None,
        "token_key": None,
        "logical_index": None,
        "lhs_bits": None,
        "rhs_bits": None,
        "lhs_dtype": None,
        "rhs_dtype": None,
        "rollout_provenance": None,
        "train_provenance": None,
        "mismatch_count": 0,
    }


def _side_summary(manifest: CaptureManifest) -> dict[str, Any]:
    return {
        "capture_id": manifest.capture_id,
        "side": manifest.side.value,
        "implementation": manifest.producer.implementation.value,
    }


def _tensor_summary(tensor_spec: TensorSpec) -> dict[str, Any]:
    return {
        "name": tensor_spec.name,
        "state_kind": tensor_spec.state_kind.value,
        "dtype": tensor_spec.dtype,
        "shape": list(tensor_spec.shape),
        "passed": False,
        "mismatch_count": 0,
    }


def _token_key(workload: WorkloadIdentity, token: int | None) -> list[int]:
    if token is not None and 0 <= token < workload.active_token_count:
        sample_id, position = workload.active_token_keys[token]
        return [sample_id, position]
    return [-1, -1]


def _coordinate_sort_key(value: int | None) -> tuple[int, int]:
    if value is None:
        return (1, 0)
    return (0, value)


def _make_locator(
    rollout_spec: TensorSpec,
    train_spec: TensorSpec,
    coord: tuple[int, ...],
    flat_index: int,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    axis_coord = coord[0]
    layer = rollout_spec.layer
    token = rollout_spec.token
    expert = rollout_spec.expert
    slot = rollout_spec.slot
    if rollout_spec.axis is Axis.LAYER:
        layer = axis_coord
    elif rollout_spec.axis is Axis.TOKEN:
        token = axis_coord
    elif rollout_spec.axis is Axis.EXPERT:
        expert = axis_coord
    else:
        slot = axis_coord
    rank_rollout = rollout_spec.owner_rank_for_axis_index(axis_coord)
    rank_train = train_spec.owner_rank_for_axis_index(axis_coord)
    remaining = list(coord[1:])
    locator = {
        "layer": layer,
        "token": token,
        "expert": expert,
        "slot": slot,
        "rank_rollout": rank_rollout,
        "rank_train": rank_train,
        "tensor_name": rollout_spec.name,
        "remaining_axis_coords": remaining,
        "flat_index": flat_index,
    }
    key = (
        _coordinate_sort_key(layer),
        _coordinate_sort_key(token),
        _coordinate_sort_key(expert),
        _coordinate_sort_key(slot),
        rank_rollout,
        rank_train,
        rollout_spec.name,
        tuple(remaining),
        flat_index,
    )
    return key, locator


def _first_mismatch_for_tensor(
    rollout_spec: TensorSpec,
    train_spec: TensorSpec,
    rollout_tensor: torch.Tensor,
    train_tensor: torch.Tensor,
    rollout_workload: WorkloadIdentity,
    rollout_operators: Mapping[str, OperatorProvenance],
    train_operators: Mapping[str, OperatorProvenance],
) -> tuple[int, tuple[Any, ...] | None, dict[str, Any] | None]:
    rollout_bits = raw_bit_view(rollout_tensor)
    train_bits = raw_bit_view(train_tensor)
    flat_mask = rollout_bits != train_bits
    mismatch_count = int(flat_mask.sum().item())
    if mismatch_count == 0:
        return 0, None, None
    # Within one tensor, static coordinates are fixed, coord[0] advances
    # monotonically with flat_index, and owner ranks are fixed per coord[0]
    # (constant for replicated tensors), so the first flat mismatch is optimal.
    flat_index = int(flat_mask.view(torch.uint8).argmax().item())
    coord = _unravel_index(flat_index, rollout_spec.shape)
    key, locator = _make_locator(rollout_spec, train_spec, coord, flat_index)
    rollout_raw = int(rollout_bits[flat_index].item())
    train_raw = int(train_bits[flat_index].item())
    candidate = {
        "locator": locator,
        "token_key": _token_key(rollout_workload, locator["token"]),
        "logical_index": flat_index,
        "lhs_bits": _format_bits(train_raw, train_tensor.dtype),
        "rhs_bits": _format_bits(rollout_raw, rollout_tensor.dtype),
        "lhs_dtype": train_spec.dtype,
        "rhs_dtype": rollout_spec.dtype,
        "rollout_provenance": _resolved_operator_provenance(
            rollout_operators[rollout_spec.operator]
        ),
        "train_provenance": _resolved_operator_provenance(train_operators[train_spec.operator]),
    }
    return mismatch_count, key, candidate


def compare_captures(rollout_dir: str | Path, train_dir: str | Path) -> dict[str, Any]:
    """Compare one rollout and one train capture directory by raw tensor bits."""

    contract = load_contract()
    roles = resolve_comparison_roles(contract, CAPTURE_REPORT_KIND)
    report = _base_report(roles.to_dict())

    rollout_path = Path(rollout_dir)
    train_path = Path(train_dir)
    if not rollout_path.is_dir():
        raise FileNotFoundError(f"rollout capture directory does not exist: {rollout_path}")
    if not train_path.is_dir():
        raise FileNotFoundError(f"train capture directory does not exist: {train_path}")

    load_errors: list[str] = []
    rollout_loaded: LoadedCapture | None = None
    train_loaded: LoadedCapture | None = None
    try:
        rollout_loaded = load_capture_dir(rollout_path)
    except Exception as exc:
        load_errors.append(f"rollout capture invalid: {exc}")
    try:
        train_loaded = load_capture_dir(train_path)
    except Exception as exc:
        load_errors.append(f"train capture invalid: {exc}")
    if rollout_loaded is not None:
        report["rollout"] = _side_summary(rollout_loaded.manifest)
    if train_loaded is not None:
        report["train"] = _side_summary(train_loaded.manifest)
    primary_loaded: LoadedCapture | None = (
        rollout_loaded if rollout_loaded is not None else train_loaded
    )
    if primary_loaded is not None:
        primary_manifest = primary_loaded.manifest
        report["route_tag"] = primary_manifest.route_tag.value
        report["model"] = {
            "model_name": primary_manifest.model.model_name,
            "revision": primary_manifest.model.revision,
            "dtype": primary_manifest.model.dtype,
        }
        report["workload_id"] = primary_manifest.workload.workload_id
    if rollout_loaded is None or train_loaded is None:
        report["artifact_errors"] = load_errors
        report["status"] = CompareStatus.INVALID.value
        return report

    rollout_manifest = rollout_loaded.manifest
    train_manifest = train_loaded.manifest
    report["anti_copy"] = anti_copy_report(rollout_loaded, train_loaded)

    identity_errors: list[str] = []
    if rollout_manifest.side is not CaptureSide.ROLLOUT:
        identity_errors.append(
            f"rollout capture side must be 'rollout', got {rollout_manifest.side.value!r}"
        )
    if train_manifest.side is not CaptureSide.TRAIN:
        identity_errors.append(
            f"train capture side must be 'train', got {train_manifest.side.value!r}"
        )
    if rollout_manifest.route_tag is not train_manifest.route_tag:
        identity_errors.append(
            "route_tag mismatch: "
            f"rollout={rollout_manifest.route_tag.value!r}, "
            f"train={train_manifest.route_tag.value!r}"
        )
    identity_errors.extend(_model_identity_errors(rollout_manifest, train_manifest))
    identity_errors.extend(_workload_identity_errors(rollout_manifest, train_manifest))
    identity_errors.extend(_coverage_errors(rollout_manifest, train_manifest))
    report["identity_errors"] = identity_errors
    if identity_errors or not report["anti_copy"]["ok"]:
        report["status"] = CompareStatus.INVALID.value
        return report

    rollout_specs = rollout_manifest.tensor_by_name()
    train_specs = train_manifest.tensor_by_name()
    rollout_operators = rollout_manifest.operator_by_name()
    train_operators = train_manifest.operator_by_name()

    artifact_errors: list[str] = []
    mismatch_count = 0
    best_key: tuple[Any, ...] | None = None
    best_candidate: dict[str, Any] | None = None

    for name in sorted(rollout_specs):
        rollout_spec = rollout_specs[name]
        train_spec = train_specs[name]
        tensor_summary = _tensor_summary(rollout_spec)
        report["tensors"].append(tensor_summary)
        if rollout_spec.dtype != train_spec.dtype:
            artifact_errors.append(
                f"dtype mismatch for tensor {name!r}: "
                f"rollout={rollout_spec.dtype!r}, train={train_spec.dtype!r}"
            )
            continue
        if rollout_spec.shape != train_spec.shape:
            artifact_errors.append(
                f"shape mismatch for tensor {name!r}: "
                f"rollout={list(rollout_spec.shape)}, train={list(train_spec.shape)}"
            )
            continue
        if rollout_spec.axis is not train_spec.axis:
            artifact_errors.append(
                f"axis mismatch for tensor {name!r}: "
                f"rollout={rollout_spec.axis.value!r}, train={train_spec.axis.value!r}"
            )
            continue
        coordinate_errors = _static_coordinate_errors(rollout_spec, train_spec)
        if coordinate_errors:
            artifact_errors.extend(coordinate_errors)
            continue
        if rollout_spec.state_kind is not train_spec.state_kind:
            artifact_errors.append(
                f"state_kind mismatch for tensor {name!r}: "
                f"rollout={rollout_spec.state_kind.value!r}, "
                f"train={train_spec.state_kind.value!r}"
            )
            continue
        if rollout_spec.operator != train_spec.operator:
            artifact_errors.append(
                f"operator binding mismatch for tensor {name!r}: "
                f"rollout={rollout_spec.operator!r}, train={train_spec.operator!r}"
            )
            continue
        if rollout_spec.dtype not in _SUPPORTED_CAPTURE_DTYPES:
            artifact_errors.append(f"unsupported dtype {rollout_spec.dtype!r} for tensor {name!r}")
            continue
        try:
            rollout_tensor = reconstruct_tensor(
                rollout_spec,
                rollout_manifest.topology,
                rollout_loaded.bundle.tensors,
            )
            train_tensor = reconstruct_tensor(
                train_spec,
                train_manifest.topology,
                train_loaded.bundle.tensors,
            )
        except Exception as exc:
            artifact_errors.append(f"failed to reconstruct tensor {name!r}: {exc}")
            continue
        if rollout_spec.dtype in _FLOATING_CAPTURE_DTYPES:
            rollout_finite = bool(torch.isfinite(rollout_tensor).all().item())
            train_finite = bool(torch.isfinite(train_tensor).all().item())
            if not rollout_finite or not train_finite:
                artifact_errors.append(
                    f"non-finite value in tensor {name!r}: "
                    f"rollout_finite={rollout_finite}, train_finite={train_finite}"
                )
                continue
        try:
            count, candidate_key, candidate = _first_mismatch_for_tensor(
                rollout_spec,
                train_spec,
                rollout_tensor,
                train_tensor,
                rollout_manifest.workload,
                rollout_operators,
                train_operators,
            )
        except Exception as exc:
            artifact_errors.append(f"failed to compare tensor {name!r}: {exc}")
            continue
        tensor_summary["mismatch_count"] = count
        tensor_summary["passed"] = count == 0
        mismatch_count += count
        if candidate_key is not None and (best_key is None or candidate_key < best_key):
            best_key = candidate_key
            best_candidate = candidate

    report["artifact_errors"] = artifact_errors
    report["mismatch_count"] = mismatch_count
    if artifact_errors:
        report["status"] = CompareStatus.INVALID.value
        return report
    if best_candidate is not None:
        report.update(best_candidate)
        report["status"] = CompareStatus.MISMATCH.value
        report["passed"] = False
        return report
    report["status"] = CompareStatus.PASS.value
    report["passed"] = True
    return report


__all__ = [
    "compare_captures",
    "raw_bit_mismatch_mask",
    "raw_bit_view",
]
