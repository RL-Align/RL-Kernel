# SPDX-License-Identifier: Apache-2.0
"""QW4-02 operator trace provenance, canonical row hashing, and drift comparison."""

from __future__ import annotations

import ctypes
import json
import re
import sys
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum
from hashlib import sha256
from math import prod
from typing import Any

import torch

from rl_engine.models.qwen4.trace_topology import (
    FULL_NUM_LAYERS,
    LAYER_REQUIRED_STATE_HASHES,
    LayerType,
    OpName,
    TensorRole,
    TraceSite,
    causal_site_sort_key,
    coerce_layer_type,
    coerce_op_name,
    coerce_tensor_role,
    state_hash_rules,
    validate_layer_site,
    validate_num_layers,
    validate_precision_dtypes,
)
from rl_engine.runtime.provenance.identity import stable_operator_path

HEADER_CONTRACT_FIELDS: tuple[str, ...] = (
    "checkpoint_revision",
    "weight_hash",
    "weight_version",
    "num_layers",
    "quant_scale_rounding_id",
    "gdn_state_dtype",
    "qsa_indexer_dtype",
    "ple_dtype",
)
HEADER_ANNOTATION_FIELDS: tuple[str, ...] = (
    "accumulator_dtype",
    "requested_backend",
    "actual_backend",
    "kernel_schedule_id",
    "ple_placement",
    "split_policy",
    "topology",
    "fallback_state",
)
RECORD_NUMERIC_FIELDS: tuple[str, ...] = (
    "tensor_hash",
    "weight_hash",
    "route_replay_hash",
    "qsa_selected_block_hash",
    "kv_fp4_scale_hash",
    "gdn_state_hash",
    "ple_conv_state_hash",
)
RECORD_ANNOTATION_FIELDS: tuple[str, ...] = (
    "requested_backend",
    "actual_backend",
    "kernel_id",
    "fallback_used",
    "accumulation_dtype",
    "schedule_id",
    "split_policy",
)
AUTO_BACKEND_REQUESTS: frozenset[str] = frozenset({"auto", "default"})
DISALLOWED_ACTUAL_BACKENDS: frozenset[str] = frozenset({"fallback"})
_WILDCARD_ALLOWLIST_KEYS: frozenset[str] = frozenset({"*", "default"})
_VALID_ALLOWLIST_STR_KEYS: frozenset[str] = (
    _WILDCARD_ALLOWLIST_KEYS
    | frozenset(op.value for op in OpName)
    | frozenset(kind.value for kind in LayerType)
)

AlignmentKey = tuple[str, int, TraceSite]
BackendAllowlist = Collection[str] | Mapping[str | OpName | LayerType, Collection[str]] | None


def _digest(value: Any, name: str) -> None:
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError(f"{name}: expected lowercase SHA256 hex")


def _strings(obj: object, names: tuple[str, ...]) -> None:
    for name in names:
        value = getattr(obj, name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name}: expected a non-empty identifier")


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _resolve_dtype(dtype: torch.dtype | str) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    if isinstance(dtype, str):
        normalized = dtype.removeprefix("torch.")
        resolved = getattr(torch, normalized, None)
        if isinstance(resolved, torch.dtype):
            return resolved
    raise ValueError(f"contract_dtype: unsupported dtype {dtype!r}")


def resolve_kernel_id(operator_or_id: object) -> str:
    """Resolve an operator instance via runtime.provenance.identity or accept an ID string."""
    if isinstance(operator_or_id, str):
        if not operator_or_id.strip():
            raise ValueError("kernel_id: expected a non-empty identifier")
        return operator_or_id
    if operator_or_id is None or isinstance(
        operator_or_id, (bool, int, float, bytes, dict, list, tuple, set, type)
    ):
        raise ValueError("kernel_id: expected a non-empty identifier or operator instance")
    return str(stable_operator_path(operator_or_id))


def hash_tensor(tensor: torch.Tensor) -> str:
    """Hash logical values in row-major order, preserving dtype, shape and scalar bits."""
    if not isinstance(tensor, torch.Tensor):
        raise ValueError("tensor: expected a torch.Tensor")
    x = tensor.detach().cpu()
    metadata: list[Any] = [str(x.dtype), list(x.shape)]
    if x.layout != torch.strided:
        x = x.to_dense()
    if x.is_quantized:
        # Equal integer codes with different quantizers need distinct fingerprints.
        metadata.append(str(x.qscheme()))
        if x.qscheme() in (torch.per_tensor_affine, torch.per_tensor_symmetric):
            metadata.extend([x.q_scale(), x.q_zero_point()])
        else:
            metadata.extend(
                [
                    x.q_per_channel_axis(),
                    hash_tensor(x.q_per_channel_scales()),
                    hash_tensor(x.q_per_channel_zero_points()),
                ]
            )
        x = x.int_repr()
    x = x.resolve_conj().resolve_neg().contiguous().reshape(-1)
    digest = sha256(_json(metadata).encode() + b"\0")
    if x.numel() != 0:
        # A one-element strided slice counts as contiguous even with a non-unit stride.
        if x.stride(0) != 1:
            x = x.clone(memory_format=torch.contiguous_format)
        raw = x.view(torch.uint8)
        if sys.byteorder == "big" and x.element_size() > 1:
            # Complex numbers store two adjacent real scalars, each with its own byte order.
            width = x.element_size() // (2 if x.is_complex() else 1)
            raw = raw.reshape(-1, width).flip([1]).reshape(-1)
        try:
            payload = raw.numpy().tobytes()
        except RuntimeError:
            payload = ctypes.string_at(raw.data_ptr(), raw.numel())
        digest.update(payload)
    return digest.hexdigest()


def hash_canonical_row(
    row: torch.Tensor,
    *,
    contract_dtype: torch.dtype | str | None = None,
    logical_shape: Sequence[int] | None = None,
) -> str:
    """Hash one logical unsharded row under an exact contract dtype (never silently casts)."""
    if not isinstance(row, torch.Tensor):
        raise ValueError("row: expected a torch.Tensor")
    if contract_dtype is not None:
        expected_dtype = _resolve_dtype(contract_dtype)
        if row.dtype != expected_dtype:
            raise ValueError(f"contract_dtype mismatch: expected {expected_dtype}, got {row.dtype}")
    if logical_shape is not None and list(row.shape) != list(logical_shape):
        raise ValueError(
            f"logical_shape mismatch: expected {list(logical_shape)}, got {list(row.shape)}"
        )
    return hash_tensor(row)


def hash_token_rows(
    tensor: torch.Tensor,
    *,
    contract_dtype: torch.dtype | str | None = None,
    active_mask: torch.Tensor | Sequence[Any] | None = None,
    row_ndim: int = 1,
    head_first: bool = False,
) -> list[str]:
    """Hash active per-token rows across [B, T, ...] and ragged [T, ...], omitting padding.

    When ``head_first=True``, expects ``[..., num_heads, T, head_dim]`` with ``row_ndim=2``
    and transposes to canonical HF head order ``[..., T, num_heads, head_dim]`` before hashing.
    """
    if not isinstance(tensor, torch.Tensor):
        raise ValueError("tensor: expected a torch.Tensor")
    if type(row_ndim) is not int or row_ndim <= 0:
        raise ValueError("row_ndim: expected a positive integer")
    if type(head_first) is not bool:
        raise ValueError("head_first: expected a boolean")
    if head_first:
        if row_ndim != 2 or tensor.ndim < 3:
            raise ValueError(
                "head_first=True requires row_ndim=2 and tensor.ndim >= 3 "
                "([..., num_heads, T, head_dim])"
            )
        tensor = tensor.transpose(-3, -2)
    if tensor.ndim < row_ndim + 1:
        raise ValueError(
            f"tensor.ndim ({tensor.ndim}) must be at least row_ndim + 1 ({row_ndim + 1})"
        )
    expected_dtype = None if contract_dtype is None else _resolve_dtype(contract_dtype)
    if expected_dtype is not None and tensor.dtype != expected_dtype:
        raise ValueError(f"contract_dtype mismatch: expected {expected_dtype}, got {tensor.dtype}")

    leading_shape = tuple(tensor.shape[:-row_ndim])
    row_shape = tuple(tensor.shape[-row_ndim:])
    total_rows = prod(leading_shape)
    rows = tensor.detach().cpu().contiguous().reshape(total_rows, *row_shape)

    if active_mask is not None:
        mask = torch.as_tensor(active_mask).detach().cpu()
        if tuple(mask.shape) != leading_shape:
            raise ValueError(
                f"active_mask shape {tuple(mask.shape)} != leading shape {leading_shape}"
            )
        if mask.dtype != torch.bool and not ((mask == 0) | (mask == 1)).all():
            raise ValueError("active_mask must contain only booleans or 0/1 values")
        rows = rows[mask.bool().reshape(-1)]

    return [hash_tensor(rows[idx]) for idx in range(rows.shape[0])]


def gather_and_hash_token_rows(
    shards: Sequence[torch.Tensor],
    *,
    shard_dim: int | None = None,
    contract_dtype: torch.dtype | str | None = None,
    active_mask: torch.Tensor | Sequence[Any] | None = None,
    row_ndim: int = 1,
    head_first: bool = False,
) -> list[str]:
    """Gather TP/EP shards into unsharded logical layout and hash each active token row.

    When ``shard_dim`` is omitted, defaults to ``-3`` (``num_heads``) for ``head_first=True``
    and ``-2`` for ``head_first=False``.
    """
    if isinstance(shards, torch.Tensor) or not isinstance(shards, Sequence) or not shards:
        raise ValueError("shards: expected a non-empty sequence of torch.Tensor shards")
    if type(head_first) is not bool:
        raise ValueError("head_first: expected a boolean")
    resolved_dim = (-3 if head_first else -2) if shard_dim is None else shard_dim
    if type(resolved_dim) is not int:
        raise ValueError("shard_dim: expected an integer")
    first = shards[0]
    if not isinstance(first, torch.Tensor):
        raise ValueError("shards[0]: expected a torch.Tensor")
    ndim = first.ndim
    if not -ndim <= resolved_dim < ndim:
        raise ValueError(f"shard_dim {resolved_dim} out of range for ndim={ndim}")
    norm_dim = resolved_dim if resolved_dim >= 0 else ndim + resolved_dim
    cpu_shards: list[torch.Tensor] = []
    for idx, shard in enumerate(shards):
        if not isinstance(shard, torch.Tensor):
            raise ValueError(f"shards[{idx}]: expected a torch.Tensor")
        if shard.ndim != ndim or shard.dtype != first.dtype:
            raise ValueError(f"shards[{idx}]: ndim/dtype mismatch with shards[0]")
        for axis in range(ndim):
            if axis != norm_dim and shard.shape[axis] != first.shape[axis]:
                raise ValueError(f"shards[{idx}]: non-shard dimension {axis} mismatch")
        cpu_shards.append(shard.detach().cpu())
    gathered = torch.cat(cpu_shards, dim=norm_dim)
    return hash_token_rows(
        gathered,
        contract_dtype=contract_dtype,
        active_mask=active_mask,
        row_ndim=row_ndim,
        head_first=head_first,
    )


def combine_shard_hashes(
    shard_hashes: Sequence[str],
    *,
    axis: str = "logical",
    num_shards: int | None = None,
) -> str:
    """Combine per-shard SHA256 digests in fixed logical order."""
    if not isinstance(axis, str) or not axis.strip():
        raise ValueError("axis: expected a non-empty identifier")
    if isinstance(shard_hashes, (str, bytes)) or not isinstance(shard_hashes, Sequence):
        raise ValueError("shard_hashes: expected a non-empty sequence of SHA256 digests")
    if not shard_hashes:
        raise ValueError("shard_hashes: expected at least one shard digest")
    if num_shards is not None and (type(num_shards) is not int or num_shards != len(shard_hashes)):
        raise ValueError(f"num_shards mismatch: expected {num_shards!r}, got {len(shard_hashes)}")
    validated: list[str] = []
    for idx, value in enumerate(shard_hashes):
        _digest(value, f"shard_hashes[{idx}]")
        validated.append(value)
    envelope = ["shard_combine_v1", axis, len(validated), validated]
    return sha256(_json(envelope).encode()).hexdigest()


@dataclass(frozen=True)
class Topology:
    fsdp: int
    ep: int
    sp: int
    ple_parallel: int
    tp: int

    def __post_init__(self) -> None:
        for name, degree in asdict(self).items():
            if type(degree) is not int or degree <= 0:
                raise ValueError(f"topology.{name}: expected a positive integer")


@dataclass(frozen=True)
class RuntimeProvenance:
    checkpoint_revision: str
    weight_hash: str
    requested_backend: str
    actual_backend: str
    kernel_schedule_id: str
    accumulator_dtype: str
    quant_scale_rounding_id: str
    gdn_state_dtype: str
    qsa_indexer_dtype: str
    ple_placement: str
    ple_dtype: str
    split_policy: str
    topology: Topology
    fallback_state: bool
    weight_version: int | str = 0
    num_layers: int = FULL_NUM_LAYERS

    def __post_init__(self) -> None:
        _strings(
            self,
            (
                "checkpoint_revision",
                "requested_backend",
                "actual_backend",
                "kernel_schedule_id",
                "accumulator_dtype",
                "quant_scale_rounding_id",
                "ple_placement",
                "split_policy",
            ),
        )
        _digest(self.weight_hash, "weight_hash")
        validate_precision_dtypes(self.gdn_state_dtype, self.qsa_indexer_dtype, self.ple_dtype)
        if not isinstance(self.topology, Topology):
            raise ValueError("topology must be a Topology")
        if type(self.fallback_state) is not bool:
            raise ValueError("fallback_state must be boolean")
        wv = self.weight_version
        if type(wv) is int:
            if wv < 0:
                raise ValueError("weight_version: expected a non-negative int or non-empty str")
        elif isinstance(wv, str):
            if not wv.strip():
                raise ValueError("weight_version: expected a non-negative int or non-empty str")
        else:
            raise ValueError("weight_version: expected a non-negative int or non-empty str")
        validate_num_layers(self.num_layers)


@dataclass(frozen=True)
class OperatorTraceRecord:
    layer_id: int
    layer_type: LayerType | str
    sublayer: OpName | str
    hc_stream: int | None
    tensor_role: TensorRole | str
    requested_backend: str
    actual_backend: str
    kernel_id: str
    fallback_used: bool
    accumulation_dtype: str
    schedule_id: str
    split_policy: str
    tensor_hash: str
    weight_hash: str
    route_replay_hash: str | None = None
    qsa_selected_block_hash: str | None = None
    kv_fp4_scale_hash: str | None = None
    gdn_state_hash: str | None = None
    ple_conv_state_hash: str | None = None
    request_id: str = "default"
    logical_position: int = 0
    is_padding: bool = False

    @property
    def op_name(self) -> OpName:
        assert isinstance(self.sublayer, OpName)
        return self.sublayer

    @property
    def site(self) -> TraceSite:
        assert isinstance(self.layer_type, LayerType)
        assert isinstance(self.sublayer, OpName)
        assert isinstance(self.tensor_role, TensorRole)
        return TraceSite(
            layer_id=self.layer_id,
            op_name=self.sublayer,
            tensor_role=self.tensor_role,
            layer_type=self.layer_type,
            hc_stream=self.hc_stream,
        )

    @property
    def alignment_key(self) -> AlignmentKey:
        return (self.request_id, self.logical_position, self.site)

    @property
    def key(self) -> tuple[Any, ...]:
        return (
            self.layer_id,
            self.layer_type,
            self.sublayer,
            self.hc_stream,
            self.tensor_role,
        )

    @property
    def annotations(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in RECORD_ANNOTATION_FIELDS}

    def __post_init__(self) -> None:
        _strings(
            self,
            (
                "requested_backend",
                "actual_backend",
                "kernel_id",
                "accumulation_dtype",
                "schedule_id",
                "split_policy",
                "request_id",
            ),
        )
        kind = coerce_layer_type(self.layer_type)
        op = coerce_op_name(self.sublayer)
        role = coerce_tensor_role(self.tensor_role)
        object.__setattr__(self, "layer_type", kind)
        object.__setattr__(self, "sublayer", op)
        object.__setattr__(self, "tensor_role", role)

        if type(self.logical_position) is not int or self.logical_position < 0:
            raise ValueError("logical_position: expected a non-negative integer")
        if type(self.is_padding) is not bool:
            raise ValueError("is_padding: expected a boolean")
        if self.is_padding:
            raise ValueError("padding records are forbidden in OperatorTraceRecord")

        validate_layer_site(self.layer_id, kind, op, self.hc_stream, num_layers=None)

        if type(self.fallback_used) is not bool:
            raise ValueError("fallback_used must be boolean")
        _digest(self.tensor_hash, "tensor_hash")
        _digest(self.weight_hash, "weight_hash")
        # Require a digest where the state is observed; earlier projections may not have it yet.
        for name, applicable, required in state_hash_rules(kind, op):
            value = getattr(self, name)
            if value is not None and not applicable:
                raise ValueError(f"{name} forbidden at {self.key}")
            if required or value is not None:
                _digest(value, name)


@dataclass(frozen=True)
class OperatorTrace:
    header: RuntimeProvenance
    records: tuple[OperatorTraceRecord, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.header, RuntimeProvenance):
            raise ValueError("invalid provenance header")
        if not isinstance(self.records, tuple) or not self.records:
            raise ValueError("records must be a non-empty ordered tuple")
        seen_keys: set[AlignmentKey] = set()
        for row in self.records:
            if not isinstance(row, OperatorTraceRecord):
                raise ValueError("invalid operator record")
            assert isinstance(row.layer_type, LayerType)
            assert isinstance(row.sublayer, OpName)
            validate_layer_site(
                row.layer_id,
                row.layer_type,
                row.sublayer,
                row.hc_stream,
                num_layers=self.header.num_layers,
            )
            align_key = row.alignment_key
            if align_key in seen_keys:
                raise ValueError(f"duplicate alignment_key in trace: {align_key!r}")
            seen_keys.add(align_key)

    def to_json(self) -> str:
        payload = asdict(self)
        return _json({"payload": payload, "sha256": sha256(_json(payload).encode()).hexdigest()})

    @classmethod
    def from_json(cls, data: str, *, expected_sha256: str | None = None) -> OperatorTrace:
        """An independently retained payload digest also detects a replaced envelope."""
        if not isinstance(data, str):
            raise ValueError("trace JSON must be a string")
        if expected_sha256 is not None:
            _digest(expected_sha256, "expected_sha256")
        try:
            envelope = json.loads(data)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid trace JSON: {exc}") from exc
        if (
            not isinstance(envelope, dict)
            or set(envelope) != {"payload", "sha256"}
            or not isinstance(envelope["payload"], dict)
            or not isinstance(envelope["sha256"], str)
        ):
            raise ValueError("invalid trace envelope")
        payload = envelope["payload"]
        digest = sha256(_json(payload).encode()).hexdigest()
        if envelope["sha256"] != digest or expected_sha256 not in (None, digest):
            raise ValueError("trace SHA256 mismatch")
        if (
            set(payload) != {"header", "records"}
            or not isinstance(payload["header"], dict)
            or not isinstance(payload["records"], list)
            or not all(isinstance(row, dict) for row in payload["records"])
        ):
            raise ValueError("invalid trace payload")
        header = dict(payload["header"])
        if not isinstance(header.get("topology"), dict):
            raise ValueError("invalid trace topology")
        try:
            header["topology"] = Topology(**header["topology"])
            return cls(
                RuntimeProvenance(**header),
                tuple(OperatorTraceRecord(**row) for row in payload["records"]),
            )
        except (KeyError, TypeError) as exc:
            raise ValueError(f"invalid trace schema: {exc}") from exc


@dataclass(frozen=True)
class PolicyViolation:
    side: str
    scope: str
    code: str
    detail: str
    alignment_key: AlignmentKey | None = None
    layer_id: int | None = None
    layer_type: LayerType | None = None


def _as_backend_set(values: Any) -> set[str]:
    if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Collection):
        raise ValueError("allowed_backends entries must be collections of backend names")
    out: set[str] = set()
    for item in values:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("allowed_backends entries must contain non-empty backend names")
        out.add(item)
    if not out:
        raise ValueError("allowed_backends entries must not be empty")
    return out


def _validate_allowed_backends(
    allowed_backends: BackendAllowlist,
) -> set[str] | dict[str, set[str]] | None:
    if allowed_backends is None:
        return None
    if isinstance(allowed_backends, Mapping):
        if not allowed_backends:
            raise ValueError("allowed_backends mapping must not be empty")
        normalized: dict[str, set[str]] = {}
        for raw_key, raw_values in allowed_backends.items():
            if isinstance(raw_key, (OpName, LayerType)):
                key = raw_key.value
            elif (
                not isinstance(raw_key, Enum)
                and isinstance(raw_key, str)
                and raw_key in _VALID_ALLOWLIST_STR_KEYS
            ):
                key = "*" if raw_key == "default" else raw_key
            else:
                raise ValueError(f"allowed_backends: unknown key {raw_key!r}")
            backends = _as_backend_set(raw_values)
            if key in normalized and normalized[key] != backends:
                raise ValueError(f"allowed_backends: conflicting entries for key {key!r}")
            normalized[key] = backends
        return normalized
    return _as_backend_set(allowed_backends)


def _resolve_allowed_backends(
    validated_allowlist: set[str] | dict[str, set[str]] | None,
    *,
    op_name: OpName | None = None,
    layer_type: LayerType | None = None,
) -> set[str] | None:
    if validated_allowlist is None:
        return None
    if isinstance(validated_allowlist, set):
        return validated_allowlist
    if op_name is None and layer_type is None:
        # Header-level check: prefer wildcard fallback, else union of declared allowlists.
        if "*" in validated_allowlist:
            return validated_allowlist["*"]
        return set().union(*validated_allowlist.values())
    for candidate in (
        op_name.value if op_name is not None else None,
        layer_type.value if layer_type is not None else None,
        "*",
    ):
        if candidate is not None and candidate in validated_allowlist:
            return validated_allowlist[candidate]
    # Fail closed when a partial Mapping omits '*' and leaves an observed site uncovered.
    return set()


def collect_policy_violations(
    trace: OperatorTrace,
    *,
    side: str = "trace",
    allowed_backends: BackendAllowlist = None,
    require_layer_state_coverage: bool = True,
) -> tuple[PolicyViolation, ...]:
    """Collect strict provenance policy violations without mutating or raising."""
    if not isinstance(trace, OperatorTrace):
        raise ValueError("trace must be an OperatorTrace")
    validated_allowlist = _validate_allowed_backends(allowed_backends)
    violations: list[PolicyViolation] = []
    header = trace.header
    if header.fallback_state:
        violations.append(
            PolicyViolation(
                side=side,
                scope="header",
                code="fallback_used",
                detail="header.fallback_state",
            )
        )
    if (
        header.requested_backend not in AUTO_BACKEND_REQUESTS
        and header.requested_backend != header.actual_backend
    ):
        violations.append(
            PolicyViolation(
                side=side,
                scope="header",
                code="backend_substitution",
                detail=f"header backend: {header.requested_backend} -> {header.actual_backend}",
            )
        )
    header_allowlist = _resolve_allowed_backends(validated_allowlist)
    if header.actual_backend in DISALLOWED_ACTUAL_BACKENDS or (
        header_allowlist is not None and header.actual_backend not in header_allowlist
    ):
        violations.append(
            PolicyViolation(
                side=side,
                scope="header",
                code="backend_not_allowed",
                detail=f"header actual_backend not allowed: {header.actual_backend!r}",
            )
        )

    layer_states: dict[tuple[str, LayerType, int], set[str]] = {}
    for index, record in enumerate(trace.records):
        assert isinstance(record.layer_type, LayerType)
        assert isinstance(record.sublayer, OpName)
        if record.fallback_used:
            violations.append(
                PolicyViolation(
                    side=side,
                    scope="record",
                    code="fallback_used",
                    detail=f"record[{index}].fallback_used",
                    alignment_key=record.alignment_key,
                    layer_id=record.layer_id,
                    layer_type=record.layer_type,
                )
            )
        if (
            record.requested_backend not in AUTO_BACKEND_REQUESTS
            and record.requested_backend != record.actual_backend
        ):
            violations.append(
                PolicyViolation(
                    side=side,
                    scope="record",
                    code="backend_substitution",
                    detail=(
                        f"record[{index}] backend: "
                        f"{record.requested_backend} -> {record.actual_backend}"
                    ),
                    alignment_key=record.alignment_key,
                    layer_id=record.layer_id,
                    layer_type=record.layer_type,
                )
            )
        rec_allowlist = _resolve_allowed_backends(
            validated_allowlist, op_name=record.sublayer, layer_type=record.layer_type
        )
        if record.actual_backend in DISALLOWED_ACTUAL_BACKENDS or (
            rec_allowlist is not None and record.actual_backend not in rec_allowlist
        ):
            violations.append(
                PolicyViolation(
                    side=side,
                    scope="record",
                    code="backend_not_allowed",
                    detail=f"record[{index}] actual_backend not allowed: {record.actual_backend!r}",
                    alignment_key=record.alignment_key,
                    layer_id=record.layer_id,
                    layer_type=record.layer_type,
                )
            )
        if record.layer_type in LAYER_REQUIRED_STATE_HASHES:
            bucket_key = (record.request_id, record.layer_type, record.layer_id)
            present = layer_states.setdefault(bucket_key, set())
            for field_name in LAYER_REQUIRED_STATE_HASHES[record.layer_type]:
                if getattr(record, field_name) is not None:
                    present.add(field_name)

    if require_layer_state_coverage:
        for (req_id, layer_type, layer_id), present in sorted(
            layer_states.items(),
            key=lambda item: (item[0][2], item[0][1].value, item[0][0]),
        ):
            missing = [
                name for name in LAYER_REQUIRED_STATE_HASHES[layer_type] if name not in present
            ]
            if missing:
                violations.append(
                    PolicyViolation(
                        side=side,
                        scope="layer",
                        code="missing_layer_state_hash",
                        detail=(
                            f"layer {layer_id} ({layer_type.value}) for request {req_id!r} "
                            f"missing required state hashes: {missing}"
                        ),
                        layer_id=layer_id,
                        layer_type=layer_type,
                    )
                )

    return tuple(violations)


def assert_strict_provenance(
    trace: OperatorTrace,
    *,
    allowed_backends: BackendAllowlist = None,
    require_layer_state_coverage: bool = True,
) -> None:
    """Reject fallback, disallowed backend substitution, and incomplete layer state coverage."""
    violations = collect_policy_violations(
        trace,
        side="trace",
        allowed_backends=allowed_backends,
        require_layer_state_coverage=require_layer_state_coverage,
    )
    if violations:
        raise ValueError("; ".join(v.detail for v in violations))


@dataclass(frozen=True)
class TraceComparison:
    aligned: bool
    index: int | None = None
    train_key: tuple[Any, ...] | None = None
    rollout_key: tuple[Any, ...] | None = None
    differences: tuple[str, ...] = ()
    has_drift: bool = False
    has_policy_violation: bool = False
    first_drift_key: AlignmentKey | None = None
    policy_violations: tuple[PolicyViolation, ...] = ()
    annotations: dict[str, Any] = field(default_factory=dict)


def _contract_values_equal(left: Any, right: Any) -> bool:
    return type(left) is type(right) and bool(left == right)


def compare_traces(
    train: OperatorTrace,
    rollout: OperatorTrace,
    *,
    strict: bool = True,
    allowed_backends: BackendAllowlist = None,
    require_layer_state_coverage: bool = True,
) -> TraceComparison:
    """Align by (request_id, logical_position, site) in causal order, separating drift/policy."""
    if not isinstance(train, OperatorTrace) or not isinstance(rollout, OperatorTrace):
        raise ValueError("compare_traces expects two OperatorTrace instances")

    policy_violations: tuple[PolicyViolation, ...] = ()
    if strict:
        policy_violations = collect_policy_violations(
            train,
            side="train",
            allowed_backends=allowed_backends,
            require_layer_state_coverage=require_layer_state_coverage,
        ) + collect_policy_violations(
            rollout,
            side="rollout",
            allowed_backends=allowed_backends,
            require_layer_state_coverage=require_layer_state_coverage,
        )
    has_policy_violation = bool(policy_violations)

    header_annotations = {
        name: {"train": getattr(train.header, name), "rollout": getattr(rollout.header, name)}
        for name in HEADER_ANNOTATION_FIELDS
        if getattr(train.header, name) != getattr(rollout.header, name)
    }
    annotations: dict[str, Any] = {}
    if header_annotations:
        annotations["header"] = header_annotations

    header_diffs = tuple(
        f"header.{name}"
        for name in HEADER_CONTRACT_FIELDS
        if not _contract_values_equal(getattr(train.header, name), getattr(rollout.header, name))
    )
    if header_diffs:
        return TraceComparison(
            aligned=False,
            differences=header_diffs,
            has_drift=True,
            has_policy_violation=has_policy_violation,
            policy_violations=policy_violations,
            annotations=annotations,
        )

    train_map = {rec.alignment_key: rec for rec in train.records}
    rollout_map = {rec.alignment_key: rec for rec in rollout.records}
    ordered_keys = sorted(
        train_map.keys() | rollout_map.keys(),
        key=lambda k: causal_site_sort_key(k[0], k[1], k[2]),
    )

    first_drift_idx: int | None = None
    first_drift_key: AlignmentKey | None = None
    first_train_key: tuple[Any, ...] | None = None
    first_rollout_key: tuple[Any, ...] | None = None
    first_diffs: tuple[str, ...] = ()
    site_annotations: list[dict[str, Any]] = []

    for index, key in enumerate(ordered_keys):
        left = train_map.get(key)
        right = rollout_map.get(key)
        if left is None or right is None:
            if first_drift_key is None:
                first_drift_idx = index
                first_drift_key = key
                first_train_key = left.key if left is not None else None
                first_rollout_key = right.key if right is not None else None
                first_diffs = ("missing_in_train",) if left is None else ("missing_in_rollout",)
            continue

        exec_diff = {
            name: {"train": getattr(left, name), "rollout": getattr(right, name)}
            for name in RECORD_ANNOTATION_FIELDS
            if getattr(left, name) != getattr(right, name)
        }
        if exec_diff:
            site_annotations.append({"alignment_key": key, **exec_diff})

        numeric_diffs = tuple(
            name for name in RECORD_NUMERIC_FIELDS if getattr(left, name) != getattr(right, name)
        )
        if numeric_diffs and first_drift_key is None:
            first_drift_idx = index
            first_drift_key = key
            first_train_key = left.key
            first_rollout_key = right.key
            first_diffs = numeric_diffs
            annotations["first_drift_site"] = {
                "train": left.annotations,
                "rollout": right.annotations,
            }

    if site_annotations:
        annotations["records"] = site_annotations

    has_drift = first_drift_key is not None
    aligned = (not has_drift) and (not has_policy_violation)
    return TraceComparison(
        aligned=aligned,
        index=first_drift_idx,
        train_key=first_train_key,
        rollout_key=first_rollout_key,
        differences=first_diffs,
        has_drift=has_drift,
        has_policy_violation=has_policy_violation,
        first_drift_key=first_drift_key,
        policy_violations=policy_violations,
        annotations=annotations,
    )


__all__ = [
    "AUTO_BACKEND_REQUESTS",
    "DISALLOWED_ACTUAL_BACKENDS",
    "FULL_NUM_LAYERS",
    "HEADER_ANNOTATION_FIELDS",
    "HEADER_CONTRACT_FIELDS",
    "LAYER_REQUIRED_STATE_HASHES",
    "RECORD_ANNOTATION_FIELDS",
    "RECORD_NUMERIC_FIELDS",
    "AlignmentKey",
    "LayerType",
    "OpName",
    "OperatorTrace",
    "OperatorTraceRecord",
    "PolicyViolation",
    "RuntimeProvenance",
    "TensorRole",
    "Topology",
    "TraceComparison",
    "TraceSite",
    "assert_strict_provenance",
    "causal_site_sort_key",
    "collect_policy_violations",
    "combine_shard_hashes",
    "compare_traces",
    "gather_and_hash_token_rows",
    "hash_canonical_row",
    "hash_tensor",
    "hash_token_rows",
    "resolve_kernel_id",
]
