# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Direct safetensors loading and logical Preview weight mapping (RFC #1114 row 17).

MAGI-2 Preview ships a HuggingFace-style safetensors directory: one index JSON and 56
shards holding the full unsharded weights. This module reads that layout directly,
without conversion, and maps stored tensors to the logical Preview weights:

- The canonical key/shape/dtype manifest comes from row 01
  (:class:`CheckpointIdentitySpec`); no second key list is maintained here.
- Tensors are read lazily from the shard that owns them. Optional row slices use
  ``safe_open(...).get_slice`` so expert-parallel callers can load only their rows
  without materializing the full tensor on host. Head ownership remains row 21.
- ``expert_bias`` is explicitly resolved from ``expert_bias_ema`` by default, matching
  the pinned official loader; ``router_bias_source="main"`` keeps the stored raw value.
  Hashes of stored tensors and hashes of derived logical weights are kept separate.
- Missing, duplicate, or incompatible tensors raise :class:`WeightLoadError` with
  structured issues. Stored keys the target model does not own are reported in
  ``skipped_keys`` (and optionally rejected).
- Tensor values and dtypes are never converted: shape/dtype mismatches are reported
  instead of cast.
- Payload hashes and ``metadata.total_size`` are not recomputed here. When corrupted
  files are a concern, run row 01's ``validate_local_checkpoint(..., hash_weights=True)``
  first.
"""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

import torch
from torch import Tensor

from .checkpoint_identity import CheckpointIdentitySpec, ValidationIssue, read_safetensors_header
from .evidence import tensor_digest

INDEX_NAME = "model.safetensors.index.json"
SINGLE_NAME = "model.safetensors"
ROUTER_BIAS_SOURCES = ("ema", "main")
ROUTER_BIAS_SUFFIX = ".moe_mlp.router.expert_bias"
ROUTER_BIAS_EMA_DERIVATION = "router_bias_ema"

_SHARD_NAME_RE = re.compile(r"^model-(\d{5})-of-(\d{5})\.safetensors$")
_DTYPE_BY_NAME: Mapping[str, torch.dtype | None] = MappingProxyType(
    {
        "BOOL": torch.bool,
        "U8": torch.uint8,
        "I8": torch.int8,
        "F8_E4M3": getattr(torch, "float8_e4m3fn", None),
        "F8_E5M2": getattr(torch, "float8_e5m2", None),
        "I16": torch.int16,
        "U16": getattr(torch, "uint16", None),
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "I32": torch.int32,
        "U32": getattr(torch, "uint32", None),
        "F32": torch.float32,
        "I64": torch.int64,
        "U64": getattr(torch, "uint64", None),
        "F64": torch.float64,
    }
)
_NAME_BY_DTYPE: Mapping[torch.dtype, str] = MappingProxyType(
    {dtype: name for name, dtype in _DTYPE_BY_NAME.items() if dtype is not None}
)
TensorSpec = tuple[torch.dtype, tuple[int, ...]]


class WeightLoadError(ValueError):
    """Actionable structured error raised while loading MAGI-2 safetensors weights."""

    def __init__(self, issues: Sequence[ValidationIssue]) -> None:
        self.issues = tuple(issues)
        summary = "; ".join(
            f"[{issue.code}] {issue.field}: {issue.message}" for issue in self.issues
        )
        super().__init__(f"MAGI-2 weight loading failed ({len(self.issues)}): {summary}")


@dataclass(frozen=True)
class WeightSource:
    """One logical weight and its stored safetensors source."""

    logical_key: str
    stored_key: str
    dtype: torch.dtype
    shape: tuple[int, ...]
    derivation: str | None = None


@dataclass(frozen=True)
class PreviewWeightMapping:
    """Logical Preview weights resolved against the pinned row 01 manifest."""

    router_bias_source: str
    entries: Mapping[str, WeightSource]
    stored_keys: frozenset[str]
    logical_keys: frozenset[str]
    derived_keys: frozenset[str]

    @classmethod
    def from_checkpoint_spec(
        cls,
        spec: CheckpointIdentitySpec | None = None,
        *,
        router_bias_source: str = "ema",
    ) -> "PreviewWeightMapping":
        if router_bias_source not in ROUTER_BIAS_SOURCES:
            raise ValueError(
                f"router_bias_source must be one of {ROUTER_BIAS_SOURCES}, "
                f"got {router_bias_source!r}"
            )
        active_spec = spec if spec is not None else CheckpointIdentitySpec()
        specs = _preview_tensor_specs(active_spec)
        entries: dict[str, WeightSource] = {}
        for logical_key in sorted(specs):
            dtype, shape = specs[logical_key]
            stored_key = logical_key
            derivation: str | None = None
            if router_bias_source == "ema" and logical_key.endswith(ROUTER_BIAS_SUFFIX):
                ema_key = logical_key + "_ema"
                if ema_key not in specs:
                    raise ValueError(
                        f"router_bias_source='ema' maps {logical_key!r} to {ema_key!r}, "
                        "but the EMA key is not in the expected manifest"
                    )
                if specs[ema_key] != (dtype, shape):
                    raise ValueError(
                        f"router bias spec mismatch between {logical_key!r} and {ema_key!r}"
                    )
                stored_key = ema_key
                derivation = ROUTER_BIAS_EMA_DERIVATION
            entries[logical_key] = WeightSource(
                logical_key=logical_key,
                stored_key=stored_key,
                dtype=dtype,
                shape=shape,
                derivation=derivation,
            )
        return cls(
            router_bias_source=router_bias_source,
            entries=MappingProxyType(entries),
            stored_keys=frozenset(specs),
            logical_keys=frozenset(entries),
            derived_keys=frozenset(
                key for key, entry in entries.items() if entry.derivation is not None
            ),
        )

    def resolve(self, logical_key: str) -> WeightSource:
        try:
            return self.entries[logical_key]
        except KeyError as exc:
            raise KeyError(f"unknown logical weight key {logical_key!r}") from exc


@dataclass(frozen=True)
class LoaderValidationReport:
    """Metadata validation result for a sharded safetensors checkpoint."""

    valid: bool
    issues: tuple[ValidationIssue, ...]
    indexed_keys: int
    indexed_shards: int
    verified_shards: int
    missing_keys: tuple[str, ...]
    unexpected_keys: tuple[str, ...]
    duplicate_keys: tuple[str, ...]
    incompatible_keys: tuple[str, ...]

    @property
    def skipped_keys(self) -> tuple[str, ...]:
        return self.unexpected_keys

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "indexed_keys": self.indexed_keys,
            "indexed_shards": self.indexed_shards,
            "verified_shards": self.verified_shards,
            "missing_keys": list(self.missing_keys),
            "unexpected_keys": list(self.unexpected_keys),
            "skipped_keys": list(self.skipped_keys),
            "duplicate_keys": list(self.duplicate_keys),
            "incompatible_keys": list(self.incompatible_keys),
            "issues": [issue.to_dict() for issue in self.issues],
        }


@dataclass(frozen=True)
class LoadedWeights:
    """Result of loading logical Preview weights without converting tensor values."""

    mapping: PreviewWeightMapping
    tensors: Mapping[str, Tensor]
    stored_hashes: Mapping[str, str]
    logical_hashes: Mapping[str, str]
    skipped_keys: tuple[str, ...]
    derived_keys: tuple[str, ...]
    issues: tuple[ValidationIssue, ...]
    validation: LoaderValidationReport

    @property
    def valid(self) -> bool:
        return not self.issues


def _torch_dtype_from_name(name: str) -> torch.dtype:
    if name not in _DTYPE_BY_NAME or _DTYPE_BY_NAME[name] is None:
        raise ValueError(f"unsupported safetensors dtype {name!r}")
    return _DTYPE_BY_NAME[name]


def _normalize_spec(spec: Any, key: str) -> TensorSpec:
    if not isinstance(spec, (tuple, list)) or len(spec) != 2:
        raise ValueError(f"tensor spec for {key!r} must be (dtype, shape)")
    dtype_token, shape = spec
    if isinstance(dtype_token, torch.dtype):
        dtype = dtype_token
    elif isinstance(dtype_token, str):
        dtype = _torch_dtype_from_name(dtype_token)
    else:
        raise ValueError(f"unsupported dtype token for {key!r}: {dtype_token!r}")
    if not isinstance(shape, (tuple, list)) or not all(
        isinstance(dim, int) and not isinstance(dim, bool) and dim >= 0 for dim in shape
    ):
        raise ValueError(f"shape for {key!r} must be a tuple of non-negative ints")
    return dtype, tuple(int(dim) for dim in shape)


def _preview_tensor_specs(spec: CheckpointIdentitySpec) -> dict[str, TensorSpec]:
    out: dict[str, TensorSpec] = {}
    for key in sorted(spec.expected_preview_keys()):
        raw = spec.expected_preview_tensor_spec(key)
        if raw is None:
            raise ValueError(f"row 01 manifest has no tensor spec for expected key {key!r}")
        out[key] = _normalize_spec(raw, key)
    return out


def _is_safe_relative_shard_name(shard: object) -> bool:
    if not isinstance(shard, str) or not shard or shard.startswith("/") or "\\" in shard:
        return False
    path = PurePosixPath(shard)
    return bool(path.parts) and all(part not in ("", ".", "..") for part in path.parts)


def _read_index_with_duplicate_detection(
    path: Path,
) -> tuple[Any, tuple[str, ...]]:
    duplicates: list[str] = []

    def _object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in pairs:
            if key in out:
                duplicates.append(key)
            out[key] = value
        return out

    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise WeightLoadError(
            [ValidationIssue("unreadable_weight_index", str(path), f"failed to read index: {exc}")]
        ) from exc
    try:
        text = raw.decode("utf-8")
        data = json.loads(text, object_pairs_hook=_object_pairs)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise WeightLoadError(
            [
                ValidationIssue(
                    "invalid_weight_index_json",
                    str(path),
                    f"index is not valid UTF-8 JSON: {exc}",
                )
            ]
        ) from exc
    return data, tuple(sorted(set(duplicates)))


def _normalize_rows(rows: Any, shape: tuple[int, ...], key: str) -> tuple[int, int]:
    if not shape:
        raise ValueError(f"tensor {key!r} is scalar; row slicing is not supported")
    if isinstance(rows, slice):
        if rows.step not in (None, 1):
            raise ValueError(f"row slice for {key!r} must have step None or 1, got {rows.step!r}")
        start = 0 if rows.start is None else rows.start
        stop = shape[0] if rows.stop is None else rows.stop
    elif isinstance(rows, tuple) and len(rows) == 2:
        start, stop = rows
    else:
        raise ValueError(f"rows for {key!r} must be a slice or (start, stop) pair, got {rows!r}")
    if (
        not isinstance(start, int)
        or isinstance(start, bool)
        or not isinstance(stop, int)
        or isinstance(stop, bool)
    ):
        raise ValueError(f"row bounds for {key!r} must be integers, got ({start!r}, {stop!r})")
    if start < 0 or stop < start or stop > shape[0]:
        raise ValueError(
            f"invalid row range [{start}, {stop}) for {key!r} with first dimension {shape[0]}"
        )
    return start, stop


class ShardedSafetensorsReader:
    """Lazy reader for a sharded or single-file safetensors directory."""

    def __init__(
        self,
        path: str | Path,
        *,
        index_name: str = INDEX_NAME,
        single_name: str = SINGLE_NAME,
    ) -> None:
        self.root = Path(path)
        if not self.root.is_dir():
            raise WeightLoadError(
                [ValidationIssue("missing_checkpoint_dir", str(self.root), "directory not found")]
            )
        self._handles: dict[tuple[str, str], Any] = {}
        self._structural_issues: list[ValidationIssue] = []
        self._structural_duplicate_keys: set[str] = set()
        index_path = self.root / index_name
        single_path = self.root / single_name
        if index_path.is_file():
            data, duplicate_keys = _read_index_with_duplicate_detection(index_path)
            if duplicate_keys:
                self._structural_duplicate_keys.update(duplicate_keys)
                for key in duplicate_keys:
                    self._structural_issues.append(
                        ValidationIssue(
                            "duplicate_weight_key",
                            "index.weight_map",
                            f"duplicate key {key!r} in index JSON",
                        )
                    )
            if not isinstance(data, Mapping):
                raise WeightLoadError(
                    [
                        ValidationIssue(
                            "invalid_weight_index",
                            "index",
                            f"index must be a JSON object, got {type(data).__name__}",
                        )
                    ]
                )
            weight_map = data.get("weight_map")
            if not isinstance(weight_map, Mapping) or not weight_map:
                raise WeightLoadError(
                    [
                        ValidationIssue(
                            "invalid_weight_index",
                            "index.weight_map",
                            "index missing non-empty 'weight_map' object",
                        )
                    ]
                )
            parsed: dict[str, str] = {}
            for key, shard in weight_map.items():
                if not isinstance(key, str) or not key:
                    raise WeightLoadError(
                        [
                            ValidationIssue(
                                "invalid_weight_key",
                                "index.weight_map",
                                f"weight key must be a non-empty string, got {key!r}",
                            )
                        ]
                    )
                if not _is_safe_relative_shard_name(shard):
                    raise WeightLoadError(
                        [
                            ValidationIssue(
                                "invalid_shard_name",
                                f"index.weight_map[{key!r}]",
                                f"unsafe or non-relative shard filename {shard!r}",
                            )
                        ]
                    )
                parsed[key] = str(shard)
            self._weight_map = parsed
            self._metadata: Any = data.get("metadata")
        elif single_path.is_file():
            try:
                from safetensors import safe_open

                with safe_open(str(single_path), framework="pt", device="cpu") as handle:
                    keys = list(handle.keys())
            except Exception as exc:
                raise WeightLoadError(
                    [
                        ValidationIssue(
                            "invalid_shard_header",
                            single_name,
                            f"failed to read single safetensors file: {exc}",
                        )
                    ]
                ) from exc
            self._weight_map = {key: single_name for key in keys}
            self._metadata = None
        else:
            raise WeightLoadError(
                [
                    ValidationIssue(
                        "missing_weight_index",
                        str(self.root),
                        f"neither {index_name} nor {single_name} exists",
                    )
                ]
            )
        self._keys = frozenset(self._weight_map)
        self._shards = frozenset(self._weight_map.values())

    @property
    def keys(self) -> frozenset[str]:
        return self._keys

    @property
    def weight_map(self) -> Mapping[str, str]:
        return MappingProxyType(self._weight_map)

    @property
    def indexed_shards(self) -> frozenset[str]:
        return self._shards

    @property
    def metadata(self) -> Any:
        return self._metadata

    def __enter__(self) -> "ShardedSafetensorsReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        handles = list(self._handles.values())
        self._handles.clear()
        for handle in handles:
            exit_fn = getattr(handle, "__exit__", None)
            if exit_fn is not None:
                try:
                    exit_fn(None, None, None)
                except Exception:
                    pass

    def _open(self, shard: str, device: str) -> Any:
        cache_key = (shard, device)
        if cache_key not in self._handles:
            try:
                from safetensors import safe_open

                self._handles[cache_key] = safe_open(
                    str(self.root / shard), framework="pt", device=device
                )
            except Exception as exc:
                raise WeightLoadError(
                    [
                        ValidationIssue(
                            "invalid_shard_file",
                            shard,
                            f"failed to open safetensors shard: {exc}",
                        )
                    ]
                ) from exc
        return self._handles[cache_key]

    def read(
        self,
        key: str,
        *,
        rows: slice | tuple[int, int] | None = None,
        device: str | torch.device = "cpu",
    ) -> Tensor:
        """Read one stored tensor, optionally only a first-dimension row range."""
        if key not in self._weight_map:
            raise WeightLoadError(
                [
                    ValidationIssue(
                        "missing_weight_key",
                        key,
                        "key is not present in the checkpoint weight map",
                    )
                ]
            )
        shard = self._weight_map[key]
        handle = self._open(shard, str(device))
        try:
            if rows is None:
                return handle.get_tensor(key)
            view = handle.get_slice(key)
            start, stop = _normalize_rows(rows, tuple(view.get_shape()), key)
            return view[start:stop]
        except WeightLoadError:
            raise
        except Exception as exc:
            raise WeightLoadError(
                [
                    ValidationIssue(
                        "invalid_shard_tensor",
                        f"{shard}[{key!r}]",
                        f"failed to read tensor: {exc}",
                    )
                ]
            ) from exc

    def digest(
        self,
        key: str,
        *,
        rows: slice | tuple[int, int] | None = None,
        device: str | torch.device = "cpu",
    ) -> str:
        """Return the canonical SHA-256 digest of one stored tensor (or row slice)."""
        return tensor_digest(self.read(key, rows=rows, device=device), layout="contiguous")

    def read_many(
        self,
        keys: Sequence[str],
        *,
        rows: (
            slice
            | tuple[int, int]
            | Mapping[str, slice | tuple[int, int] | None]
            | Callable[[str], slice | tuple[int, int] | None]
            | None
        ) = None,
        device: str | torch.device = "cpu",
        max_workers: int | None = None,
    ) -> dict[str, Tensor]:
        """Read many tensors grouped by shard, reading different shards concurrently.

        ``rows`` may be one row range for every key, a per-key mapping, or a callable
        receiving the key. Each shard is opened once in its worker; returned tensors are
        keyed by stored tensor name.
        """
        if isinstance(keys, (str, bytes)):
            raise TypeError("keys must be a sequence of stored tensor names")
        unique_keys = sorted(set(keys))
        if not unique_keys:
            return {}
        missing = [key for key in unique_keys if key not in self._weight_map]
        if missing:
            raise WeightLoadError(
                [
                    ValidationIssue(
                        "missing_weight_key",
                        key,
                        "key is not present in the checkpoint weight map",
                    )
                    for key in missing
                ]
            )
        if max_workers is not None:
            if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
                raise ValueError(f"max_workers must be a positive integer, got {max_workers!r}")
        by_shard: dict[str, list[str]] = {}
        for key in unique_keys:
            by_shard.setdefault(self._weight_map[key], []).append(key)

        def _rows_for(key: str) -> slice | tuple[int, int] | None:
            if rows is None:
                return None
            if isinstance(rows, Mapping):
                return rows.get(key)
            if callable(rows):
                return rows(key)
            return rows

        def _read_shard(shard: str, shard_keys: list[str]) -> dict[str, Tensor]:
            try:
                from safetensors import safe_open

                handle = safe_open(str(self.root / shard), framework="pt", device=str(device))
            except Exception as exc:
                raise WeightLoadError(
                    [
                        ValidationIssue(
                            "invalid_shard_file",
                            shard,
                            f"failed to open safetensors shard: {exc}",
                        )
                    ]
                ) from exc
            out: dict[str, Tensor] = {}
            try:
                for key in shard_keys:
                    row_spec = _rows_for(key)
                    try:
                        if row_spec is None:
                            out[key] = handle.get_tensor(key)
                        else:
                            view = handle.get_slice(key)
                            start, stop = _normalize_rows(row_spec, tuple(view.get_shape()), key)
                            out[key] = view[start:stop]
                    except ValueError:
                        raise
                    except Exception as exc:
                        raise WeightLoadError(
                            [
                                ValidationIssue(
                                    "invalid_shard_tensor",
                                    f"{shard}[{key!r}]",
                                    f"failed to read tensor: {exc}",
                                )
                            ]
                        ) from exc
                return out
            finally:
                exit_fn = getattr(handle, "__exit__", None)
                if exit_fn is not None:
                    try:
                        exit_fn(None, None, None)
                    except Exception:
                        pass

        shard_items = list(by_shard.items())
        if len(shard_items) == 1:
            return _read_shard(shard_items[0][0], shard_items[0][1])
        if max_workers is None:
            max_workers = min(len(shard_items), max(1, min(os.cpu_count() or 8, 16)))
        if max_workers == 1:
            merged: dict[str, Tensor] = {}
            for shard, shard_keys in shard_items:
                merged.update(_read_shard(shard, shard_keys))
            return merged
        merged = {}
        errors: list[ValidationIssue] = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(_read_shard, shard, shard_keys): shard
                for shard, shard_keys in shard_items
            }
            for future in as_completed(futures):
                try:
                    merged.update(future.result())
                except WeightLoadError as exc:
                    errors.extend(exc.issues)
        if errors:
            raise WeightLoadError(errors)
        return merged

    def validate(
        self,
        *,
        expected_keys: Sequence[str] | None = None,
        expected_specs: Mapping[str, Any] | None = None,
        inspect_headers: bool = True,
        expected_shard_count: int | None = None,
        reject_unexpected: bool = False,
    ) -> LoaderValidationReport:
        """Validate index membership, shard headers, dtypes, shapes and duplicates.

        With ``inspect_headers=False`` this touches only the index JSON: no shard file
        is opened and no tensor data is read.
        """
        issues: list[ValidationIssue] = list(self._structural_issues)
        missing_keys: set[str] = set()
        unexpected_keys: set[str] = set()
        duplicate_keys: set[str] = set(self._structural_duplicate_keys)
        incompatible_keys: set[str] = set()

        normalized_specs: dict[str, TensorSpec] = {}
        if expected_specs is not None:
            for key, spec in expected_specs.items():
                normalized_specs[key] = _normalize_spec(spec, key)
        if expected_keys is None and normalized_specs:
            expected_keys = tuple(sorted(normalized_specs))

        expected: set[str] | None
        if expected_keys is not None:
            expected = set(expected_keys)
            missing_keys.update(expected - self._keys)
            unexpected_keys.update(self._keys - expected)
            if missing_keys:
                preview = ", ".join(sorted(missing_keys)[:5])
                suffix = f" (+{len(missing_keys) - 5} more)" if len(missing_keys) > 5 else ""
                issues.append(
                    ValidationIssue(
                        "missing_weight_key",
                        "index.weight_map",
                        f"missing {len(missing_keys)} required weight key(s): {preview}{suffix}",
                    )
                )
            if reject_unexpected and unexpected_keys:
                preview = ", ".join(sorted(unexpected_keys)[:5])
                suffix = f" (+{len(unexpected_keys) - 5} more)" if len(unexpected_keys) > 5 else ""
                issues.append(
                    ValidationIssue(
                        "unexpected_weight_key",
                        "index.weight_map",
                        f"found {len(unexpected_keys)} unexpected weight key(s): {preview}{suffix}",
                    )
                )
        else:
            expected = None

        shards = sorted(self._shards)
        if expected_shard_count is not None and len(shards) != expected_shard_count:
            issues.append(
                ValidationIssue(
                    "incompatible_shard_count",
                    "index.weight_map",
                    f"expected {expected_shard_count} shard(s), found {len(shards)}",
                )
            )

        verified_shards = 0
        if inspect_headers:
            shard_to_indexed: dict[str, set[str]] = {shard: set() for shard in shards}
            for key, shard in self._weight_map.items():
                shard_to_indexed[shard].add(key)
            shard_owners: dict[str, str] = {}
            from safetensors import safe_open

            for shard in shards:
                shard_path = self.root / shard
                if not shard_path.is_file():
                    issues.append(
                        ValidationIssue(
                            "missing_shard",
                            shard,
                            f"referenced shard file not found at {shard_path}",
                        )
                    )
                    continue
                try:
                    with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
                        header_keys = set(handle.keys())
                        views: dict[str, Any] = {}
                        for key in sorted(header_keys):
                            try:
                                views[key] = handle.get_slice(key)
                            except Exception as exc:
                                issues.append(
                                    ValidationIssue(
                                        "invalid_shard_header",
                                        f"{shard}[{key!r}]",
                                        f"failed to inspect tensor metadata: {exc}",
                                    )
                                )
                except Exception as exc:
                    issues.append(
                        ValidationIssue(
                            "invalid_shard_header",
                            shard,
                            f"failed to open safetensors shard header: {exc}",
                        )
                    )
                    continue
                verified_shards += 1
                indexed_keys = shard_to_indexed[shard]
                missing_in_shard = sorted(indexed_keys - header_keys)
                if missing_in_shard:
                    missing_keys.update(missing_in_shard)
                    preview = ", ".join(missing_in_shard[:5])
                    suffix = (
                        f" (+{len(missing_in_shard) - 5} more)" if len(missing_in_shard) > 5 else ""
                    )
                    issues.append(
                        ValidationIssue(
                            "missing_weight_key",
                            shard,
                            f"shard header missing {len(missing_in_shard)} indexed key(s): "
                            f"{preview}{suffix}",
                        )
                    )
                extra_in_shard = sorted(header_keys - indexed_keys)
                if extra_in_shard:
                    unexpected_keys.update(extra_in_shard)
                    if reject_unexpected:
                        preview = ", ".join(extra_in_shard[:5])
                        suffix = (
                            f" (+{len(extra_in_shard) - 5} more)" if len(extra_in_shard) > 5 else ""
                        )
                        issues.append(
                            ValidationIssue(
                                "unexpected_weight_key",
                                shard,
                                f"shard header contains {len(extra_in_shard)} unindexed key(s): "
                                f"{preview}{suffix}",
                            )
                        )
                for key in sorted(header_keys):
                    owner = shard_owners.get(key)
                    if owner is not None and owner != shard:
                        duplicate_keys.add(key)
                        issues.append(
                            ValidationIssue(
                                "duplicate_weight_key",
                                f"{shard}[{key!r}]",
                                f"key also appears in shard {owner!r}",
                            )
                        )
                    else:
                        shard_owners[key] = shard
                for key in sorted(header_keys & normalized_specs.keys()):
                    view = views.get(key)
                    if view is None:
                        continue
                    exp_dtype, exp_shape = normalized_specs[key]
                    actual_dtype_name = view.get_dtype()
                    actual_shape = tuple(int(d) for d in view.get_shape())
                    exp_dtype_name = _NAME_BY_DTYPE.get(exp_dtype)
                    if actual_dtype_name != exp_dtype_name or actual_shape != exp_shape:
                        incompatible_keys.add(key)
                        issues.append(
                            ValidationIssue(
                                "incompatible_tensor",
                                f"{shard}[{key!r}]",
                                f"stored tensor is {actual_dtype_name}{list(actual_shape)}, "
                                f"expected {exp_dtype_name}{list(exp_shape)}",
                            )
                        )
        report = LoaderValidationReport(
            valid=not issues,
            issues=tuple(issues),
            indexed_keys=len(self._keys),
            indexed_shards=len(shards),
            verified_shards=verified_shards,
            missing_keys=tuple(sorted(missing_keys)),
            unexpected_keys=tuple(sorted(unexpected_keys)),
            duplicate_keys=tuple(sorted(duplicate_keys)),
            incompatible_keys=tuple(sorted(incompatible_keys)),
        )
        return report


def _validate_preview_reader(
    reader: ShardedSafetensorsReader,
    spec: CheckpointIdentitySpec,
    *,
    inspect_headers: bool,
    reject_unexpected: bool,
) -> LoaderValidationReport:
    specs = _preview_tensor_specs(spec)
    report = reader.validate(
        expected_keys=tuple(sorted(specs)),
        expected_specs=specs,
        inspect_headers=inspect_headers,
        expected_shard_count=spec.expected_num_shards,
        reject_unexpected=reject_unexpected,
    )
    extra_issues: list[ValidationIssue] = []
    for shard in sorted(reader.indexed_shards):
        match = _SHARD_NAME_RE.match(shard)
        if match is None:
            extra_issues.append(
                ValidationIssue(
                    "invalid_shard_name",
                    "index.weight_map",
                    f"shard filename {shard!r} does not match official model-XXXXX-of-XXXXX layout",
                )
            )
            continue
        index, total = int(match.group(1)), int(match.group(2))
        if total != spec.expected_num_shards or not (1 <= index <= total):
            extra_issues.append(
                ValidationIssue(
                    "invalid_shard_name",
                    "index.weight_map",
                    f"shard {shard!r} does not belong to 1..{spec.expected_num_shards:05d}",
                )
            )
    if extra_issues:
        report = replace(
            report,
            valid=False,
            issues=report.issues + tuple(extra_issues),
        )
    return report


def validate_preview_checkpoint(
    checkpoint_dir: str | Path,
    *,
    spec: CheckpointIdentitySpec | None = None,
    inspect_shard_headers: bool = False,
    reject_unexpected: bool = False,
    strict: bool = False,
) -> LoaderValidationReport:
    """Validate the Preview index (and optionally shard headers) without tensor reads.

    With the default ``inspect_shard_headers=False`` this reads only the index JSON,
    so the released 1,371-key/56-shard index can be validated without the 228 GB
    checkpoint being resident or even present.
    """
    active_spec = spec if spec is not None else CheckpointIdentitySpec()
    with ShardedSafetensorsReader(checkpoint_dir) as reader:
        report = _validate_preview_reader(
            reader,
            active_spec,
            inspect_headers=inspect_shard_headers,
            reject_unexpected=reject_unexpected,
        )
    if strict and not report.valid:
        raise WeightLoadError(report.issues)
    return report


def load_preview_weights(
    checkpoint_dir: str | Path,
    *,
    spec: CheckpointIdentitySpec | None = None,
    router_bias_source: str = "ema",
    logical_keys: Sequence[str] | None = None,
    model_keys: Sequence[str] | None = None,
    device: str | torch.device = "cpu",
    validate_headers: bool = True,
    compute_hashes: bool = False,
    reject_unexpected: bool = False,
    strict: bool = True,
) -> LoadedWeights:
    """Load mapped Preview weights lazily from a safetensors checkpoint directory.

    ``logical_keys`` selects a subset of logical weights; omitted means every key in
     the row 01 manifest (the full 228 GB checkpoint, so callers normally pass a subset
     or read slices through :class:`ShardedSafetensorsReader`). When ``model_keys`` is
     given, checkpoint tensors absent from the target model are reported in
     ``skipped_keys`` and model tensors absent from the checkpoint are missing issues.
     This checks layout, metadata, dtypes and shapes, not payload hashes or
     ``metadata.total_size``; use row 01's
     ``validate_local_checkpoint(..., hash_weights=True)`` when corrupted payloads are a
     concern.
    """
    active_spec = spec if spec is not None else CheckpointIdentitySpec()
    mapping = PreviewWeightMapping.from_checkpoint_spec(
        active_spec, router_bias_source=router_bias_source
    )
    issues: list[ValidationIssue] = []
    with ShardedSafetensorsReader(checkpoint_dir) as reader:
        report = _validate_preview_reader(
            reader,
            active_spec,
            inspect_headers=validate_headers,
            reject_unexpected=reject_unexpected,
        )
        issues.extend(report.issues)
        model_target: set[str] | None = None
        if model_keys is not None:
            if isinstance(model_keys, (str, bytes)):
                raise TypeError("model_keys must be a sequence of weight key strings")
            model_target = set(model_keys)
            if not all(isinstance(key, str) and key for key in model_target):
                raise TypeError("model_keys must contain non-empty strings")
            missing_model_keys = sorted(model_target - reader.keys)
            if missing_model_keys:
                preview = ", ".join(missing_model_keys[:5])
                suffix = (
                    f" (+{len(missing_model_keys) - 5} more)" if len(missing_model_keys) > 5 else ""
                )
                issues.append(
                    ValidationIssue(
                        "missing_weight_key",
                        "model_keys",
                        f"model expects {len(missing_model_keys)} key(s) absent from "
                        f"checkpoint: {preview}{suffix}",
                    )
                )
            skipped_keys = tuple(sorted(reader.keys - model_target))
        else:
            skipped_keys = report.skipped_keys
        if logical_keys is None:
            requested = sorted(
                mapping.logical_keys
                if model_target is None
                else mapping.logical_keys & model_target
            )
        else:
            if isinstance(logical_keys, (str, bytes)):
                raise TypeError("logical_keys must be a sequence of weight key strings")
            requested = sorted(set(logical_keys))
            unknown = [key for key in requested if key not in mapping.entries]
            if unknown:
                issues.append(
                    ValidationIssue(
                        "unknown_logical_key",
                        "logical_keys",
                        f"unknown logical weight key(s): {', '.join(unknown[:5])}",
                    )
                )
        if strict and issues:
            raise WeightLoadError(issues)
        source_keys: set[str] = set()
        for logical_key in requested:
            entry = mapping.entries.get(logical_key)
            if entry is None:
                continue
            source_keys.add(entry.stored_key)
            if (
                compute_hashes
                and entry.derivation is not None
                and entry.stored_key != logical_key
                and logical_key in reader.weight_map
            ):
                source_keys.add(logical_key)
        stored_tensors: dict[str, Tensor] = {}
        if source_keys:
            if strict:
                stored_tensors = reader.read_many(source_keys, device=device)
            else:
                try:
                    stored_tensors = reader.read_many(source_keys, device=device)
                except WeightLoadError:
                    for key in sorted(source_keys):
                        try:
                            stored_tensors[key] = reader.read(key, device=device)
                        except WeightLoadError as exc:
                            issues.extend(exc.issues)
        stored_hashes: dict[str, str] = {}
        if compute_hashes:
            for key, tensor in stored_tensors.items():
                stored_hashes[key] = tensor_digest(tensor, layout="contiguous")
        post_load_issues: list[ValidationIssue] = []
        post_load_incompatible: set[str] = set()
        incompatible_sources: set[str] = set()
        tensors: dict[str, Tensor] = {}
        logical_hashes: dict[str, str] = {}
        derived_keys: list[str] = []
        for logical_key in requested:
            entry = mapping.entries.get(logical_key)
            if entry is None or entry.stored_key not in stored_tensors:
                continue
            base = stored_tensors[entry.stored_key]
            if entry.stored_key not in incompatible_sources and (
                base.dtype != entry.dtype or tuple(base.shape) != entry.shape
            ):
                incompatible_sources.add(entry.stored_key)
                post_load_incompatible.add(entry.stored_key)
                actual_dtype = _NAME_BY_DTYPE.get(base.dtype, str(base.dtype))
                expected_dtype = _NAME_BY_DTYPE.get(entry.dtype, str(entry.dtype))
                shard = reader.weight_map.get(entry.stored_key, "<unknown>")
                post_load_issues.append(
                    ValidationIssue(
                        "incompatible_tensor",
                        f"{shard}[{entry.stored_key!r}]",
                        f"loaded tensor is {actual_dtype}{list(base.shape)}, "
                        f"expected {expected_dtype}{list(entry.shape)}",
                    )
                )
            if entry.stored_key in incompatible_sources:
                continue
            if entry.derivation is not None:
                derived_keys.append(logical_key)
                value = base.clone()
            else:
                value = base
            tensors[logical_key] = value
            if compute_hashes:
                logical_hashes[logical_key] = tensor_digest(value, layout="contiguous")
        if post_load_issues:
            issues.extend(post_load_issues)
            report = replace(
                report,
                valid=False,
                issues=report.issues + tuple(post_load_issues),
                incompatible_keys=tuple(
                    sorted(set(report.incompatible_keys) | post_load_incompatible)
                ),
            )
        if strict and issues:
            raise WeightLoadError(issues)
    return LoadedWeights(
        mapping=mapping,
        tensors=MappingProxyType(tensors),
        stored_hashes=MappingProxyType(stored_hashes),
        logical_hashes=MappingProxyType(logical_hashes),
        skipped_keys=skipped_keys,
        derived_keys=tuple(sorted(derived_keys)),
        issues=tuple(issues),
        validation=report,
    )


_MAGI2_482B_MOE_NUM_HEADS = 16


def ep_rank_slice_bounds(
    dim_size: int,
    *,
    ep_rank: int,
    ep_size: int,
    num_heads: int | None = None,
) -> tuple[int, int]:
    """Return contiguous ``[start, stop)`` bounds for an expert-parallel rank share."""
    if isinstance(dim_size, bool) or not isinstance(dim_size, int) or dim_size <= 0:
        raise ValueError(f"dim_size must be a positive int, got {dim_size!r}")
    if isinstance(ep_size, bool) or not isinstance(ep_size, int) or ep_size <= 0:
        raise ValueError(f"ep_size must be a positive int, got {ep_size!r}")
    if isinstance(ep_rank, bool) or not isinstance(ep_rank, int) or not (0 <= ep_rank < ep_size):
        raise ValueError(f"ep_rank must be in [0, {ep_size}), got {ep_rank!r}")
    if num_heads is not None and num_heads % ep_size != 0:
        raise ValueError(
            f"ep_size {ep_size} would split MoE heads (num_heads={num_heads} is not divisible)"
        )
    if dim_size % ep_size != 0:
        raise ValueError(f"dimension size {dim_size} is not evenly divisible by ep_size {ep_size}")
    chunk = dim_size // ep_size
    start = ep_rank * chunk
    return start, start + chunk


_MAGI2_482B_EP_SHARDED_SUFFIXES: tuple[str, ...] = (
    ".moe_mlp.W_gate_up",
    ".moe_mlp.W_down",
    ".moe_mlp.router.weight",
    ".moe_mlp.router.expert_bias",
)


def read_ep_rank_slice(
    reader: ShardedSafetensorsReader,
    key: str,
    *,
    ep_rank: int,
    ep_size: int,
    num_heads: int = _MAGI2_482B_MOE_NUM_HEADS,
    device: str | torch.device = "cpu",
) -> Tensor:
    """Read one evenly-divisible dim-0 EP rank slice for a 482B EP-sharded MoE tensor.

    Rejects replicated (non-EP-sharded) keys with :class:`WeightLoadError`, rejects
    ``ep_size`` values that split the MoE heads (default ``num_heads=16`` for 482B),
    and rejects the 12-head Preview ``dim 0 == 3072`` layout when ``num_heads=16``.
    For padded Preview head topologies (e.g., 12 heads over EP8), use
    ``ep_head_plan.build_ep_head_plan``.
    """
    if not key.endswith(_MAGI2_482B_EP_SHARDED_SUFFIXES):
        raise WeightLoadError(
            [
                ValidationIssue(
                    "unsupported_ep_slice_key",
                    key,
                    f"key {key!r} is not an EP-sharded MoE tensor; cannot slice by EP rank",
                )
            ]
        )
    if key not in reader.weight_map:
        raise WeightLoadError(
            [ValidationIssue("missing_weight_key", key, f"tensor {key!r} is absent from index")]
        )
    shard_name = reader.weight_map[key]
    try:
        header = read_safetensors_header(reader.root / shard_name)
        shape = tuple(header[key]["shape"])
    except (OSError, ValueError, KeyError) as exc:
        raise WeightLoadError(
            [
                ValidationIssue(
                    "invalid_shard_header",
                    f"{shard_name}[{key!r}]",
                    f"failed to read tensor header for EP slicing: {exc}",
                )
            ]
        ) from exc
    if not shape:
        raise ValueError(f"cannot EP-slice scalar tensor {key!r}")
    if num_heads == _MAGI2_482B_MOE_NUM_HEADS and shape[0] == 12 * 256:
        raise WeightLoadError(
            [
                ValidationIssue(
                    "unsupported_ep_slice_key",
                    key,
                    f"{key!r} has dim 0 = 3072 (Preview 12-head layout); "
                    "use ep_head_plan.build_ep_head_plan instead",
                )
            ]
        )
    start, stop = ep_rank_slice_bounds(
        shape[0], ep_rank=ep_rank, ep_size=ep_size, num_heads=num_heads
    )
    return reader.read(key, rows=(start, stop), device=device)


__all__ = [
    "INDEX_NAME",
    "ROUTER_BIAS_EMA_DERIVATION",
    "ROUTER_BIAS_SOURCES",
    "ROUTER_BIAS_SUFFIX",
    "SINGLE_NAME",
    "LoadedWeights",
    "LoaderValidationReport",
    "PreviewWeightMapping",
    "ShardedSafetensorsReader",
    "WeightLoadError",
    "WeightSource",
    "ep_rank_slice_bounds",
    "load_preview_weights",
    "read_ep_rank_slice",
    "validate_preview_checkpoint",
]
