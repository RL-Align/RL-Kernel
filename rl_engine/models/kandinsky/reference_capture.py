# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Opt-in reference capture hooks for the pinned Kandinsky 6.0 Diffusers pipeline."""

from __future__ import annotations

import json
import math
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, fields, is_dataclass
from types import MappingProxyType
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np
import torch

from rl_engine.models.kandinsky.evidence import TensorRecord

REFERENCE_CAPTURE_SCHEMA_VERSION = "kandinsky6-reference-capture-v1"
_MISSING = object()
_ACTIVE_CAPTURE_OWNERS: weakref.WeakKeyDictionary[Any, weakref.ReferenceType[Any]] = (
    weakref.WeakKeyDictionary()
)


class ReferenceCaptureError(ValueError):
    """Raised when reference capture hooks or verification are malformed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ReferenceCaptureError(message)


def _require_label(value: Any, name: str) -> str:
    _require(isinstance(value, str) and bool(value), f"{name} must be a non-empty string")
    return value


def _active_capture_owner(transformer: Any) -> Any | None:
    owner_ref = _ACTIVE_CAPTURE_OWNERS.get(transformer)
    return None if owner_ref is None else owner_ref()


def _add_cleanup_note(exc: BaseException, cleanup_error: Exception) -> None:
    add_note = getattr(exc, "add_note", None)
    if callable(add_note):
        add_note(f"ReferenceCaptureHooks cleanup failed: {cleanup_error}")


def _copy_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().to(device="cpu", copy=True)


def _record_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
    role: str,
    layout: str,
) -> TensorRecord:
    original_device = str(tensor.device)
    copied = _copy_tensor(tensor)
    return TensorRecord.from_tensor(
        copied,
        name=name,
        role=role,
        layout=layout,
        device=original_device,
    )


def _encode_key_segment(key: Any) -> str:
    if isinstance(key, str):
        escaped = key.replace("\\", "\\\\")
        for character in (".", "[", "]", "<", ">"):
            escaped = escaped.replace(character, f"\\{character}")
        return escaped
    return f"<{type(key).__name__}:{key!r}>"


def _collect_tensor_records(
    value: Any,
    *,
    prefix: str,
    record_name_prefix: str,
    role: str,
    layout: str,
    output: dict[str, TensorRecord],
    failures: list[str],
) -> None:
    if isinstance(value, torch.Tensor):
        try:
            output[prefix] = _record_tensor(
                value,
                name=f"{record_name_prefix}.{prefix}",
                role=role,
                layout=layout,
            )
        except Exception as exc:
            failures.append(f"{prefix}: {type(exc).__name__}: {exc}")
        return
    if isinstance(value, Mapping):
        for key in sorted(value, key=str):
            encoded_key = _encode_key_segment(key)
            child_prefix = f"{prefix}.{encoded_key}" if prefix else encoded_key
            _collect_tensor_records(
                value[key],
                prefix=child_prefix,
                record_name_prefix=record_name_prefix,
                role=role,
                layout=layout,
                output=output,
                failures=failures,
            )
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            child_prefix = f"{prefix}.{index}" if prefix else str(index)
            _collect_tensor_records(
                item,
                prefix=child_prefix,
                record_name_prefix=record_name_prefix,
                role=role,
                layout=layout,
                output=output,
                failures=failures,
            )


def _collect_call_inputs(
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    record_name_prefix: str,
    layout: str,
    failures: list[str],
) -> Mapping[str, TensorRecord]:
    records: dict[str, TensorRecord] = {}
    for index, value in enumerate(args):
        _collect_tensor_records(
            value,
            prefix=f"args[{index}]",
            record_name_prefix=record_name_prefix,
            role="pass_input",
            layout=layout,
            output=records,
            failures=failures,
        )
    for key in sorted(kwargs, key=str):
        _collect_tensor_records(
            kwargs[key],
            prefix=_encode_key_segment(key),
            record_name_prefix=record_name_prefix,
            role="pass_input",
            layout=layout,
            output=records,
            failures=failures,
        )
    return MappingProxyType(records)


def _collect_call_outputs(
    output: Any,
    *,
    record_name_prefix: str,
    layout: str,
    failures: list[str],
) -> Mapping[str, TensorRecord]:
    records: dict[str, TensorRecord] = {}
    _collect_tensor_records(
        output,
        prefix="output",
        record_name_prefix=record_name_prefix,
        role="pass_output",
        layout=layout,
        output=records,
        failures=failures,
    )
    return MappingProxyType(records)


@dataclass(frozen=True)
class HookEvent:
    """Ordered hook event emitted by a capture session."""

    kind: str
    context: str
    pass_index: int | None
    detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "context": self.context,
            "pass_index": self.pass_index,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class CapturedPass:
    """Captured tensor identities for one transformer forward pass."""

    index: int
    context: str
    inputs: Mapping[str, TensorRecord]
    outputs: Mapping[str, TensorRecord]

    def __post_init__(self) -> None:
        _require(
            isinstance(self.index, int) and not isinstance(self.index, bool) and self.index >= 0,
            "pass index must be a non-negative integer",
        )
        _require_label(self.context, "pass context")
        for field_name in ("inputs", "outputs"):
            mapping = getattr(self, field_name)
            _require(
                isinstance(mapping, Mapping),
                f"pass {field_name} must be a mapping",
            )
            for key, record in mapping.items():
                _require_label(key, f"pass {field_name} key")
                _require(
                    isinstance(record, TensorRecord),
                    f"pass {field_name}[{key!r}] must be a TensorRecord",
                )
            object.__setattr__(self, field_name, MappingProxyType(dict(mapping)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "context": self.context,
            "inputs": {key: self.inputs[key].to_dict() for key in sorted(self.inputs)},
            "outputs": {key: self.outputs[key].to_dict() for key in sorted(self.outputs)},
        }


@dataclass(frozen=True)
class ReferenceCaptureTrace:
    """Versioned revision, input and per-pass tensor identity trace."""

    revision: str
    inputs: Mapping[str, TensorRecord]
    passes: tuple[CapturedPass, ...]
    events: tuple[HookEvent, ...]
    schema_version: str = REFERENCE_CAPTURE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require(
            self.schema_version == REFERENCE_CAPTURE_SCHEMA_VERSION,
            f"unsupported reference capture schema_version {self.schema_version!r}",
        )
        _require_label(self.revision, "revision")
        _require(
            isinstance(self.inputs, Mapping) and bool(self.inputs),
            "trace inputs must be a non-empty mapping",
        )
        for key, record in self.inputs.items():
            _require_label(key, "trace input key")
            _require(
                isinstance(record, TensorRecord),
                f"trace inputs[{key!r}] must be a TensorRecord",
            )
        object.__setattr__(self, "inputs", MappingProxyType(dict(self.inputs)))
        _require(
            isinstance(self.passes, tuple) and bool(self.passes),
            "trace passes must be a non-empty tuple of CapturedPass",
        )
        for captured in self.passes:
            _require(
                isinstance(captured, CapturedPass),
                "trace passes entries must be CapturedPass",
            )
        _require(
            isinstance(self.events, tuple),
            "trace events must be a tuple of HookEvent",
        )
        for event in self.events:
            _require(isinstance(event, HookEvent), "trace events entries must be HookEvent")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "revision": self.revision,
            "inputs": {key: self.inputs[key].to_dict() for key in sorted(self.inputs)},
            "passes": [captured.to_dict() for captured in self.passes],
            "events": [event.to_dict() for event in self.events],
        }

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)


class ReferenceCaptureHooks:
    """Passive forward hooks that snapshot transformer passes without changing outputs."""

    def __init__(
        self,
        pipeline: Any,
        *,
        revision: str,
        inputs: Mapping[str, torch.Tensor | TensorRecord],
        layout: str = "captured",
    ) -> None:
        transformer = getattr(pipeline, "transformer", None)
        _require(
            transformer is not None
            and callable(getattr(transformer, "register_forward_pre_hook", None))
            and callable(getattr(transformer, "register_forward_hook", None)),
            "pipeline must expose a torch transformer with forward hook support",
        )
        _require_label(revision, "revision")
        _require_label(layout, "layout")
        _require(isinstance(inputs, Mapping), "inputs must be a mapping")
        _require(bool(inputs), "inputs must not be empty")
        normalized_inputs: dict[str, TensorRecord] = {}
        for key, value in inputs.items():
            _require_label(key, "input key")
            if isinstance(value, TensorRecord):
                normalized_inputs[key] = value
            elif isinstance(value, torch.Tensor):
                normalized_inputs[key] = _record_tensor(
                    value,
                    name=f"capture.input.{key}",
                    role="pipeline_input",
                    layout=layout,
                )
            else:
                raise ReferenceCaptureError(
                    f"inputs[{key!r}] must be a torch.Tensor or TensorRecord"
                )
        self._pipeline = pipeline
        self._transformer = transformer
        self._revision = revision
        self._layout = layout
        self._inputs = MappingProxyType(dict(sorted(normalized_inputs.items())))
        self._pre_handle: Any = None
        self._post_handle: Any = None
        self._cache_context_patched = False
        self._had_instance_cache_context = False
        self._original_instance_cache_context: Any = _MISSING
        self._original_cache_context: Any = None
        self._context_stack: list[str] = []
        self._pending: list[tuple[int, str, Mapping[str, TensorRecord]]] = []
        self._passes: list[CapturedPass] = []
        self._events: list[HookEvent] = []
        self._next_pass_index = 0
        self._installed = False
        self._cleanup_error: Exception | None = None

    @property
    def installed(self) -> bool:
        return self._installed

    @property
    def passes(self) -> tuple[CapturedPass, ...]:
        return tuple(self._passes)

    @property
    def events(self) -> tuple[HookEvent, ...]:
        return tuple(self._events)

    def _record_capture_failures(
        self,
        failures: list[str],
        *,
        context: str,
        pass_index: int | None,
    ) -> None:
        for failure in failures:
            self._events.append(
                HookEvent(
                    "capture_error",
                    context,
                    pass_index,
                    detail=failure,
                )
            )

    def _pre_forward(self, module: Any, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> None:
        context = self._context_stack[-1] if self._context_stack else "default"
        pass_index = self._next_pass_index
        self._next_pass_index += 1
        self._events.append(HookEvent("pre_forward", context, pass_index))
        record_prefix = f"pass.{pass_index}.{context}"
        failures: list[str] = []
        try:
            inputs = _collect_call_inputs(
                args,
                kwargs,
                record_name_prefix=record_prefix,
                layout=self._layout,
                failures=failures,
            )
        except Exception as exc:
            inputs = MappingProxyType({})
            failures.append(f"input collection failed: {type(exc).__name__}: {exc}")
        self._pending.append((pass_index, context, inputs))
        self._record_capture_failures(failures, context=context, pass_index=pass_index)
        return None

    def _post_forward(
        self,
        module: Any,
        args: tuple[Any, ...],
        output: Any,
    ) -> None:
        if not self._pending:
            self._events.append(
                HookEvent(
                    "capture_error",
                    "unknown",
                    None,
                    detail="post-forward hook observed without a matching pre-forward hook",
                )
            )
            return None
        pass_index, context, inputs = self._pending.pop()
        if output is None or isinstance(output, BaseException):
            self._events.append(HookEvent("forward_failed", context, pass_index))
            return None
        record_prefix = f"pass.{pass_index}.{context}"
        failures: list[str] = []
        try:
            outputs = _collect_call_outputs(
                output,
                record_name_prefix=record_prefix,
                layout=self._layout,
                failures=failures,
            )
        except Exception as exc:
            outputs = MappingProxyType({})
            failures.append(f"output collection failed: {type(exc).__name__}: {exc}")
        try:
            self._passes.append(
                CapturedPass(
                    index=pass_index,
                    context=context,
                    inputs=inputs,
                    outputs=outputs,
                )
            )
        except Exception as exc:
            failures.append(f"pass capture failed: {type(exc).__name__}: {exc}")
        self._events.append(HookEvent("post_forward", context, pass_index))
        self._record_capture_failures(failures, context=context, pass_index=pass_index)
        return None

    def _patch_cache_context(self) -> None:
        original = getattr(self._transformer, "cache_context", None)
        if original is None:
            return
        _require(
            callable(original),
            "transformer.cache_context must be callable when present",
        )
        transformer_dict = getattr(self._transformer, "__dict__", {})
        self._had_instance_cache_context = "cache_context" in transformer_dict
        if self._had_instance_cache_context:
            self._original_instance_cache_context = transformer_dict["cache_context"]
        self._original_cache_context = original

        def wrapped_cache_context(name: str, *args: Any, **kwargs: Any):
            validated_name = _require_label(name, "cache context name")

            @contextmanager
            def manager() -> Iterator[Any]:
                with original(validated_name, *args, **kwargs) as value:
                    self._context_stack.append(validated_name)
                    self._events.append(HookEvent("context_enter", validated_name, None))
                    try:
                        yield value
                    finally:
                        self._events.append(HookEvent("context_exit", validated_name, None))
                        self._context_stack.pop()

            return manager()

        self._transformer.cache_context = wrapped_cache_context
        self._cache_context_patched = True

    def _restore_cache_context(self) -> None:
        if not self._cache_context_patched:
            return
        try:
            if self._had_instance_cache_context:
                self._transformer.cache_context = self._original_instance_cache_context
            else:
                try:
                    delattr(self._transformer, "cache_context")
                except AttributeError:
                    pass
        finally:
            self._cache_context_patched = False
            self._original_cache_context = None
            self._original_instance_cache_context = _MISSING
            self._had_instance_cache_context = False

    def install(self) -> "ReferenceCaptureHooks":
        _require(not self._installed, "capture hooks are already installed")
        _require(
            _active_capture_owner(self._transformer) is None,
            "capture hooks are already installed on this transformer",
        )
        self._events = []
        self._passes = []
        self._next_pass_index = 0
        self._context_stack.clear()
        self._pending.clear()
        self._cleanup_error = None
        try:
            self._pre_handle = self._transformer.register_forward_pre_hook(
                self._pre_forward,
                with_kwargs=True,
            )
            self._post_handle = self._transformer.register_forward_hook(
                self._post_forward,
                always_call=True,
            )
            _ACTIVE_CAPTURE_OWNERS[self._transformer] = weakref.ref(self)
            self._patch_cache_context()
        except BaseException as exc:
            try:
                self.detach()
            except Exception as cleanup_error:
                self._cleanup_error = cleanup_error
                _add_cleanup_note(exc, cleanup_error)
            raise
        self._installed = True
        return self

    def detach(self) -> None:
        errors: list[Exception] = []
        for attribute in ("_pre_handle", "_post_handle"):
            handle = getattr(self, attribute)
            if handle is None:
                continue
            try:
                handle.remove()
            except Exception as exc:  # pragma: no cover - defensive cleanup path
                errors.append(exc)
            else:
                setattr(self, attribute, None)
        try:
            self._restore_cache_context()
        except Exception as exc:  # pragma: no cover - defensive cleanup path
            errors.append(exc)
        owner_ref = _ACTIVE_CAPTURE_OWNERS.get(self._transformer)
        if owner_ref is not None and owner_ref() is self:
            del _ACTIVE_CAPTURE_OWNERS[self._transformer]
        self._pending.clear()
        self._installed = False
        if errors:
            raise ReferenceCaptureError(f"failed to detach capture hooks: {errors}") from errors[0]

    def __enter__(self) -> "ReferenceCaptureHooks":
        return self.install()

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        if exc is None:
            self.detach()
        else:
            try:
                self.detach()
            except Exception as cleanup_error:
                self._cleanup_error = cleanup_error
                _add_cleanup_note(exc, cleanup_error)
        return False

    def trace(self) -> ReferenceCaptureTrace:
        _require(
            not self._pending,
            "cannot emit trace while a transformer forward pass is still pending",
        )
        return ReferenceCaptureTrace(
            revision=self._revision,
            inputs=self._inputs,
            passes=tuple(self._passes),
            events=tuple(self._events),
        )


@dataclass(frozen=True)
class _RngStateSnapshot:
    cpu: torch.Tensor
    cuda: tuple[torch.Tensor, ...]
    generators: tuple[torch.Tensor, ...]


def _snapshot_rng(generators: Sequence[torch.Generator]) -> _RngStateSnapshot:
    cuda_states: tuple[torch.Tensor, ...] = ()
    if torch.cuda.is_available():
        try:
            cuda_states = tuple(state.clone() for state in torch.cuda.get_rng_state_all())
        except Exception as exc:
            raise ReferenceCaptureError(f"failed to snapshot CUDA RNG state: {exc}") from exc
    generator_states = tuple(generator.get_state().clone() for generator in generators)
    return _RngStateSnapshot(
        cpu=torch.get_rng_state().clone(),
        cuda=cuda_states,
        generators=generator_states,
    )


def _restore_rng(snapshot: _RngStateSnapshot, generators: Sequence[torch.Generator]) -> None:
    torch.set_rng_state(snapshot.cpu.clone())
    if snapshot.cuda and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([state.clone() for state in snapshot.cuda])
    for generator, state in zip(generators, snapshot.generators, strict=True):
        generator.set_state(state.clone())


def _rng_mismatch(
    baseline: _RngStateSnapshot,
    hooked: _RngStateSnapshot,
) -> str | None:
    if not torch.equal(baseline.cpu, hooked.cpu):
        return "global CPU RNG state changed"
    if len(baseline.cuda) != len(hooked.cuda):
        return "global CUDA RNG state count changed"
    for index, (expected, actual) in enumerate(zip(baseline.cuda, hooked.cuda, strict=True)):
        if not torch.equal(expected, actual):
            return f"global CUDA RNG state {index} changed"
    if len(baseline.generators) != len(hooked.generators):
        return "generator RNG state count changed"
    for index, (expected, actual) in enumerate(
        zip(baseline.generators, hooked.generators, strict=True)
    ):
        if not torch.equal(expected, actual):
            return f"passed generator RNG state {index} changed"
    return None


@dataclass(frozen=True)
class _StructuredSnapshot:
    type_name: str
    fields: tuple[tuple[str, Any], ...]


@dataclass(frozen=True)
class _TensorSnapshot:
    tensor: torch.Tensor
    device: str


def _structured_type_name(value: Any) -> str:
    value_type = type(value)
    return f"{value_type.__module__}.{value_type.__qualname__}"


def _clone_output(
    value: Any,
    *,
    copy_tensors: bool = True,
    to_cpu: bool = False,
) -> Any:
    if isinstance(value, torch.Tensor):
        if to_cpu:
            copied = value.detach().to(device="cpu", copy=True)
            return _TensorSnapshot(tensor=copied, device=str(value.device))
        return value.detach().clone() if copy_tensors else value
    if isinstance(value, np.ndarray):
        return value.copy() if copy_tensors else value
    if isinstance(value, Mapping):
        return {
            key: _clone_output(value[key], copy_tensors=copy_tensors, to_cpu=to_cpu)
            for key in value
        }
    if is_dataclass(value) and not isinstance(value, type):
        return _StructuredSnapshot(
            type_name=_structured_type_name(value),
            fields=tuple(
                (
                    field.name,
                    _clone_output(
                        getattr(value, field.name),
                        copy_tensors=copy_tensors,
                        to_cpu=to_cpu,
                    ),
                )
                for field in fields(value)
            ),
        )
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return _StructuredSnapshot(
            type_name=_structured_type_name(value),
            fields=tuple(
                (name, _clone_output(item, copy_tensors=copy_tensors, to_cpu=to_cpu))
                for name, item in zip(value._fields, value, strict=True)
            ),
        )
    if isinstance(value, tuple):
        return tuple(
            _clone_output(item, copy_tensors=copy_tensors, to_cpu=to_cpu) for item in value
        )
    if isinstance(value, list):
        return [_clone_output(item, copy_tensors=copy_tensors, to_cpu=to_cpu) for item in value]
    return value


def _tensor_parts(value: torch.Tensor | _TensorSnapshot) -> tuple[torch.Tensor, str]:
    if isinstance(value, _TensorSnapshot):
        return value.tensor, value.device
    return value, str(value.device)


def _tensor_mismatch(
    expected: torch.Tensor,
    actual: torch.Tensor,
    *,
    expected_device: str,
    actual_device: str,
) -> str | None:
    if expected.shape != actual.shape:
        return f"shape {tuple(expected.shape)} != {tuple(actual.shape)}"
    if expected.dtype != actual.dtype:
        return f"dtype {expected.dtype} != {actual.dtype}"
    if expected_device != actual_device:
        return f"device {expected_device} != {actual_device}"
    expected_bytes = expected.detach().to(device="cpu").contiguous().reshape(-1).view(torch.uint8)
    actual_bytes = actual.detach().to(device="cpu").contiguous().reshape(-1).view(torch.uint8)
    if not torch.equal(expected_bytes, actual_bytes):
        return "tensor bytes differ"
    return None


def _output_mismatch(expected: Any, actual: Any, *, path: str = "output") -> str | None:
    if isinstance(expected, _StructuredSnapshot) or isinstance(actual, _StructuredSnapshot):
        if not isinstance(expected, _StructuredSnapshot) or not isinstance(
            actual, _StructuredSnapshot
        ):
            return f"{path}: structured/non-structured mismatch"
        if expected.type_name != actual.type_name:
            return f"{path}: structured type {expected.type_name} != {actual.type_name}"
        expected_field_names = [name for name, _ in expected.fields]
        actual_field_names = [name for name, _ in actual.fields]
        if expected_field_names != actual_field_names:
            return f"{path}: structured field names differ"
        for (name, expected_value), (_, actual_value) in zip(
            expected.fields, actual.fields, strict=True
        ):
            mismatch = _output_mismatch(
                expected_value,
                actual_value,
                path=f"{path}.{name}",
            )
            if mismatch is not None:
                return mismatch
        return None
    if isinstance(expected, (torch.Tensor, _TensorSnapshot)) or isinstance(
        actual, (torch.Tensor, _TensorSnapshot)
    ):
        if not isinstance(expected, (torch.Tensor, _TensorSnapshot)) or not isinstance(
            actual, (torch.Tensor, _TensorSnapshot)
        ):
            return f"{path}: tensor/non-tensor mismatch"
        expected_tensor, expected_device = _tensor_parts(expected)
        actual_tensor, actual_device = _tensor_parts(actual)
        mismatch = _tensor_mismatch(
            expected_tensor,
            actual_tensor,
            expected_device=expected_device,
            actual_device=actual_device,
        )
        return None if mismatch is None else f"{path}: {mismatch}"
    if isinstance(expected, Mapping) or isinstance(actual, Mapping):
        if not isinstance(expected, Mapping) or not isinstance(actual, Mapping):
            return f"{path}: mapping/non-mapping mismatch"
        if set(expected) != set(actual):
            return f"{path}: mapping keys differ"
        for key in sorted(expected, key=str):
            mismatch = _output_mismatch(
                expected[key],
                actual[key],
                path=f"{path}.{key}",
            )
            if mismatch is not None:
                return mismatch
        return None
    if isinstance(expected, (tuple, list)) or isinstance(actual, (tuple, list)):
        if type(expected) is not type(actual):
            return f"{path}: sequence type mismatch"
        if len(expected) != len(actual):
            return f"{path}: sequence length differs"
        for index, (expected_item, actual_item) in enumerate(zip(expected, actual, strict=True)):
            mismatch = _output_mismatch(
                expected_item,
                actual_item,
                path=f"{path}.{index}",
            )
            if mismatch is not None:
                return mismatch
        return None
    if isinstance(expected, np.ndarray) or isinstance(actual, np.ndarray):
        if not isinstance(expected, np.ndarray) or not isinstance(actual, np.ndarray):
            return f"{path}: ndarray/non-ndarray mismatch"
        if expected.shape != actual.shape:
            return f"{path}: shape {expected.shape} != {actual.shape}"
        if expected.dtype != actual.dtype:
            return f"{path}: dtype {expected.dtype} != {actual.dtype}"
        if expected.dtype == object:
            if not np.array_equal(expected, actual):
                return f"{path}: array values differ"
        elif np.ascontiguousarray(expected).tobytes() != np.ascontiguousarray(actual).tobytes():
            return f"{path}: array bytes differ"
        return None
    if isinstance(expected, (float, np.floating)) and isinstance(actual, (float, np.floating)):
        if math.isnan(float(expected)) and math.isnan(float(actual)):
            return None
    try:
        comparison = expected == actual
        if isinstance(comparison, torch.Tensor):
            if comparison.numel() != 1:
                return f"{path}: tensor-valued equality mismatch"
            equal = bool(comparison.item())
        elif isinstance(comparison, np.ndarray):
            if comparison.ndim != 0:
                return f"{path}: ndarray-valued equality mismatch"
            equal = bool(comparison.item())
        else:
            equal = bool(comparison)
    except (RuntimeError, ValueError, TypeError):
        return f"{path}: values are not safely comparable"
    if not equal:
        return f"{path}: values differ"
    return None


@dataclass(frozen=True)
class CaptureVerification:
    """Result of comparing a hooked reference run with its un-hooked baseline."""

    trace: ReferenceCaptureTrace
    output: Any
    output_unchanged: bool
    rng_unchanged: bool
    output_mismatch: str | None = None
    rng_mismatch: str | None = None

    @property
    def passed(self) -> bool:
        return self.output_unchanged and self.rng_unchanged


def verify_reference_capture(
    pipeline: Any,
    run: Callable[[], Any],
    *,
    revision: str,
    inputs: Mapping[str, torch.Tensor | TensorRecord],
    generators: torch.Generator | Sequence[torch.Generator] = (),
    layout: str = "captured",
) -> CaptureVerification:
    """Run baseline and hooked calls, checking outputs and both RNG state kinds."""
    _require(callable(run), "run must be callable")
    if isinstance(generators, torch.Generator):
        validated_generators = (generators,)
    else:
        _require(
            not isinstance(generators, (str, bytes)) and isinstance(generators, Sequence),
            "generators must be a torch.Generator or a sequence of them",
        )
        validated_generators = tuple(generators)
    for index, generator in enumerate(validated_generators):
        _require(
            isinstance(generator, torch.Generator),
            f"generators[{index}] must be a torch.Generator",
        )

    initial_rng = _snapshot_rng(validated_generators)
    hooks = ReferenceCaptureHooks(
        pipeline,
        revision=revision,
        inputs=inputs,
        layout=layout,
    )
    _restore_rng(initial_rng, validated_generators)
    baseline_output = run()
    baseline_rng = _snapshot_rng(validated_generators)
    baseline_frozen = _clone_output(baseline_output, to_cpu=True)
    del baseline_output

    _restore_rng(initial_rng, validated_generators)
    with hooks:
        hooked_output = run()
    hooked_rng = _snapshot_rng(validated_generators)
    trace = hooks.trace()

    output_mismatch = _output_mismatch(
        baseline_frozen,
        _clone_output(hooked_output, copy_tensors=False),
    )
    rng_mismatch = _rng_mismatch(baseline_rng, hooked_rng)
    return CaptureVerification(
        trace=trace,
        output=hooked_output,
        output_unchanged=output_mismatch is None,
        rng_unchanged=rng_mismatch is None,
        output_mismatch=output_mismatch,
        rng_mismatch=rng_mismatch,
    )
