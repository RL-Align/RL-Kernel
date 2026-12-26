# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Versioned LTX-2.5 evidence: manifest, tensor, step and verdict records (RFC #1208 row 02).

A record is checked when it is built or read, and an ``EvidenceError`` names the first invalid
one by path. The records hold tensor digests, not tensors. The check finds records that contradict
the manifest or each other; only a replay (row 22) can tell that a recorded value is wrong.

This module does not check that ``EvidenceManifest.runtime`` matches the approved profile that
``profiles.execution`` names, and it sets no numeric limits. Both belong to row 07.
"""

from __future__ import annotations

import collections.abc
import contextlib
import ctypes
import functools
import hashlib
import itertools
import json
import math
import re
import types
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from reprlib import repr as _short
from typing import Annotated, Any, Literal, TypeVar, Union, get_args, get_origin, get_type_hints

import torch

from rl_engine.models.ltx.guidance import GuidanceParams, GuidancePlan, Perturbation, plan_guidance
from rl_engine.models.ltx.schedule import STREAM_NAMES
from rl_engine.validation.cross_config._execution import canonical_fingerprint
from rl_engine.validation.cross_config._json import strict_json_loads

SCHEMA_VERSION: Literal["ltx-2.5-evidence-v1"] = "ltx-2.5-evidence-v1"

REQUIRED_RUNTIME = (
    "device_kind",
    "device_name",
    "torch_version",
    "compute_dtype",
    "attention_route",
    "max_batch_size",
    "tf32",
    "deterministic",
)

# Inputs that a manifest with a trajectory plan records for each stream.
LATENT_INPUTS = ("initial_noise", "initial_latent", "clean_latent")
REQUIRED_INPUTS = (*LATENT_INPUTS, "denoise_mask", "positions", "context_positive")
# Inputs that it records or lists in ``absent_inputs``. The reference rollout passes no context
# mask and the trainer passes one, so leaving the entry out would be ambiguous.
OPTIONAL_INPUTS = ("context_mask", "attention_mask", "keyframes_mask")

TENSOR_DTYPES = "float64 float32 float16 bfloat16 int64 int32 int16 int8 uint8 bool".split()
TENSOR_FORMAT = ("layout", "dtype", "shape")

Stream = Literal["video", "audio"]
Mode = Literal["bitwise", "bounded", "report_only"]
Layout = Annotated[str, "may be empty"]  # every other string of a record is nonempty
RecordT = TypeVar("RecordT", bound="_Record")


class EvidenceError(ValueError):
    """An invalid record. ``path`` locates it, for example ``steps[7].passes[1].pass_id``."""

    def __init__(self, path: str, reason: str) -> None:
        super().__init__(path, reason)
        self.path, self.reason = path, reason

    def __str__(self) -> str:
        return f"{self.path}: {self.reason}" if self.path else self.reason


def _require(condition: bool, path: str, reason: str) -> None:
    if not condition:
        raise EvidenceError(path, reason)


def _require_equal(path: str, actual: object, expected: object) -> None:
    if actual != expected:
        raise EvidenceError(path, f"is {actual!r}, expected {expected!r}")


def _require_sha256(path: str, value: str) -> None:
    _require(re.fullmatch("[0-9a-f]{64}", value) is not None, path, "is not a SHA-256 digest")


@contextlib.contextmanager
def _at(prefix: str) -> Iterator[None]:
    """Prefix the path of any error raised inside, so that each level only knows its own part."""
    try:
        yield
    except EvidenceError as error:
        separator = "." if prefix and error.path and error.path[0] != "[" else ""
        raise EvidenceError(f"{prefix}{separator}{error.path}", error.reason) from None


@functools.lru_cache(maxsize=None)
def _field_types(kind: Any) -> dict[str, Any]:
    hints = get_type_hints(kind, include_extras=True)
    return {field.name: hints[field.name] for field in fields(kind)}


def _read(kind: Any, value: Any, from_json: bool) -> Any:
    """Check ``value`` against a field type and return it.

    With ``from_json``, arrays and objects become tuples and records. Otherwise they must have
    the declared Python type already. Numbers are never converted, because 24 and 24.0 have
    different digests.
    """
    origin, args = get_origin(kind), get_args(kind)
    if origin in (Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        choices = [arg for arg in args if arg is not type(None)]
        if len(choices) > 1:
            names = ", ".join(choice.__name__ for choice in choices)
            _require(type(value) in choices, "", f"must be one of {names}, got {_short(value)}")
            return _read(type(value), value, from_json)
        return _read(choices[0], value, from_json)
    if origin is Annotated:
        _require(type(value) is str, "", f"must be a str, got {_short(value)}")
        return value
    if origin is Literal:
        _require(value in args, "", f"must be one of {args}, got {_short(value)}")
        return value
    if origin is tuple:
        return tuple(_read_items(args, value, from_json))
    if origin is collections.abc.Mapping:
        _require(isinstance(value, Mapping), "", f"must be a mapping, got {_short(value)}")
        items = {}
        for key, item in value.items():
            _read(str, key, from_json)
            with _at(key):
                items[key] = _read(args[1], item, from_json)
        return types.MappingProxyType(items)
    if is_dataclass(kind):
        return _read_record(kind, value, from_json)
    _require(type(value) is kind, "", f"must be a {kind.__name__}, got {_short(value)}")
    _require(kind is not str or value.strip() != "", "", "must be nonempty")
    _require(kind is not float or math.isfinite(value), "", f"must be finite, got {value}")
    return value


def _read_items(args: tuple[Any, ...], value: Any, from_json: bool) -> Iterator[Any]:
    expected = list if from_json else tuple
    _require(type(value) is expected, "", f"must be a {expected.__name__}, got {_short(value)}")
    kinds = args if args[-1] is not Ellipsis else args[:1] * len(value)
    _require(len(value) == len(kinds), "", f"must have {len(kinds)} items, got {len(value)}")
    for i, (kind, item) in enumerate(zip(kinds, value, strict=True)):
        with _at(f"[{i}]"):
            item = _read(kind, item, from_json)
        yield item


def _read_record(kind: Any, value: Any, from_json: bool) -> Any:
    if not from_json:
        _require(type(value) is kind, "", f"must be a {kind.__name__}, got {_short(value)}")
        if not isinstance(value, _Record):  # a row 05 dataclass, which checks no types
            for name, field_type in _field_types(kind).items():
                with _at(name):
                    _read(field_type, getattr(value, name), from_json)
        return value

    _require(type(value) is dict, "", f"must be an object, got {_short(value)}")
    read: dict[str, Any] = {}
    for name, field_type in _field_types(kind).items():
        _require(name in value, name, "is missing")
        in_order = name == getattr(kind, "_in_order", "")
        context = kind._prepare(read) if in_order else None
        with _at(name):
            if in_order:
                # Check each item before reading the next, so that the first fault is reported.
                items: list[Any] = []
                for item in _read_items(get_args(field_type), value[name], from_json):
                    items.append(item)
                    kind._check_item(len(items) - 1, items, read, context)
                read[name] = tuple(items)
            else:
                read[name] = _read(field_type, value[name], from_json)
    for name in value:
        _require(name in read, name, "is an unknown field")
    try:
        return kind(**read)
    except EvidenceError:
        raise
    except ValueError as error:
        raise EvidenceError("", str(error)) from error


def _plain(value: Any) -> Any:
    """Return the JSON form of a checked value."""
    if is_dataclass(value):
        return {field.name: _plain(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    return value


class _Record:
    """Base of the evidence dataclasses: type checks, JSON and record-specific rules."""

    # The tuple field, if any, whose items depend on the fields and items before them.
    _in_order = ""

    def __post_init__(self) -> None:
        kind: Any = type(self)
        for name, field_type in _field_types(kind).items():
            with _at(name):
                object.__setattr__(self, name, _read(field_type, getattr(self, name), False))
        context = self._prepare(vars(self))
        items = getattr(self, self._in_order, ())
        with _at(self._in_order):
            for index in range(len(items)):
                self._check_item(index, items, vars(self), context)
        self._validate()

    def _validate(self) -> None:
        """Check the rules that the field types do not express."""

    @classmethod
    def _prepare(cls, read: Mapping[str, Any]) -> Any:
        """Check the fields before the ``_in_order`` one. Every ``_check_item`` gets the result."""

    @classmethod
    def _check_item(
        cls, index: int, items: Sequence[Any], read: Mapping[str, Any], context: Any
    ) -> None:
        """Check one item against the ones before it and the fields read so far."""

    def to_json(self) -> str:
        return json.dumps(_plain(self), allow_nan=False)

    @classmethod
    def from_json(cls: type[RecordT], text: str) -> RecordT:
        try:
            document = strict_json_loads(text)
        except (ValueError, RecursionError) as error:
            raise EvidenceError("", f"invalid JSON: {error}") from error
        return _read(cls, document, from_json=True)


@dataclass(frozen=True)
class TensorRecord(_Record):
    """The identity of one tensor. ``layout`` has one distinct capital letter per axis.

    The digest covers layout, dtype, shape and bits, so an axis swap or -0.0 changes it. The
    layout letters and the stream are the caller's claim: a digest cannot prove them. A scalar
    has layout ``""`` and shape ``()``.
    """

    name: str
    stream: Stream | None
    layout: Layout
    dtype: str
    shape: tuple[int, ...]
    sha256: str
    nonfinite_count: int
    nonzero_count: int

    def _validate(self) -> None:
        _require(self.dtype in TENSOR_DTYPES, "dtype", f"{self.dtype!r} is not supported")
        _require(min(self.shape, default=1) > 0, "shape", f"{self.shape} holds no elements")
        letters = set(self.layout)
        _require(
            len(letters) == len(self.layout) == len(self.shape)
            and re.fullmatch("[A-Z]*", self.layout) is not None,
            "layout",
            f"{self.layout!r} must give one distinct capital letter to each axis of {self.shape}",
        )
        _require_sha256("sha256", self.sha256)
        # NaN and Inf are nonzero.
        limits = {"nonzero_count": self.numel, "nonfinite_count": self.nonzero_count}
        for name, limit in limits.items():
            count = getattr(self, name)
            _require(0 <= count <= limit, name, f"{count} is outside [0, {limit}]")

    @classmethod
    def capture(
        cls, tensor: torch.Tensor, *, name: str, layout: str, stream: Stream | None = None
    ) -> TensorRecord:
        """Hash a dense copy of ``tensor`` on the CPU and count its nonfinite and nonzero values."""
        dtype, shape = str(tensor.dtype).replace("torch.", ""), tuple(tensor.shape)
        _require(dtype in TENSOR_DTYPES, "dtype", f"{dtype!r} is not supported")
        # ``contiguous`` would return a one-element view with its stride, which has no byte view.
        dense = tensor.detach().cpu().clone(memory_format=torch.contiguous_format)
        digest = hashlib.sha256(json.dumps([layout, dtype, shape], separators=(",", ":")).encode())
        digest.update(dense.view(-1).view(torch.uint8).numpy())
        nonfinite = int((~torch.isfinite(dense)).sum())
        nonzero = int(torch.count_nonzero(dense))
        return cls(name, stream, layout, dtype, shape, digest.hexdigest(), nonfinite, nonzero)

    def same_tensor(self, other: TensorRecord) -> bool:
        """Compare identities and ignore the names."""
        names = (*TENSOR_FORMAT, "sha256")
        return all(getattr(self, name) == getattr(other, name) for name in names)

    @property
    def numel(self) -> int:
        return math.prod(self.shape)


@dataclass(frozen=True)
class StreamTensors(_Record):
    """One boundary's tensor for each stream. Only a disabled stream's prediction is ``None``."""

    video: TensorRecord | None
    audio: TensorRecord | None

    def _validate(self) -> None:
        for stream, record in self.recorded():
            _require_equal(f"{stream}.stream", record.stream, stream)

    def recorded(self) -> Iterator[tuple[str, TensorRecord]]:
        for stream in STREAM_NAMES:
            record = getattr(self, stream)
            if record is not None:
                yield stream, record

    def get(self, stream: str) -> TensorRecord:
        record = getattr(self, stream)
        _require(record is not None, stream, "is missing")
        return record


@dataclass(frozen=True)
class ProfileIds(_Record):
    """The execution, base-model and adapter profiles that a run declares."""

    execution: str
    base: str
    adapter: str | None


@dataclass(frozen=True)
class ComponentIdentity(_Record):
    """One released file: where it was published, at which revision, and its SHA-256."""

    repo: str
    revision: str
    sha256: str

    def _validate(self) -> None:
        _require_sha256("sha256", self.sha256)


@dataclass(frozen=True)
class AdapterIdentity(_Record):
    """A LoRA file, the transformer file it was trained on and how the run applied it."""

    sha256: str
    base_sha256: str
    merge_mode: Literal["unmerged", "fused"]
    rank: int
    alpha: float
    strength: float

    def _validate(self) -> None:
        _require_sha256("sha256", self.sha256)
        _require_sha256("base_sha256", self.base_sha256)
        _require(self.rank > 0, "rank", f"must be positive, got {self.rank}")


@dataclass(frozen=True)
class TrajectoryPlan(_Record):
    """The planned rollout. The sigma grid fixes its length, whatever steps are recorded."""

    height: int
    width: int
    num_frames: int
    fps: float
    sigmas: tuple[float, ...]
    video_guidance: GuidanceParams
    audio_guidance: GuidanceParams
    force_uncond_pass: bool

    def _validate(self) -> None:
        for name in ("height", "width", "num_frames", "fps"):
            value = getattr(self, name)
            _require(value > 0, name, f"must be positive, got {value}")
        _require(len(self.sigmas) >= 2, "sigmas", "must hold at least two values")
        for i, sigma in enumerate(self.sigmas):
            path = f"sigmas[{i}]"
            _require(ctypes.c_float(sigma).value == sigma, path, f"{sigma!r} is not a float32")
            _require(sigma >= 0, path, f"must not be negative, got {sigma!r}")
            _require(i == 0 or sigma < self.sigmas[i - 1], path, "must decrease")

    @property
    def num_steps(self) -> int:
        return len(self.sigmas) - 1

    def guidance(self, index: int) -> GuidancePlan:
        return plan_guidance(
            self.video_guidance, self.audio_guidance, index, self.force_uncond_pass
        )


@dataclass(frozen=True)
class EvidenceManifest(_Record):
    """What ran, on what and from which inputs.

    ``license_id`` names the accepted terms of the released files. ``components`` maps a role to
    its file. ``runtime`` and ``inputs`` accept entries beyond the required ones.
    ``absent_inputs`` names inputs that the run did without, as ``"video.context_mask"``.
    ``plan`` is ``None`` for evidence without denoising steps.

    ``run_id`` names one execution and ``entry_point`` the code that it called; ``"operator"`` is
    an isolated operator or block. Runs that are compared may differ in both. They are the
    producer's claim: they keep a run from being compared with itself by mistake.

    ``state_source`` tells where the latent of each step comes from: ``"own"`` is the run's
    previous ``next_latent``, ``"reference"`` the state that the reference run recorded. Rows 20
    and 23 grade against the official run with ``"reference"`` (RFC section 3, rule 4). Row 23's
    free-running rollout and its replay use ``"own"``.
    """

    schema_version: Literal["ltx-2.5-evidence-v1"]
    case_id: str
    fixture_version: str
    split: str
    seed: int
    run_id: str
    producer: Literal["official", "native"]
    entry_point: Literal["rollout", "replay", "training", "operator"]
    state_source: Literal["own", "reference"]
    code_repo: str
    code_revision: str
    profiles: ProfileIds
    license_id: str
    components: Mapping[str, ComponentIdentity]
    adapter: AdapterIdentity | None
    runtime: Mapping[str, str | int | float | bool]
    inputs: tuple[TensorRecord, ...]
    absent_inputs: tuple[str, ...]
    plan: TrajectoryPlan | None

    def _validate(self) -> None:
        _require("transformer" in self.components, "components", "has no 'transformer' entry")
        _require(
            (self.profiles.adapter is None) == (self.adapter is None),
            "profiles.adapter",
            f"is {self.profiles.adapter!r}, but adapter is {self.adapter}",
        )
        if self.adapter is not None:
            base = self.components["transformer"].sha256
            _require_equal("adapter.base_sha256", self.adapter.base_sha256, base)
        for key in REQUIRED_RUNTIME:
            _require(key in self.runtime, f"runtime.{key}", "is missing")
        dtype = self.runtime["compute_dtype"]
        _require(dtype in TENSOR_DTYPES, "runtime.compute_dtype", f"{dtype!r} is not supported")
        batch = self.runtime["max_batch_size"]
        _require(
            type(batch) is int and batch > 0,
            "runtime.max_batch_size",
            f"must be a positive int, got {batch!r}",
        )
        self._validate_inputs()

    def _validate_inputs(self) -> None:
        _require_unique("inputs", self.inputs)
        for i, record in enumerate(self.inputs):
            _require_finite(f"inputs[{i}]", record)
        recorded = {_input_key(record.name, record.stream) for record in self.inputs}
        for i, key in enumerate(self.absent_inputs):
            path = f"absent_inputs[{i}]"
            _require(key not in recorded, path, f"{key} is also recorded")
            _require(key not in self.absent_inputs[:i], path, f"is a duplicate {key}")
        if self.plan is None:
            return

        negative, runs_uncond = ("context_negative",), "uncond" in self.plan.guidance(0).pass_ids
        required = REQUIRED_INPUTS + (negative if runs_uncond else ())
        may_be_absent = OPTIONAL_INPUTS + (() if runs_uncond else negative)
        batch = self.input("initial_latent", "video").shape[0]
        for stream in STREAM_NAMES:
            for name in required:
                self.input(name, stream)
            for name in may_be_absent:
                key = _input_key(name, stream)
                _require(
                    key in recorded or key in self.absent_inputs,
                    "absent_inputs",
                    f"{key} is neither recorded nor listed as absent",
                )
            latent = self.input("initial_latent", stream)
            for name in LATENT_INPUTS:
                record = self.input(name, stream)
                path = f"inputs[{self.inputs.index(record)}]"
                _require_same_fields(path, record, latent, TENSOR_FORMAT)
            path = f"inputs[{self.inputs.index(latent)}].shape"
            _require(latent.shape[0] == batch, path, f"batch size is not video's {batch}")
            mask = self.input("denoise_mask", stream)
            with _at(f"inputs[{self.inputs.index(mask)}]"):
                _require_equal("dtype", mask.dtype, "float32")
                _require_equal("shape", mask.shape, (*latent.shape[:2], 1))

    def input(self, name: str, stream: str | None) -> TensorRecord:
        for record in self.inputs:
            if (record.name, record.stream) == (name, stream):
                return record
        raise EvidenceError("inputs", f"{_input_key(name, stream)} is missing")

    @property
    def sha256(self) -> str:
        return canonical_fingerprint(_plain(self))


def _input_key(name: str, stream: str | None) -> str:
    return name if stream is None else f"{stream}.{name}"


def _require_finite(path: str, record: TensorRecord) -> None:
    count = record.nonfinite_count
    _require(count == 0, f"{path}.nonfinite_count", f"{record.name} has {count} nonfinite values")


def _require_same_fields(path: str, actual: Any, expected: Any, names: Iterable[str] = ()) -> None:
    """Compare the named fields of two records, or all of them."""
    with _at(path):
        for name in names or [field.name for field in fields(expected)]:
            _require_equal(name, getattr(actual, name), getattr(expected, name))


def _require_unique(path: str, records: tuple[TensorRecord, ...]) -> None:
    seen: set[str] = set()
    for i, record in enumerate(records):
        key = _input_key(record.name, record.stream)
        _require(key not in seen, f"{path}[{i}]", f"is a duplicate {key}")
        seen.add(key)


def _validate_boundaries(record: PassRecord | StepRecord, boundaries: tuple[str, ...]) -> None:
    for boundary in boundaries:
        for stream, tensor in getattr(record, boundary).recorded():
            path = f"{boundary}.{stream}"
            _require_equal(f"{path}.name", tensor.name, boundary)
            _require_finite(path, tensor)


@dataclass(frozen=True)
class PassRecord(_Record):
    """One logical guidance pass. ``captures`` holds tensors from inside the model call."""

    pass_id: str
    negative_context: bool
    perturbations: tuple[Perturbation, ...]
    velocity: StreamTensors
    clean: StreamTensors
    captures: tuple[TensorRecord, ...]

    def _validate(self) -> None:
        _validate_boundaries(self, ("velocity", "clean"))
        _require_unique("captures", self.captures)
        for i, record in enumerate(self.captures):
            _require_finite(f"captures[{i}]", record)


@dataclass(frozen=True)
class StepRecord(_Record):
    """One denoising step. ``model_calls`` lists the ``(pass_id, sample)`` rows of each call.

    ``guided`` is the guidance result, ``blended`` applies the denoise mask to it, and
    ``next_latent`` is the Euler update.
    """

    index: int
    sigma: float
    sigma_next: float
    profiles: ProfileIds
    video_enabled: bool
    audio_enabled: bool
    model_calls: tuple[tuple[tuple[str, int], ...], ...]
    latent: StreamTensors
    passes: tuple[PassRecord, ...]
    guided: StreamTensors
    blended: StreamTensors
    next_latent: StreamTensors

    def _validate(self) -> None:
        boundaries = ("latent", "guided", "blended", "next_latent")
        for boundary, stream in itertools.product(boundaries, STREAM_NAMES):
            with _at(boundary):
                getattr(self, boundary).get(stream)
        _validate_boundaries(self, boundaries)

    def tensors(self) -> Iterator[tuple[str, TensorRecord]]:
        """Yield each tensor with its path, in execution order."""

        def streams(path: str, tensors: StreamTensors) -> Iterator[tuple[str, TensorRecord]]:
            return ((f"{path}.{stream}", record) for stream, record in tensors.recorded())

        yield from streams("latent", self.latent)
        for i, step_pass in enumerate(self.passes):
            for j, record in enumerate(step_pass.captures):
                yield f"passes[{i}].captures[{j}]", record
            yield from streams(f"passes[{i}].velocity", step_pass.velocity)
            yield from streams(f"passes[{i}].clean", step_pass.clean)
        yield from streams("guided", self.guided)
        yield from streams("blended", self.blended)
        yield from streams("next_latent", self.next_latent)


def step_digest(step: StepRecord, previous_digest: str) -> str:
    """Chain ``step`` to the digest before it. The chain starts from ``manifest.sha256``."""
    return canonical_fingerprint({"previous": previous_digest, "step": _plain(step)})


def check_step(
    step: StepRecord,
    manifest: EvidenceManifest,
    previous: StepRecord | None,
    index: int,
    path: str,
) -> None:
    """Check one step against the manifest's plan and the step before it.

    With ``state_source="reference"`` a step need not start from the previous ``next_latent``;
    ``EvidenceReport`` compares its latent with the reference run instead. A disabled stream
    reuses the run's own previous ``guided`` with either source, because only the latent is fed.

    The outputs of a step have the latent's dtype in a free run, and ``runtime.compute_dtype`` in
    a fed run: an FP32 run keeps the BF16 states that it was fed. ``velocity`` has whatever dtype
    the model returned.
    """
    with _at(path):
        plan = manifest.plan
        num_steps = 0 if plan is None else plan.num_steps
        if plan is None or index >= num_steps:
            raise EvidenceError("", f"is unexpected, the manifest plans {num_steps} steps")
        guidance = plan.guidance(index)
        _require_equal("index", step.index, index)
        _require_equal("sigma", step.sigma, plan.sigmas[index])
        _require_equal("sigma_next", step.sigma_next, plan.sigmas[index + 1])
        _require_same_fields("profiles", step.profiles, manifest.profiles)
        _require_same_fields("", step, guidance, ("video_enabled", "audio_enabled"))

        linked = index == 0 or manifest.state_source == "own"
        source = "the initial_latent input" if index == 0 else f"steps[{index - 1}].next_latent"
        for stream in STREAM_NAMES:
            latent, initial = step.latent.get(stream), manifest.input("initial_latent", stream)
            _require_same_fields(f"latent.{stream}", latent, initial, TENSOR_FORMAT)
            before = initial if previous is None else previous.next_latent.get(stream)
            connected = not linked or latent.same_tensor(before)
            _require(connected, f"latent.{stream}", f"is not {source}")
        fed = manifest.state_source == "reference"
        dtypes = {
            stream: str(manifest.runtime["compute_dtype"]) if fed else latent.dtype
            for stream, latent in step.latent.recorded()
        }
        _check_passes(step, guidance, dtypes)
        batch_size = step.latent.get("video").shape[0]
        calls = guidance.microbatches(batch_size, int(manifest.runtime["max_batch_size"]))
        _require_equal("model_calls", step.model_calls, calls)
        for stream in STREAM_NAMES:
            latent = step.latent.get(stream)
            for boundary in ("guided", "blended", "next_latent"):
                record, path = getattr(step, boundary).get(stream), f"{boundary}.{stream}"
                _require_same_fields(path, record, latent, ("layout", "shape"))
                _require_equal(f"{path}.dtype", record.dtype, dtypes[stream])
            if previous is not None and not getattr(step, f"{stream}_enabled"):
                _require(
                    step.guided.get(stream).same_tensor(previous.guided.get(stream)),
                    f"guided.{stream}",
                    f"is not steps[{index - 1}].guided, but the stream is disabled",
                )


def _check_passes(step: StepRecord, guidance: GuidancePlan, dtypes: Mapping[str, str]) -> None:
    for i, expected in enumerate(guidance.passes):
        _require(i < len(step.passes), f"passes[{i}]", f"is missing, expected {expected.pass_id!r}")
        actual = step.passes[i]
        _require_same_fields(f"passes[{i}]", actual, expected)
        for boundary, stream in itertools.product(("velocity", "clean"), STREAM_NAMES):
            tensors, path = getattr(actual, boundary), f"passes[{i}].{boundary}"
            if getattr(step, f"{stream}_enabled"):
                with _at(path):
                    record, latent = tensors.get(stream), step.latent.get(stream)
                    _require_same_fields(stream, record, latent, ("layout", "shape"))
                    if boundary == "clean":
                        _require_equal(f"{stream}.dtype", record.dtype, dtypes[stream])
            else:
                absent = getattr(tensors, stream) is None
                _require(absent, f"{path}.{stream}", "is recorded, but the stream is disabled")
    count = len(guidance.passes)
    _require(len(step.passes) == count, f"passes[{count}]", "is unexpected")


def trace_digest(
    manifest: EvidenceManifest, captures: tuple[TensorRecord, ...], step_digests: tuple[str, ...]
) -> str:
    content = {"manifest": manifest, "captures": captures, "step_digests": step_digests}
    return canonical_fingerprint({name: _plain(value) for name, value in content.items()})


@dataclass(frozen=True)
class EvidenceTrace(_Record):
    """One run: its manifest, its denoising steps and any tensors captured outside of them.

    ``step_digests`` chains the steps to the manifest. ``sha256`` covers the manifest, the
    captures and that chain, and so every value of the trace. A writer can compute it without
    holding the steps.
    """

    manifest: EvidenceManifest
    captures: tuple[TensorRecord, ...]
    step_digests: tuple[str, ...]
    steps: tuple[StepRecord, ...]
    sha256: str

    _in_order = "steps"

    @classmethod
    def seal(
        cls,
        manifest: EvidenceManifest,
        steps: tuple[StepRecord, ...] = (),
        captures: tuple[TensorRecord, ...] = (),
    ) -> EvidenceTrace:
        """Build a trace and compute its digest chain."""
        digests = [manifest.sha256]
        for step in steps:
            digests.append(step_digest(step, digests[-1]))
        chain = tuple(digests[1:])
        return cls(manifest, captures, chain, steps, trace_digest(manifest, captures, chain))

    @classmethod
    def _check_item(
        cls, index: int, items: Sequence[Any], read: Mapping[str, Any], context: Any
    ) -> None:
        step, manifest, digests = items[index], read["manifest"], read["step_digests"]
        check_step(step, manifest, items[index - 1] if index else None, index, f"[{index}]")
        _require(index < len(digests), f"[{index}]", "has no entry in step_digests")
        previous = digests[index - 1] if index else manifest.sha256
        _require(
            step_digest(step, previous) == digests[index],
            f"[{index}]",
            f"its digest is not step_digests[{index}]",
        )

    def _validate(self) -> None:
        count, plan = len(self.steps), self.manifest.plan
        num_steps = 0 if plan is None else plan.num_steps
        _require(count == num_steps, f"steps[{count}]", f"is missing, expected {num_steps} steps")
        _require(count == len(self.step_digests), f"step_digests[{count}]", "has no step")
        _require_unique("captures", self.captures)
        digest = trace_digest(self.manifest, self.captures, self.step_digests)
        _require(self.sha256 == digest, "sha256", "is not this trace's digest")

    @functools.cached_property
    def records(self) -> dict[str, TensorRecord]:
        return dict(self.tensors())

    def tensors(self) -> Iterator[tuple[str, TensorRecord]]:
        """Yield every tensor with its path: the inputs, the captures, then each step in order."""
        for i, record in enumerate(self.manifest.inputs):
            yield f"manifest.inputs[{i}]", record
        for i, record in enumerate(self.captures):
            yield f"captures[{i}]", record
        for i, step in enumerate(self.steps):
            for path, record in step.tensors():
                yield f"steps[{i}].{path}", record


def verify_tensors(trace: EvidenceTrace, tensors: Mapping[str, torch.Tensor]) -> None:
    """Compare stored tensors, keyed by the paths of ``trace.tensors()``, with their records."""
    known = set()
    for path, record in trace.tensors():
        with _at(path):
            _require(path in tensors, "", "is missing")
            actual = TensorRecord.capture(
                tensors[path], name=record.name, layout=record.layout, stream=record.stream
            )
            _require_same_fields("", actual, record, TENSOR_FORMAT)
            _require(actual == record, "", "its bytes do not match the recorded digest")
        known.add(path)
    for path in tensors:
        _require(path in known, path, "is not a tensor of this trace")


@dataclass(frozen=True)
class ComparisonMetrics(_Record):
    """What a comparator measured. Row 07 defines the comparators and the meaning of a violation.

    ``mismatched_elements`` counts elements whose bits differ, so between tensors of one dtype it
    is zero exactly when the digests are equal, and then every distance is zero too. Tensors of
    different dtypes are compared by value. A distance is ``None`` when nonfinite values leave it
    undefined.
    """

    numel: int
    nonfinite_candidate: int
    nonfinite_reference: int
    mismatched_elements: int
    first_mismatch: tuple[int, ...] | None
    violations: int
    max_abs: float | None
    max_abs_over_rms: float | None
    rel_l2: float | None
    epsilon: float

    def _validate(self) -> None:
        for name in ("nonfinite_candidate", "nonfinite_reference", "mismatched_elements"):
            value = getattr(self, name)
            _require(0 <= value <= self.numel, name, f"{value} is outside [0, {self.numel}]")
        for name in ("violations", "max_abs", "max_abs_over_rms", "rel_l2"):
            value = getattr(self, name)
            _require(value is None or value >= 0, name, f"must not be negative, got {value}")
        _require(self.epsilon > 0, "epsilon", f"must be positive, got {self.epsilon}")
        _require(
            (self.first_mismatch is None) == (self.mismatched_elements == 0),
            "first_mismatch",
            f"is {self.first_mismatch}, but {self.mismatched_elements} elements differ",
        )

    @property
    def is_finite(self) -> bool:
        distances = (self.max_abs, self.max_abs_over_rms, self.rel_l2)
        return self.nonfinite_candidate == self.nonfinite_reference == 0 and None not in distances

    def as_close_as(self, other: ComparisonMetrics) -> bool:
        """Whether these distances to an FP32 run are no larger than those of the official run.

        An official run with a relative L2 of 1 or more excuses nothing, as all zeros would pass.
        """
        if other.rel_l2 is None or other.rel_l2 >= 1:
            return False
        pairs = ((self.max_abs, other.max_abs), (self.rel_l2, other.rel_l2))
        return all(a is not None and b is not None and a <= b for a, b in pairs)


@dataclass(frozen=True)
class VerdictRecord(_Record):
    """The comparison of one tensor. ``path`` is its path in both traces.

    ``bitwise`` passes when the digests are equal and all values are finite. ``bounded`` passes
    within the limit that ``limit_id`` names. ``report_only`` never passes or fails.

    ``candidate_vs_fp32`` and ``reference_vs_fp32`` compare each side with ``fp32``, the tensor
    of an FP32 run on the same input. RFC section 3, rule 2 lets a tensor over its limit pass when
    the candidate is at least as close to that tensor as the reference is, and the reference is
    less than 100% away from it in relative L2. Rule 6 overrides both: where the reference is all
    zeros, only an all-zero candidate passes.

    Layout and shape must match for metrics, but the dtypes may differ: a BF16 result is graded
    against an FP32 reference as it is. In a bounded verdict the reference must be the wider one,
    because a wider candidate means an unexpected cast.
    """

    path: str
    mode: Mode
    comparator: str
    limit_id: str | None
    candidate: TensorRecord
    reference: TensorRecord
    metrics: ComparisonMetrics | None
    fp32: TensorRecord | None
    candidate_vs_fp32: ComparisonMetrics | None
    reference_vs_fp32: ComparisonMetrics | None
    status: Literal["pass", "fail", "reported"]

    def _validate(self) -> None:
        candidate, reference, fp32 = self.candidate, self.reference, self.fp32
        _require_same_fields("reference", reference, candidate, ("name", "stream"))
        if self.metrics is not None:
            _check_metrics("metrics", self.metrics, candidate, reference)
        if fp32 is not None:
            _require_same_fields("fp32", fp32, candidate, ("name", "stream", "layout", "shape"))
            _require_equal("fp32.dtype", fp32.dtype, "float32")
        for name, record in (("candidate_vs_fp32", candidate), ("reference_vs_fp32", reference)):
            metrics = getattr(self, name)
            _require((metrics is None) == (fp32 is None), name, "must be present when fp32 is")
            if metrics is not None and fp32 is not None:
                _check_metrics(name, metrics, record, fp32)

        failure = self._failure()
        expected = "pass" if failure is None else "fail"
        if self.mode == "report_only":
            expected, failure = "reported", None
        reason = "" if failure is None else f": {failure}"
        _require(
            self.status == expected,
            "status",
            f"is {self.status!r}, expected {expected!r}{reason}",
        )

    def _failure(self) -> str | None:
        """Return why the tensor cannot pass, or ``None``."""
        metrics, candidate, reference = self.metrics, self.candidate, self.reference
        if self.mode == "bitwise":
            if candidate.nonfinite_count or reference.nonfinite_count:
                return "there are nonfinite values"
            return None if candidate.same_tensor(reference) else "the digests differ"
        if not _is_as_wide(reference.dtype, candidate.dtype):
            return f"a {reference.dtype} reference cannot grade a {candidate.dtype} candidate"
        if metrics is None:
            return "there are no metrics"
        if self.limit_id is None:
            return "there is no limit_id"
        if not metrics.is_finite:
            return "the metrics are nonfinite or incomplete"
        if reference.nonzero_count == 0 and candidate.nonzero_count:
            return "the reference is all zeros, but the candidate is not"
        native, official = self.candidate_vs_fp32, self.reference_vs_fp32
        if metrics.violations == 0:
            return None
        if native and official and native.is_finite and official.is_finite:
            if native.as_close_as(official):
                return None
        return f"{metrics.violations} violations of {self.limit_id}"


def _is_as_wide(dtype: str, other: str) -> bool:
    """Whether ``dtype`` holds every value of ``other``. Only floating dtypes may differ."""
    wide, narrow = getattr(torch, dtype), getattr(torch, other)
    floating = wide.is_floating_point and narrow.is_floating_point
    return wide == narrow or (floating and torch.promote_types(wide, narrow) == wide)


def _check_metrics(
    path: str, metrics: ComparisonMetrics, candidate: TensorRecord, reference: TensorRecord
) -> None:
    with _at(path):
        _require_same_fields("", reference, candidate, ("layout", "shape"))
        _require_equal("numel", metrics.numel, candidate.numel)
        for side, record in (("candidate", candidate), ("reference", reference)):
            name = f"nonfinite_{side}"
            _require_equal(name, getattr(metrics, name), record.nonfinite_count)
        first, shape = metrics.first_mismatch, candidate.shape
        inside = first is None or (
            len(first) == len(shape)
            and all(0 <= i < size for i, size in zip(first, shape, strict=True))
        )
        _require(inside, "first_mismatch", f"{first} is outside {shape}")
        if candidate.dtype != reference.dtype:
            return
        count, equal = metrics.mismatched_elements, candidate.same_tensor(reference)
        reason = "contradicts the digests"
        _require((count == 0) == equal, "mismatched_elements", f"{count} {reason}")
        for name in ("max_abs", "max_abs_over_rms", "rel_l2"):
            value = getattr(metrics, name)
            _require(not equal or value in (None, 0), name, f"{value} {reason}")


@dataclass(frozen=True)
class EvidenceReport(_Record):
    """The verdicts on two traces, in execution order.

    ``compared`` maps a tensor name to the mode of all its verdicts. ``"velocity"`` covers both
    streams and ``"audio.velocity"`` one. Every tensor with such a name needs a verdict in that
    mode, so a failure cannot be left out or relabelled.

    ``status`` is ``"pass"`` when every graded tensor passed. Bitwise and bounded verdicts are
    graded, and report-only ones do not count. It is ``"reported"`` when nothing was graded.
    ``first_failure`` is the path of the first tensor that failed.

    ``fp32`` is the run behind the FP32 exception of the verdicts: the reference's code in FP32
    on the same case, weights and inputs. A verdict can only use its tensor at the same path and,
    in a step, only if that step started from the reference's latents.

    A bounded verdict accepts any ``producer`` as the reference, since an operator may be graded
    against a native oracle. Rows 20 and 23 must also check that it is ``"official"``.

    A bounded verdict on a step tensor needs both runs to start that step from the same latents.
    A free-running candidate that has diverged can only be reported. A bitwise verdict accepts
    any ``state_source``: equal digests are equal bits, whatever the step was fed.
    """

    schema_version: Literal["ltx-2.5-evidence-v1"]
    compared: Mapping[str, Mode]
    candidate: EvidenceTrace
    reference: EvidenceTrace
    fp32: EvidenceTrace | None
    verdicts: tuple[VerdictRecord, ...]
    status: Literal["pass", "fail", "reported"]
    first_failure: str | None
    sha256: str

    _in_order = "verdicts"

    @classmethod
    def seal(
        cls,
        compared: Mapping[str, Mode],
        candidate: EvidenceTrace,
        reference: EvidenceTrace,
        verdicts: tuple[VerdictRecord, ...],
        fp32: EvidenceTrace | None = None,
    ) -> EvidenceReport:
        """Build a report and compute its status, first failure and digest."""
        content = dict(
            schema_version=SCHEMA_VERSION,
            compared=compared,
            candidate=candidate,
            reference=reference,
            fp32=fp32,
            verdicts=verdicts,
            **_outcome(verdicts),
        )
        digest = canonical_fingerprint({key: _plain(value) for key, value in content.items()})
        return cls(**content, sha256=digest)

    @classmethod
    def _prepare(cls, read: Mapping[str, Any]) -> list[tuple[str, Mode]]:
        """Check that the traces can be compared as declared, and list the expected verdicts."""
        compared, candidate, reference = read["compared"], read["candidate"], read["reference"]
        run_ids = {candidate.manifest.run_id: "candidate"}
        for side in ("reference", "fp32"):
            if read[side] is not None:
                run_id = read[side].manifest.run_id
                other = run_ids.setdefault(run_id, side)
                _require(other == side, f"{side}.manifest.run_id", f"{run_id!r} is the {other}")
        if read["fp32"] is not None:
            with _at("fp32.manifest"):
                _check_fp32_run(read["fp32"].manifest, reference.manifest)
        known = [
            {
                name
                for r in trace.records.values()
                for name in (r.name, _input_key(r.name, r.stream))
            }
            for trace in (candidate, reference)
        ]
        for name, mode in compared.items():
            with _at(f"compared.{name}"):
                stream, _, tensor_name = name.partition(".")
                twice = stream in STREAM_NAMES and tensor_name in compared
                _require(not twice, "", f"{tensor_name!r} already covers this stream")
                for names in known:
                    _require(name in names, "", "is the name of no tensor in one of the traces")
                _check_provenance(mode, candidate.manifest, reference.manifest)
        if candidate.manifest.state_source == "reference":
            for index in range(len(candidate.steps)):
                path = _state_difference(index, candidate, reference)
                _require(path is None, f"candidate.{path}", "is not the reference run's state")
        return _expected_verdicts(compared, candidate)

    @classmethod
    def _check_item(
        cls, index: int, items: Sequence[Any], read: Mapping[str, Any], context: Any
    ) -> None:
        verdict, candidate, reference = items[index], read["candidate"], read["reference"]
        with _at(f"[{index}]"):
            _require(index < len(context), "", "is unexpected")
            path, mode = context[index]
            _require_equal("path", verdict.path, path)
            _require_equal("mode", verdict.mode, mode)
            for side, trace in (("candidate", candidate), ("reference", reference)):
                stored = trace.records.get(path) == getattr(verdict, side)
                _require(stored, side, f"is not the tensor at {path} in that trace")
            fp32, step = read["fp32"], re.match(r"steps\[(\d+)\]", path)
            if mode == "bounded" and step is not None:
                state = _state_difference(int(step[1]), candidate, reference)
                _require(
                    state is None, "mode", f"'bounded' needs equal states, but {state} differs"
                )
            if verdict.fp32 is not None:
                stored = fp32 is not None and fp32.records.get(path) == verdict.fp32
                _require(stored, "fp32", f"is not the tensor at {path} in the FP32 trace")
                state = None if step is None else _state_difference(int(step[1]), fp32, reference)
                _require(state is None, "fp32", f"needs the reference's state, but {state} differs")

    def _validate(self) -> None:
        count = len(self.verdicts)
        for trace in (self.candidate, self.reference):
            missing = _expected_verdicts(self.compared, trace)[count:]
            _require(not missing, f"verdicts[{count}]", f"is missing, expected {missing[:1]}")
        for name, value in _outcome(self.verdicts).items():
            _require_equal(name, getattr(self, name), value)
        content = _plain(self)
        content.pop("sha256")
        _require(
            self.sha256 == canonical_fingerprint(content), "sha256", "is not this report's digest"
        )


def _expected_verdicts(
    compared: Mapping[str, Mode], trace: EvidenceTrace
) -> list[tuple[str, Mode]]:
    """Return the path and mode of every compared tensor, in execution order."""
    expected = []
    for path, record in trace.records.items():
        key = _input_key(record.name, record.stream)
        mode = compared.get(record.name) or compared.get(key)
        if mode is not None:
            expected.append((path, mode))
    return expected


def _outcome(verdicts: tuple[VerdictRecord, ...]) -> dict[str, Any]:
    failures = [verdict.path for verdict in verdicts if verdict.status == "fail"]
    passed = any(verdict.status == "pass" for verdict in verdicts)
    status = "fail" if failures else "pass" if passed else "reported"
    return {"status": status, "first_failure": failures[0] if failures else None}


def _state_difference(index: int, candidate: EvidenceTrace, reference: EvidenceTrace) -> str | None:
    """Return the path of the first latent of a step that the two runs do not share.

    Both streams count, because they feed the same model call.
    """
    for stream in STREAM_NAMES:
        path = f"steps[{index}].latent.{stream}"
        state = reference.records.get(path)
        if state is None or not candidate.records[path].same_tensor(state):
            return path
    return None


def _check_fp32_run(fp32: EvidenceManifest, reference: EvidenceManifest) -> None:
    _require_equal("producer", fp32.producer, reference.producer)
    _require_equal("runtime.compute_dtype", fp32.runtime["compute_dtype"], "float32")
    _require(fp32.runtime["tf32"] is False, "runtime.tf32", "must be off in an FP32 run")
    _check_provenance("bounded", fp32, reference)


def _check_provenance(mode: str, candidate: EvidenceManifest, reference: EvidenceManifest) -> None:
    """Require the same case and weights and, for a bitwise verdict, the same execution."""
    names = "case_id fixture_version split seed components adapter inputs plan".split()
    if mode == "bitwise":
        names += ["profiles", "runtime"]
    for name in names if mode != "report_only" else ():
        # Compare the JSON forms, because 0 == False in Python.
        a, b = (canonical_fingerprint(_plain(getattr(m, name))) for m in (candidate, reference))
        _require(a == b, "", f"{mode!r} needs equal manifests, but {name!r} differs")
