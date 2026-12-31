# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict CUDA execution profile for SANA-Video 2.5 (RFC #1177 row 07).

Scope: the session pins and checks process-wide settings (math flags, BLAS library, SDPA
backends, deterministic algorithms) for every CUDA operation it encloses. The route table
and operator trace cover only calls that report themselves through :func:`dispatch`;
nothing intercepts operators automatically. Each row that binds a kernel adds its route
and calls :func:`dispatch` at the call site, so an empty trace means that no bound kernel
ran, not that every operation was checked. Settings are compared with the profile at each
reported call and on exit, so code that changes a setting and restores it between two
reported calls is not seen.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence, cast

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from rl_engine.models.sana_video25.evidence import DTYPE_NAMES, compute_profile_digest
from rl_engine.runtime.policy import RLKernelMode, rl_kernel_mode

PROFILE_MODES = (RLKernelMode.STRICT, RLKernelMode.AUDIT)


class StrictProfileError(RuntimeError):
    """Raised when a process cannot enter, or did not keep, a strict profile."""


def _flag(owner: Any, name: str) -> tuple[Callable[[], Any], Callable[[Any], None]]:
    return (lambda: getattr(owner, name), lambda value: setattr(owner, name, value))


def _sdp(name: str) -> tuple[Callable[[], Any], Callable[[Any], None]]:
    cuda = torch.backends.cuda
    return getattr(cuda, f"{name}_sdp_enabled"), getattr(cuda, f"enable_{name}_sdp")


def _set_deterministic(enabled: bool | None = None, warn_only: bool | None = None) -> None:
    torch.use_deterministic_algorithms(
        torch.are_deterministic_algorithms_enabled() if enabled is None else enabled,
        warn_only=(
            torch.is_deterministic_algorithms_warn_only_enabled()
            if warn_only is None
            else warn_only
        ),
    )


# TF32 is pinned only through the legacy allow_tf32 flags: mixing them with the
# fp32_precision API leaves a state whose getters raise.
MATH_SETTINGS: dict[str, tuple[Callable[[], Any], Callable[[Any], object]]] = {
    "matmul_allow_tf32": _flag(torch.backends.cuda.matmul, "allow_tf32"),
    "cudnn_allow_tf32": _flag(torch.backends.cudnn, "allow_tf32"),
    "allow_bf16_reduced_precision_reduction": _flag(
        torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"
    ),
    "allow_fp16_reduced_precision_reduction": _flag(
        torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction"
    ),
    "allow_fp16_accumulation": _flag(torch.backends.cuda.matmul, "allow_fp16_accumulation"),
    "cudnn_deterministic": _flag(torch.backends.cudnn, "deterministic"),
    "cudnn_benchmark": _flag(torch.backends.cudnn, "benchmark"),
    "deterministic_algorithms": (
        torch.are_deterministic_algorithms_enabled,
        lambda value: _set_deterministic(enabled=value),
    ),
    "deterministic_algorithms_warn_only": (
        torch.is_deterministic_algorithms_warn_only_enabled,
        lambda value: _set_deterministic(warn_only=value),
    ),
    "preferred_blas_library": (
        # torch's stub of _BlasBackend lacks the enum's ``name``.
        lambda: torch.backends.cuda.preferred_blas_library().name.lower(),  # type: ignore
        torch.backends.cuda.preferred_blas_library,
    ),
    "flash_sdp": _sdp("flash"),
    "mem_efficient_sdp": _sdp("mem_efficient"),
    "math_sdp": _sdp("math"),
    "cudnn_sdp": _sdp("cudnn"),
}


def read_math_settings() -> dict[str, Any]:
    return {name: getter() for name, (getter, _) in MATH_SETTINGS.items()}


def _apply_math_settings(values: Mapping[str, Any]) -> None:
    # Apply coupled flags (determinism, then warn_only) in a stable order.
    for name, (_, setter) in MATH_SETTINGS.items():
        setter(values[name])


def _cublaslt_version() -> str | None:
    """Version of the cuBLASLt library this process loaded, e.g. ``"130400"``.

    cuBLAS ships as its own wheel (``nvidia-cublas``), so the torch version does not fix
    it. ``RTLD_NOLOAD`` reads the copy torch already loaded instead of loading another.
    """
    if torch.version.cuda is None:
        return None
    try:
        lib = ctypes.CDLL(f"libcublasLt.so.{torch.version.cuda.split('.')[0]}", mode=os.RTLD_NOLOAD)
        lib.cublasLtGetVersion.restype = ctypes.c_size_t
        return str(lib.cublasLtGetVersion())
    except (OSError, AttributeError):
        # Do not load another library when RTLD_NOLOAD or the symbol is unavailable.
        return None


def read_software() -> dict[str, str | None]:
    """Library versions that decide which kernels run: PyTorch, CUDA, cuDNN and cuBLASLt."""
    cudnn = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    return {
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": None if cudnn is None else str(cudnn),
        "cublaslt": _cublaslt_version(),
    }


def cuda_device(index: int | None = None) -> dict[str, Any] | None:
    """Name, capability, SM count, memory and index of a visible CUDA device, or ``None``."""
    if not torch.cuda.is_available():
        return None
    index = torch.cuda.current_device() if index is None else index
    props = torch.cuda.get_device_properties(index)
    return {
        "index": index,
        "name": props.name,
        "capability": (props.major, props.minor),
        "sm_count": props.multi_processor_count,
        "total_memory_mib": props.total_memory // 2**20,
        "uuid": _nvidia_uuid(getattr(props, "uuid", None)),
    }


def _nvidia_uuid(uuid: Any) -> str | None:
    """``GPU-<uuid>`` as nvidia-smi prints it; torch builds differ on the prefix."""
    if uuid is None:
        return None
    text = str(uuid)
    return text if text.startswith("GPU-") else f"GPU-{text}"


def nvidia_driver_version(uuid: str) -> str | None:
    """Driver version of one GPU as ``nvidia-smi`` reports it; PyTorch does not expose it."""
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--id={uuid}", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return out or None


def _digest(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class StrictRoute:
    """The one backend a profile allows for an operation on given input dtypes and layout."""

    op: str
    input_dtypes: tuple[str, ...]
    layout: str
    backend: str
    accumulation_dtype: str

    @property
    def key(self) -> tuple[str, tuple[str, ...], str]:
        return (self.op, self.input_dtypes, self.layout)

    def to_dict(self) -> dict[str, Any]:
        return {
            "op": self.op,
            "input_dtypes": list(self.input_dtypes),
            "layout": self.layout,
            "backend": self.backend,
            "accumulation_dtype": self.accumulation_dtype,
        }


@dataclass(frozen=True)
class RouteTable:
    """Versioned set of strict routes; rows add routes with :meth:`extended`."""

    version: str
    routes: tuple[StrictRoute, ...]

    def __post_init__(self) -> None:
        if not self.version:
            raise StrictProfileError("route table needs a version")
        keys = [route.key for route in self.routes]
        duplicates = sorted({key for key in keys if keys.count(key) > 1})
        if duplicates:
            raise StrictProfileError(f"route table {self.version}: duplicate routes {duplicates}")

    def lookup(self, op: str, input_dtypes: tuple[str, ...], layout: str) -> StrictRoute | None:
        for route in self.routes:
            if route.key == (op, input_dtypes, layout):
                return route
        return None

    def extended(self, version: str, routes: Iterable[StrictRoute]) -> "RouteTable":
        """New table with ``routes`` added; an existing route cannot be changed or re-added."""
        if version == self.version:
            raise StrictProfileError(f"extending {self.version} needs a new version")
        added = tuple(routes)
        existing = {route.key for route in self.routes}
        clash = sorted(route.key for route in added if route.key in existing)
        if clash:
            raise StrictProfileError(f"routes {clash} are already in {self.version}")
        return RouteTable(version, self.routes + added)

    def to_dict(self) -> dict[str, Any]:
        return {"version": self.version, "routes": [route.to_dict() for route in self.routes]}

    @property
    def digest(self) -> str:
        return _digest(self.to_dict())


# Default of ``activate(device=...)``: probe this process. ``None`` is a real value there.
_THIS_PROCESS = object()


@dataclass(frozen=True)
class StrictCudaProfile:
    """Covered SKUs, required environment and pinned math settings of one profile.

    Entry checks the device name only. Capability, SM count, memory and software versions
    are recorded and enter the profile digest, so runs that differ in any of them never
    share a digest and are never compared for byte equality.
    """

    profile_id: str
    skus: tuple[str, ...]
    environment: Mapping[str, tuple[str, ...]]
    math: Mapping[str, Any]
    routes: RouteTable

    def __post_init__(self) -> None:
        unpinned = sorted(set(MATH_SETTINGS) - set(self.math))
        unknown = sorted(set(self.math) - set(MATH_SETTINGS))
        if unpinned or unknown:
            raise StrictProfileError(
                f"{self.profile_id}: math must pin every setting; "
                f"unpinned {unpinned}, unknown {unknown}"
            )
        for name in ("environment", "math"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

    def entry_problems(
        self,
        *,
        device: Mapping[str, Any] | None,
        environ: Mapping[str, str],
    ) -> list[str]:
        """Everything that keeps this process out of the profile; empty when it may enter."""
        problems = [
            f"environment {name}={environ.get(name)!r}, expected one of {list(allowed)}"
            for name, allowed in self.environment.items()
            if environ.get(name) not in allowed
        ]
        if device is None:
            problems.append("no CUDA device is visible")
        elif device.get("name") not in self.skus:
            problems.append(f"device {dict(device)} is not covered by {self.profile_id}")
        return problems

    def activate(
        self,
        *,
        mode: str | RLKernelMode | None = None,
        device: Mapping[str, Any] | None | object = _THIS_PROCESS,
        software: Mapping[str, Any] | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> "StrictSession":
        """Session that pins the math settings.

        ``device``, ``software`` and ``environ`` default to this process; ``device=None``
        means that no CUDA device is visible. ``software`` is only recorded.
        """
        resolved = rl_kernel_mode(mode)
        if resolved not in PROFILE_MODES:
            raise StrictProfileError(
                f"RL_KERNEL_MODE={resolved.value!r}: a strict profile runs only in "
                f"{[m.value for m in PROFILE_MODES]}"
            )
        device = (
            cuda_device() if device is _THIS_PROCESS else cast("Mapping[str, Any] | None", device)
        )
        software = read_software() if software is None else software
        environ = os.environ if environ is None else environ
        problems = self.entry_problems(device=device, environ=environ)
        if problems and resolved == RLKernelMode.STRICT:
            raise StrictProfileError(f"cannot enter {self.profile_id}: " + "; ".join(problems))
        return StrictSession(
            self,
            resolved,
            problems,
            device=device,
            software=software,
            environment={name: environ.get(name) for name in self.environment},
        )


_ACTIVE: "StrictSession | None" = None


class StrictSession:
    """Pins a profile's math settings on entry, checks and restores them on exit.

    Inside the session every native operation reports its route through :func:`dispatch`;
    the session checks it against the profile's route table and keeps an ordered trace.
    In audit mode entry problems, changed settings and rejected routes are recorded
    instead of raised, and the session is not signable.
    """

    def __init__(
        self,
        profile: StrictCudaProfile,
        mode: RLKernelMode,
        problems: list[str],
        *,
        device: Mapping[str, Any] | None,
        software: Mapping[str, Any],
        environment: Mapping[str, str | None],
    ):
        self.profile = profile
        self.mode = mode
        self.problems = list(problems)
        self.device = None if device is None else dict(device)
        self.software = dict(software)
        self.environment = dict(environment)
        self.trace: list[dict[str, Any]] = []
        self._previous: dict[str, Any] | None = None
        # The settings a reported call should see: the profile's, or inside an SDPA route
        # the profile's with that route's backend on.
        self._expected: dict[str, Any] = dict(profile.math)
        self._ended = False

    @property
    def signable(self) -> bool:
        """Only a strict session that has ended without a problem can be signed."""
        return self.mode == RLKernelMode.STRICT and self._ended and not self.problems

    @property
    def reference_ops(self) -> list[dict[str, Any]]:
        """Operations that ran on a reference path instead of a native route."""
        return [entry for entry in self.trace if entry["kind"] == "reference"]

    def _fail(self, message: str) -> None:
        # Recorded first, so a caller that catches the error cannot sign the session.
        self.problems.append(message)
        if self.mode == RLKernelMode.STRICT:
            raise StrictProfileError(message)

    def _drift(self) -> list[str]:
        current = read_math_settings()
        return [
            f"{name}={current[name]!r}, pinned {pinned!r}"
            for name, pinned in self._expected.items()
            if current[name] != pinned
        ]

    def __enter__(self) -> "StrictSession":
        global _ACTIVE
        if self._ended:
            raise StrictProfileError("a completed session cannot be reused")
        if _ACTIVE is not None:
            raise StrictProfileError(f"{_ACTIVE.profile.profile_id} is already active")
        self._previous = read_math_settings()
        try:
            _apply_math_settings(self.profile.math)
            drift = self._drift()
        except Exception as exc:
            # A setter this torch build refuses must not leave a partly applied profile.
            _apply_math_settings(self._previous)
            raise StrictProfileError(f"cannot apply {self.profile.profile_id}: {exc}") from exc
        if drift:
            _apply_math_settings(self._previous)
            raise StrictProfileError("pinned settings did not read back: " + "; ".join(drift))
        _ACTIVE = self
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        global _ACTIVE
        try:
            try:
                drift = self._drift()
            finally:
                _apply_math_settings(cast("dict[str, Any]", self._previous))
        except BaseException:
            self.problems.append("the settings could not be checked and restored on exit")
            raise
        finally:
            # Even a failed restore ends the session, so the next one can start.
            _ACTIVE = None
            self._ended = True
        if drift:
            message = "settings changed inside the session: " + "; ".join(drift)
            if exc_type is None:
                self._fail(message)
            else:
                # Recorded but not raised, so the caller's exception is not masked.
                self.problems.append(message)
        if exc_type is not None:
            # Work that failed inside the session cannot sign, even if the caller catches it.
            self.problems.append(f"the session body raised {exc_type.__name__}")

    def dispatch(
        self,
        op: str,
        backend: str,
        inputs: Sequence[torch.Tensor],
        *,
        accumulation_dtype: str,
        layout: str = "contiguous",
        provenance: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Check one native call against the route table and append its signature."""
        # An input dtype the evidence cannot name is a rejected call, not an exception
        # that skips the trace and leaves the session signable.
        unsupported = [str(t.dtype) for t in inputs if t.dtype not in DTYPE_NAMES]
        dtypes = tuple(DTYPE_NAMES.get(t.dtype, str(t.dtype)) for t in inputs)
        entry = {
            "kind": "native",
            "op": op,
            "backend": backend,
            "input_dtypes": list(dtypes),
            "shapes": [list(t.shape) for t in inputs],
            "layout": layout,
            "accumulation_dtype": accumulation_dtype,
        }
        problems = []
        if unsupported:
            problems.append(f"unsupported input dtypes {unsupported}")
        drift = self._drift()
        if drift:
            problems.append("settings changed inside the session: " + "; ".join(drift))
        if provenance is not None:
            if provenance.get("fallback"):
                problems.append(f"fell back after {list(provenance.get('prior_rejections', []))}")
            actual = provenance.get("actual_backend")
            if actual is not None and actual != backend:
                problems.append(f"registry selected {actual!r}")
        route = self.profile.routes.lookup(op, dtypes, layout)
        if route is None:
            problems.append(f"no route for {dtypes} {layout} in {self.profile.routes.version}")
        else:
            if backend != route.backend:
                problems.append(f"backend {backend!r}, route pins {route.backend!r}")
            if accumulation_dtype != route.accumulation_dtype:
                problems.append(
                    f"accumulation {accumulation_dtype}, route pins {route.accumulation_dtype}"
                )
        if any(t.device.type != "cuda" for t in inputs):
            problems.append("an input is not on a CUDA device")
        # The record describes the admitted device; work on another GPU is not covered by it.
        index = None if self.device is None else self.device.get("index")
        if index is None:
            problems.append("the session device has no CUDA index")
        else:
            stray = sorted(
                {
                    str(t.device)
                    for t in inputs
                    if t.device.type == "cuda" and t.device.index != index
                }
            )
            if stray:
                problems.append(
                    f"an input is on {', '.join(stray)}, the session runs on cuda:{index}"
                )
        if layout == "contiguous" and not all(t.is_contiguous() for t in inputs):
            problems.append("an input is not contiguous")
        if problems:
            entry["rejected"] = problems
        self.trace.append(entry)
        if problems:
            self._fail(f"strict dispatch rejected {op!r} on {backend!r}: " + "; ".join(problems))
        return entry

    def record_reference(self, op: str, reason: str) -> None:
        """Record that ``op`` ran on a reference implementation, not a native route."""
        if not reason:
            raise StrictProfileError(f"reference execution of {op!r} needs a reason")
        self.trace.append({"kind": "reference", "op": op, "reason": reason})

    @property
    def trace_digest(self) -> str:
        return _digest(self.trace)

    def record(self, *, rl_kernel_revision: str, driver: str | None = None) -> dict[str, Any]:
        """Execution profile in the row 02 manifest format, with its digest.

        Device model, software, environment, math settings and routes enter the digest;
        the device UUID, problems and operator trace go to ``runtime``, which does not.
        Only an ended session is recorded: a setting changed after the record would not
        be in it.
        """
        if not self._ended:
            raise StrictProfileError("record() needs a session that has ended")
        if self.device is None:
            raise StrictProfileError("cannot record a CUDA profile without a CUDA device")
        missing = [
            key
            for key in ("name", "capability", "sm_count", "total_memory_mib")
            if key not in self.device
        ]
        if missing:
            raise StrictProfileError(f"the device record lacks {missing}")
        uuid = self.device.get("uuid")
        driver = driver if driver is not None else nvidia_driver_version(uuid) if uuid else None
        if not driver:
            raise StrictProfileError("the driver version is unknown; pass driver=")
        record = {
            "profile_id": self.profile.profile_id,
            "mode": self.mode.value,
            "signable": self.signable,
            "device": {
                "kind": "cuda",
                "name": self.device["name"],
                "count": 1,
                "capability": list(self.device["capability"]),
                "sm_count": self.device["sm_count"],
                "total_memory_mib": self.device["total_memory_mib"],
                "driver": driver,
            },
            "software": {**self.software, "rl_kernel_revision": rl_kernel_revision},
            "environment": dict(self.environment),
            "math": dict(self.profile.math),
            "routes": {
                "version": self.profile.routes.version,
                "digest": self.profile.routes.digest,
            },
            "runtime": {
                "device_uuid": uuid,
                "problems": list(self.problems),
                "trace_digest": self.trace_digest,
                "trace_length": len(self.trace),
                "reference_ops": sorted({entry["op"] for entry in self.reference_ops}),
            },
        }
        record["profile_digest"] = compute_profile_digest(record)
        return record


def active_session() -> StrictSession | None:
    return _ACTIVE


def dispatch(
    op: str,
    backend: str,
    inputs: Sequence[torch.Tensor],
    *,
    accumulation_dtype: str,
    layout: str = "contiguous",
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Report a native call to the active strict session; a no-op outside one."""
    if _ACTIVE is None:
        return None
    return _ACTIVE.dispatch(
        op,
        backend,
        inputs,
        accumulation_dtype=accumulation_dtype,
        layout=layout,
        provenance=provenance,
    )


# Backend names of SDPA routes, e.g. ``StrictRoute(..., backend="sdpa.flash", ...)``.
SDPA_BACKENDS = {
    "sdpa.flash": SDPBackend.FLASH_ATTENTION,
    "sdpa.mem_efficient": SDPBackend.EFFICIENT_ATTENTION,
    "sdpa.cudnn": SDPBackend.CUDNN_ATTENTION,
    "sdpa.math": SDPBackend.MATH,
}
# The math setting each SDPA backend turns on.
SDPA_FLAGS = {
    "sdpa.flash": "flash_sdp",
    "sdpa.mem_efficient": "mem_efficient_sdp",
    "sdpa.cudnn": "cudnn_sdp",
    "sdpa.math": "math_sdp",
}


@contextmanager
def sdpa_route(
    op: str,
    inputs: Sequence[torch.Tensor],
    *,
    backend: str,
    accumulation_dtype: str,
    layout: str = "contiguous",
    provenance: Mapping[str, Any] | None = None,
) -> Iterator[dict[str, Any] | None]:
    """Report an SDPA call through :func:`dispatch`, then enable only ``backend`` for it.

    The profile keeps every SDPA backend off, so SDPA cannot pick one by availability.
    Inside this context exactly one is on: a call that backend cannot serve (flash with
    a mask, say) raises instead of falling back. A masked and an unmasked call are
    different routes, told apart by ``layout`` (e.g. ``"bhsd"`` and ``"bhsd.masked"``).
    """
    if backend not in SDPA_BACKENDS:
        raise StrictProfileError(
            f"{backend!r} is not an SDPA backend; expected one of {list(SDPA_BACKENDS)}"
        )
    entry = dispatch(
        op,
        backend,
        inputs,
        accumulation_dtype=accumulation_dtype,
        layout=layout,
        provenance=provenance,
    )
    session = _ACTIVE
    try:
        with sdpa_kernel([SDPA_BACKENDS[backend]]):
            if session is None:
                yield entry
                return
            saved = session._expected
            flags = {flag: name == backend for name, flag in SDPA_FLAGS.items()}
            session._expected = {**saved, **flags}
            try:
                yield entry
            finally:
                session._expected = saved
    except BaseException as exc:
        # The caller may catch the kernel error before the outer session exits.
        if session is not None and entry is not None:
            message = f"{op} on {backend} raised {type(exc).__name__}"
            entry.setdefault("rejected", []).append(message)
            session.problems.append(message)
        raise


def first_trace_difference(lhs: Sequence[Mapping], rhs: Sequence[Mapping]) -> str | None:
    """First position where two operator traces differ, or ``None`` when they are equal."""
    for index, (a, b) in enumerate(zip(lhs, rhs, strict=False)):
        if a != b:
            return f"call {index}: {dict(a)} != {dict(b)}"
    if len(lhs) != len(rhs):
        return f"lengths differ: {len(lhs)} != {len(rhs)}"
    return None


# Rows that bind a kernel add its route here in a new table version.
SANA25_ROUTES = RouteTable(
    version="sana25-routes.v1",
    routes=(
        # torch.matmul on BF16 under the pinned cuBLASLt library, FP32 accumulation.
        StrictRoute(
            op="matmul",
            input_dtypes=("bfloat16", "bfloat16"),
            layout="contiguous",
            backend="cublaslt",
            accumulation_dtype="float32",
        ),
    ),
)


SANA25_H100NVL = StrictCudaProfile(
    profile_id="sana25-cuda-h100nvl-bf16-v1",
    skus=("NVIDIA H100 NVL",),
    environment={
        "CUBLAS_WORKSPACE_CONFIG": (":4096:8", ":16:8"),
        "CUBLASLT_WORKSPACE_SIZE": ("1",),
        "NVIDIA_TF32_OVERRIDE": ("0",),
    },
    math={
        "matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
        "allow_bf16_reduced_precision_reduction": False,
        "allow_fp16_reduced_precision_reduction": False,
        "allow_fp16_accumulation": False,
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "deterministic_algorithms": True,
        "deterministic_algorithms_warn_only": False,
        "preferred_blas_library": "cublaslt",
        # Every SDPA backend is off, so a stray F.scaled_dot_product_attention raises
        # instead of picking a kernel by availability. An attention row adds an SDPA
        # route and calls through sdpa_route(), which turns on that one backend.
        "flash_sdp": False,
        "mem_efficient_sdp": False,
        "math_sdp": False,
        "cudnn_sdp": False,
    },
    routes=SANA25_ROUTES,
)
