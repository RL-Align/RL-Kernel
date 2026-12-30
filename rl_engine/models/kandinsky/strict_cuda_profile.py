# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict CUDA profile and repeatable GPU probe for Kandinsky 6.0 Lite."""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Mapping

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from rl_engine.models.kandinsky.evidence import dense_cpu_tensor

STRICT_CUDA_PROFILE_SCHEMA_VERSION = "kandinsky6-strict-cuda-profile-v1"
STRICT_CUDA_PROBE_SCHEMA_VERSION = "kandinsky6-strict-cuda-probe-v1"
FIRST_QUALIFIED_CUDA_SKU = "NVIDIA RTX 6000D"
LITE_STRICT_CUDA_PROFILE_ID = "kandinsky6-lite-cuda-bf16-strict-rtx-6000d-v1"
RTX_PRO_6000_SERVER_CUDA_SKU = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
DEFAULT_ATTENTION_ROUTE = "native"
DEFAULT_ATTENTION_KERNELS = ("flash", "mem_efficient")
ATTENTION_KERNELS = ("flash", "mem_efficient", "math", "cudnn")
DETERMINISTIC_CUBLAS_WORKSPACE_CONFIG = ":4096:8"
DETERMINISTIC_CUBLAS_WORKSPACE_CONFIGS = (
    DETERMINISTIC_CUBLAS_WORKSPACE_CONFIG,
    ":16:8",
)
_ATTENTION_KERNEL_ALIASES = {
    "flash": "flash",
    "mem_efficient": "mem_efficient",
    "memory_efficient": "mem_efficient",
    "efficient": "mem_efficient",
    "math": "math",
    "cudnn": "cudnn",
}
_SDPA_BACKEND_BY_KERNEL = {
    "flash": SDPBackend.FLASH_ATTENTION,
    "mem_efficient": SDPBackend.EFFICIENT_ATTENTION,
    "math": SDPBackend.MATH,
    "cudnn": SDPBackend.CUDNN_ATTENTION,
}


class StrictCudaProfileError(ValueError):
    """Raised when a strict CUDA profile or probe request is invalid."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise StrictCudaProfileError(message)


def _require_label(value: Any, name: str) -> str:
    _require(isinstance(value, str) and bool(value), f"{name} must be a non-empty string")
    return value


def _normalize_dtype_name(dtype: str | torch.dtype) -> str:
    if isinstance(dtype, torch.dtype):
        return str(dtype).replace("torch.", "")
    _require_label(dtype, "dtype")
    aliases = {"bf16": "bfloat16", "fp32": "float32", "fp16": "float16"}
    return aliases.get(dtype, dtype)


def _normalize_attention_kernel(kernel: str) -> str:
    _require_label(kernel, "attention_kernel")
    normalized = _ATTENTION_KERNEL_ALIASES.get(kernel.strip().lower())
    _require(
        normalized is not None,
        f"unapproved attention_kernel {kernel!r}; approved: {ATTENTION_KERNELS}",
    )
    return normalized


def _normalize_attention_kernels(kernels: tuple[str, ...]) -> tuple[str, ...]:
    _require(
        isinstance(kernels, tuple) and bool(kernels),
        "attention_kernels must be a non-empty tuple",
    )
    normalized = tuple(_normalize_attention_kernel(kernel) for kernel in kernels)
    _require(
        len(set(normalized)) == len(normalized),
        f"attention_kernels must not repeat entries: {kernels!r}",
    )
    return tuple(kernel for kernel in ATTENTION_KERNELS if kernel in normalized)


@dataclass(frozen=True)
class StrictCudaProfile:
    """Approved CUDA route, dtype and deterministic settings for one qualified SKU."""

    profile_id: str
    qualified_sku: str
    approved_attention_routes: tuple[str, ...] = (DEFAULT_ATTENTION_ROUTE,)
    approved_dtypes: tuple[str, ...] = ("bfloat16",)
    require_tf32_disabled: bool = True
    require_deterministic_algorithms: bool = True
    require_cudnn_deterministic: bool = True
    require_cudnn_benchmark_disabled: bool = True
    attention_kernels: tuple[str, ...] = DEFAULT_ATTENTION_KERNELS

    def __post_init__(self) -> None:
        _require_label(self.profile_id, "profile_id")
        _require_label(self.qualified_sku, "qualified_sku")
        for field_name in ("approved_attention_routes", "approved_dtypes"):
            values = getattr(self, field_name)
            _require(
                isinstance(values, tuple) and bool(values),
                f"{field_name} must be a non-empty tuple",
            )
            for value in values:
                _require_label(value, f"{field_name} entry")
        for field_name in (
            "require_tf32_disabled",
            "require_deterministic_algorithms",
            "require_cudnn_deterministic",
            "require_cudnn_benchmark_disabled",
        ):
            _require(
                isinstance(getattr(self, field_name), bool),
                f"{field_name} must be a boolean",
            )
        object.__setattr__(
            self,
            "attention_kernels",
            _normalize_attention_kernels(self.attention_kernels),
        )

    def validate_attention_route(self, route: str) -> str:
        _require_label(route, "attention_route")
        _require(
            route in self.approved_attention_routes,
            f"unapproved attention route {route!r}; approved: {self.approved_attention_routes}",
        )
        return route

    def validate_attention_kernels(
        self,
        kernels: tuple[str, ...],
    ) -> tuple[str, ...]:
        kernel_names = _normalize_attention_kernels(kernels)
        _require(
            kernel_names == self.attention_kernels,
            f"attention_kernels {kernel_names!r} != approved {self.attention_kernels!r}",
        )
        return kernel_names

    def validate_dtype(self, dtype: str | torch.dtype) -> str:
        dtype_name = _normalize_dtype_name(dtype)
        _require(
            dtype_name in self.approved_dtypes,
            f"unapproved dtype {dtype_name!r}; approved: {self.approved_dtypes}",
        )
        return dtype_name

    def validate_sku(self, sku: str) -> str:
        _require_label(sku, "device name")
        _require(
            sku == self.qualified_sku,
            f"unapproved CUDA SKU {sku!r}; qualified SKU: {self.qualified_sku!r}",
        )
        return sku


LITE_STRICT_CUDA_PROFILE = StrictCudaProfile(
    profile_id=LITE_STRICT_CUDA_PROFILE_ID,
    qualified_sku=FIRST_QUALIFIED_CUDA_SKU,
)
LITE_STRICT_CUDA_PROFILE_RTX_PRO_6000_SERVER = StrictCudaProfile(
    profile_id="kandinsky6-lite-cuda-bf16-strict-rtx-pro-6000-blackwell-server-v1",
    qualified_sku=RTX_PRO_6000_SERVER_CUDA_SKU,
)


@dataclass(frozen=True)
class StrictCudaProfileRegistry:
    """Approved profiles with unique IDs and exact CUDA device-name entries."""

    profiles: tuple[StrictCudaProfile, ...]

    def __post_init__(self) -> None:
        _require(
            isinstance(self.profiles, tuple) and bool(self.profiles),
            "profiles must be a non-empty tuple of StrictCudaProfile",
        )
        seen_ids: set[str] = set()
        seen_skus: set[str] = set()
        for index, profile in enumerate(self.profiles):
            _require(
                isinstance(profile, StrictCudaProfile),
                f"profiles[{index}] must be a StrictCudaProfile",
            )
            _require(
                profile.profile_id not in seen_ids,
                f"duplicate CUDA profile_id {profile.profile_id!r}",
            )
            _require(
                profile.qualified_sku not in seen_skus,
                f"duplicate qualified_sku {profile.qualified_sku!r}",
            )
            seen_ids.add(profile.profile_id)
            seen_skus.add(profile.qualified_sku)
        object.__setattr__(
            self,
            "profiles",
            tuple(sorted(self.profiles, key=lambda profile: profile.profile_id)),
        )

    @property
    def profile_ids(self) -> tuple[str, ...]:
        return tuple(profile.profile_id for profile in self.profiles)

    def by_id(self, profile_id: str) -> StrictCudaProfile:
        _require_label(profile_id, "profile_id")
        for profile in self.profiles:
            if profile.profile_id == profile_id:
                return profile
        raise StrictCudaProfileError(f"unknown CUDA profile_id {profile_id!r}")

    def for_sku(self, device_name: str) -> StrictCudaProfile:
        _require_label(device_name, "device name")
        for profile in self.profiles:
            if profile.qualified_sku == device_name:
                return profile
        raise StrictCudaProfileError(f"no qualified CUDA profile for device name {device_name!r}")


QUALIFIED_CUDA_PROFILES = StrictCudaProfileRegistry(
    profiles=(LITE_STRICT_CUDA_PROFILE, LITE_STRICT_CUDA_PROFILE_RTX_PRO_6000_SERVER)
)


def qualified_cuda_profile_for_device(
    device_name: str,
    *,
    registry: StrictCudaProfileRegistry = QUALIFIED_CUDA_PROFILES,
) -> StrictCudaProfile:
    """Select the approved profile for one exact CUDA device name."""
    return registry.for_sku(device_name)


def resolve_attention_route(environ: Mapping[str, str] | None = None) -> str:
    env = os.environ if environ is None else environ
    route = str(env.get("DIFFUSERS_ATTN_BACKEND", DEFAULT_ATTENTION_ROUTE)).strip()
    return route or DEFAULT_ATTENTION_ROUTE


def _resolve_attention_route(
    profile: StrictCudaProfile,
    attention_route: str | None,
) -> str:
    _require(
        isinstance(profile, StrictCudaProfile),
        "profile must be a StrictCudaProfile",
    )
    env_route = resolve_attention_route()
    if attention_route is not None:
        _require_label(attention_route, "attention_route")
        _require(
            attention_route == env_route,
            f"attention_route {attention_route!r} disagrees with environment "
            f"attention route {env_route!r}",
        )
        return profile.validate_attention_route(attention_route)
    return profile.validate_attention_route(env_route)


def _read_enabled_attention_kernels() -> tuple[str, ...]:
    enabled = {
        "flash": bool(torch.backends.cuda.flash_sdp_enabled()),
        "mem_efficient": bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
        "math": bool(torch.backends.cuda.math_sdp_enabled()),
        "cudnn": bool(torch.backends.cuda.cudnn_sdp_enabled()),
    }
    return tuple(kernel for kernel in ATTENTION_KERNELS if enabled[kernel])


def _diffusers_active_attention_backend() -> str | None:
    try:
        try:
            from diffusers.models import attention_dispatch
        except ImportError:
            from diffusers import attention_dispatch
        registry = attention_dispatch._AttentionBackendRegistry
        active = registry.get_active_backend()
    except Exception:
        return None
    backend = active[0] if isinstance(active, tuple) else active
    value = getattr(backend, "value", backend)
    if value is None:
        return None
    _require_label(value, "diffusers active attention backend")
    return str(value)


def transformer_attention_backend(transformer: Any) -> str | None:
    """Read the explicit Diffusers attention backend configured on processors."""
    modules = getattr(transformer, "modules", None)
    _require(callable(modules), "transformer must expose nn.Module.modules()")
    backends: set[str] = set()
    for module in modules():
        processor = getattr(module, "processor", None)
        candidates = [module] if processor is None else [module, processor]
        for candidate in candidates:
            backend = getattr(candidate, "_attention_backend", None)
            if backend is None:
                continue
            value = getattr(backend, "value", backend)
            _require_label(value, "transformer attention backend")
            backends.add(str(value))
    _require(
        len(backends) <= 1,
        f"transformer attention processors use mixed backends: {sorted(backends)}",
    )
    return next(iter(backends)) if backends else None


def validate_transformer_attention_route(
    transformer: Any,
    *,
    profile: StrictCudaProfile = LITE_STRICT_CUDA_PROFILE,
    attention_route: str | None = None,
) -> str:
    """Validate a transformer's processor backend against the profile route/kernel."""
    route = _resolve_attention_route(profile, attention_route)
    backend = transformer_attention_backend(transformer)
    if backend is None:
        backend = _diffusers_active_attention_backend()
    if backend is not None:
        _require(
            backend == route,
            f"transformer attention backend {backend!r} disagrees with approved "
            f"route {route!r} and kernels {profile.attention_kernels!r}",
        )
    return route


@dataclass(frozen=True)
class StrictCudaSettings:
    """Runtime determinism switches captured for profile evidence."""

    tf32_matmul_enabled: bool
    tf32_cudnn_enabled: bool
    deterministic_algorithms_enabled: bool
    deterministic_warn_only: bool
    cudnn_deterministic: bool
    cudnn_benchmark: bool

    def to_dict(self) -> dict[str, bool]:
        return {
            "tf32_matmul_enabled": self.tf32_matmul_enabled,
            "tf32_cudnn_enabled": self.tf32_cudnn_enabled,
            "deterministic_algorithms_enabled": self.deterministic_algorithms_enabled,
            "deterministic_warn_only": self.deterministic_warn_only,
            "cudnn_deterministic": self.cudnn_deterministic,
            "cudnn_benchmark": self.cudnn_benchmark,
        }


def _read_settings() -> StrictCudaSettings:
    return StrictCudaSettings(
        tf32_matmul_enabled=bool(torch.backends.cuda.matmul.allow_tf32),
        tf32_cudnn_enabled=bool(torch.backends.cudnn.allow_tf32),
        deterministic_algorithms_enabled=bool(torch.are_deterministic_algorithms_enabled()),
        deterministic_warn_only=bool(torch.is_deterministic_algorithms_warn_only_enabled()),
        cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
        cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
    )


@contextmanager
def strict_cuda_environment(
    profile: StrictCudaProfile = LITE_STRICT_CUDA_PROFILE,
) -> Iterator[StrictCudaSettings]:
    """Apply strict determinism, TF32 and SDPA-kernel settings and restore prior state."""
    _require(
        isinstance(profile, StrictCudaProfile),
        "profile must be a StrictCudaProfile",
    )
    backends = [_SDPA_BACKEND_BY_KERNEL[kernel] for kernel in profile.attention_kernels]
    previous = _read_settings()
    previous_matmul_precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=False)
        with sdpa_kernel(backends):
            yield _read_settings()
    finally:
        torch.backends.cudnn.allow_tf32 = previous.tf32_cudnn_enabled
        torch.backends.cudnn.deterministic = previous.cudnn_deterministic
        torch.backends.cudnn.benchmark = previous.cudnn_benchmark
        torch.use_deterministic_algorithms(
            previous.deterministic_algorithms_enabled,
            warn_only=previous.deterministic_warn_only,
        )
        torch.set_float32_matmul_precision(previous_matmul_precision)


def _query_driver_version(device_index: int) -> str | None:
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return None
    try:
        result = subprocess.run(
            [nvidia_smi, "--query-gpu=driver_version", "--format=csv,noheader"],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    versions = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not versions:
        return None
    if len(versions) == 1:
        return versions[0]
    if 0 <= device_index < len(versions):
        return versions[device_index]
    return None


@dataclass(frozen=True)
class StrictCudaRuntime:
    """GPU and software facts recorded for a strict profile evidence report."""

    device_index: int
    device_count: int
    device_name: str
    compute_capability: str
    total_memory_bytes: int
    driver_version: str | None
    torch_version: str
    cuda_version: str | None
    python_version: str
    attention_route: str
    attention_kernels: tuple[str, ...]
    dtype: str
    cublas_workspace_config: str | None
    settings: StrictCudaSettings

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_index": self.device_index,
            "device_count": self.device_count,
            "device_name": self.device_name,
            "compute_capability": self.compute_capability,
            "total_memory_bytes": self.total_memory_bytes,
            "driver_version": self.driver_version,
            "torch_version": self.torch_version,
            "cuda_version": self.cuda_version,
            "python_version": self.python_version,
            "attention_route": self.attention_route,
            "attention_kernels": list(self.attention_kernels),
            "dtype": self.dtype,
            "cublas_workspace_config": self.cublas_workspace_config,
            "settings": self.settings.to_dict(),
        }


def ensure_deterministic_cublas_workspace() -> str:
    """Ensure deterministic cuBLAS workspace configuration before CUDA initialization."""
    configured = os.environ.get("CUBLAS_WORKSPACE_CONFIG", "").strip()
    if not configured:
        configured = DETERMINISTIC_CUBLAS_WORKSPACE_CONFIG
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = configured
    return configured


def _validate_device_and_profile(
    profile: StrictCudaProfile,
    device_index: int,
    attention_route: str | None,
    dtype: str | torch.dtype | None,
) -> tuple[int, str, str, str]:
    _require(isinstance(profile, StrictCudaProfile), "profile must be a StrictCudaProfile")
    _require(
        isinstance(device_index, int) and not isinstance(device_index, bool) and device_index >= 0,
        f"device_index must be a non-negative integer, got {device_index!r}",
    )
    route = _resolve_attention_route(profile, attention_route)
    dtype_value = profile.approved_dtypes[0] if dtype is None else dtype
    dtype_name = profile.validate_dtype(dtype_value)
    _require(
        bool(torch.cuda.is_available()),
        "strict CUDA profile requires an available CUDA device",
    )
    device_count = int(torch.cuda.device_count())
    _require(
        device_count > 0 and device_index < device_count,
        f"CUDA device index {device_index} is out of range for {device_count} device(s)",
    )
    device_name = str(torch.cuda.get_device_name(device_index))
    profile.validate_sku(device_name)
    return device_index, route, dtype_name, device_name


def strict_cuda_runtime_issues(
    runtime: StrictCudaRuntime,
    profile: StrictCudaProfile = LITE_STRICT_CUDA_PROFILE,
) -> tuple[str, ...]:
    """Return all reasons a recorded runtime does not satisfy its strict profile."""
    _require(
        isinstance(runtime, StrictCudaRuntime),
        "runtime must be a StrictCudaRuntime",
    )
    _require(
        isinstance(profile, StrictCudaProfile),
        "profile must be a StrictCudaProfile",
    )
    issues: list[str] = []
    if runtime.device_name != profile.qualified_sku:
        issues.append(
            f"unapproved CUDA SKU {runtime.device_name!r}; "
            f"qualified SKU: {profile.qualified_sku!r}"
        )
    try:
        profile.validate_attention_route(runtime.attention_route)
    except StrictCudaProfileError as exc:
        issues.append(str(exc))
    try:
        profile.validate_attention_kernels(runtime.attention_kernels)
    except StrictCudaProfileError as exc:
        issues.append(str(exc))
    try:
        profile.validate_dtype(runtime.dtype)
    except StrictCudaProfileError as exc:
        issues.append(str(exc))
    settings = runtime.settings
    if profile.require_tf32_disabled and (
        settings.tf32_matmul_enabled or settings.tf32_cudnn_enabled
    ):
        issues.append("TF32 is still enabled under the strict profile")
    if profile.require_deterministic_algorithms and (
        not settings.deterministic_algorithms_enabled or settings.deterministic_warn_only
    ):
        issues.append("torch deterministic algorithms are disabled or warn-only")
    if profile.require_cudnn_deterministic and not settings.cudnn_deterministic:
        issues.append("cuDNN deterministic mode is disabled")
    if profile.require_cudnn_benchmark_disabled and settings.cudnn_benchmark:
        issues.append("cuDNN benchmark mode is enabled")
    if runtime.cublas_workspace_config not in DETERMINISTIC_CUBLAS_WORKSPACE_CONFIGS:
        issues.append(
            "CUBLAS_WORKSPACE_CONFIG must be one of "
            f"{DETERMINISTIC_CUBLAS_WORKSPACE_CONFIGS}, "
            f"got {runtime.cublas_workspace_config!r}"
        )
    if not runtime.driver_version:
        issues.append("CUDA driver version is unavailable")
    if not runtime.cuda_version:
        issues.append("CUDA runtime version is unavailable")
    return tuple(issues)


def validate_strict_cuda_runtime(
    runtime: StrictCudaRuntime,
    profile: StrictCudaProfile = LITE_STRICT_CUDA_PROFILE,
) -> None:
    """Raise StrictCudaProfileError if a recorded runtime violates its profile."""
    issues = strict_cuda_runtime_issues(runtime, profile)
    if issues:
        raise StrictCudaProfileError("; ".join(issues))


def _tensors_sha256(*tensors: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        payload = dense_cpu_tensor(tensor).reshape(-1).view(torch.uint8)
        digest.update(payload.numpy().tobytes())
    return digest.hexdigest()


_TORCH_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float16": torch.float16,
}


@dataclass(frozen=True)
class StrictCudaProbeReport:
    """Recorded strict CUDA profile evidence, including measured probe memory."""

    profile_id: str
    qualified_sku: str
    runtime: StrictCudaRuntime
    probe_seed: int
    probe_repeats: int
    probe_output_sha256: tuple[str, ...]
    repeatable: bool
    peak_allocated_bytes: int
    peak_reserved_bytes: int
    passed: bool
    errors: tuple[str, ...]
    schema_version: str = STRICT_CUDA_PROBE_SCHEMA_VERSION

    @property
    def peak_allocated_mib(self) -> float:
        return self.peak_allocated_bytes / (1024.0 * 1024.0)

    @property
    def peak_reserved_mib(self) -> float:
        return self.peak_reserved_bytes / (1024.0 * 1024.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "profile_id": self.profile_id,
            "qualified_sku": self.qualified_sku,
            "runtime": self.runtime.to_dict(),
            "probe_seed": self.probe_seed,
            "probe_repeats": self.probe_repeats,
            "probe_output_sha256": list(self.probe_output_sha256),
            "repeatable": self.repeatable,
            "peak_allocated_bytes": self.peak_allocated_bytes,
            "peak_allocated_mib": self.peak_allocated_mib,
            "peak_reserved_bytes": self.peak_reserved_bytes,
            "peak_reserved_mib": self.peak_reserved_mib,
            "passed": self.passed,
            "errors": list(self.errors),
        }


def collect_cuda_runtime(
    *,
    profile: StrictCudaProfile = LITE_STRICT_CUDA_PROFILE,
    device_index: int = 0,
    attention_route: str | None = None,
    dtype: str | torch.dtype | None = None,
) -> StrictCudaRuntime:
    """Collect profile facts without applying or mutating determinism settings."""
    device_index, route, dtype_name, device_name = _validate_device_and_profile(
        profile,
        device_index,
        attention_route,
        dtype,
    )
    properties = torch.cuda.get_device_properties(device_index)
    return StrictCudaRuntime(
        device_index=device_index,
        device_count=int(torch.cuda.device_count()),
        device_name=device_name,
        compute_capability=f"{properties.major}.{properties.minor}",
        total_memory_bytes=int(properties.total_memory),
        driver_version=_query_driver_version(device_index),
        torch_version=str(torch.__version__),
        cuda_version=getattr(torch.version, "cuda", None),
        python_version=platform.python_version(),
        attention_route=route,
        attention_kernels=_read_enabled_attention_kernels(),
        dtype=dtype_name,
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        settings=_read_settings(),
    )


def run_strict_cuda_probe(
    *,
    profile: StrictCudaProfile = LITE_STRICT_CUDA_PROFILE,
    device_index: int = 0,
    attention_route: str | None = None,
    dtype: str | torch.dtype | None = None,
    probe_seed: int = 17,
    repeats: int = 2,
) -> StrictCudaProbeReport:
    """Run a repeatable BF16 CUDA probe under the strict profile settings."""
    _require(
        isinstance(repeats, int) and not isinstance(repeats, bool) and repeats >= 2,
        f"repeats must be an integer >= 2, got {repeats!r}",
    )
    _require(
        isinstance(probe_seed, int) and not isinstance(probe_seed, bool) and probe_seed >= 0,
        f"probe_seed must be a non-negative integer, got {probe_seed!r}",
    )
    ensure_deterministic_cublas_workspace()
    device_index, route, dtype_name, device_name = _validate_device_and_profile(
        profile,
        device_index,
        attention_route,
        dtype,
    )
    torch_dtype = _TORCH_DTYPES.get(dtype_name)
    _require(
        torch_dtype is not None,
        f"strict CUDA probe does not implement dtype {dtype_name!r}",
    )
    device = torch.device("cuda", device_index)
    errors: list[str] = []
    digests: list[str] = []
    peak_allocated_bytes = 0
    peak_reserved_bytes = 0
    with strict_cuda_environment(profile) as settings:
        properties = torch.cuda.get_device_properties(device_index)
        runtime = StrictCudaRuntime(
            device_index=device_index,
            device_count=int(torch.cuda.device_count()),
            device_name=device_name,
            compute_capability=f"{properties.major}.{properties.minor}",
            total_memory_bytes=int(properties.total_memory),
            driver_version=_query_driver_version(device_index),
            torch_version=str(torch.__version__),
            cuda_version=getattr(torch.version, "cuda", None),
            python_version=platform.python_version(),
            attention_route=route,
            attention_kernels=_read_enabled_attention_kernels(),
            dtype=dtype_name,
            cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            settings=settings,
        )
        try:
            validate_strict_cuda_runtime(runtime, profile)
        except StrictCudaProfileError as exc:
            errors.append(str(exc))

        try:
            with torch.cuda.device(device):
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                generator = torch.Generator(device=device).manual_seed(probe_seed)
                with torch.no_grad():
                    left = torch.randn(
                        512,
                        512,
                        device=device,
                        dtype=torch_dtype,
                        generator=generator,
                    )
                    right = torch.randn(
                        512,
                        512,
                        device=device,
                        dtype=torch_dtype,
                        generator=generator,
                    )
                    query = torch.randn(
                        1,
                        4,
                        128,
                        64,
                        device=device,
                        dtype=torch_dtype,
                        generator=generator,
                    )
                    key = torch.randn(
                        1,
                        4,
                        128,
                        64,
                        device=device,
                        dtype=torch_dtype,
                        generator=generator,
                    )
                    value = torch.randn(
                        1,
                        4,
                        128,
                        64,
                        device=device,
                        dtype=torch_dtype,
                        generator=generator,
                    )
                    padding_mask = torch.zeros(
                        128,
                        128,
                        dtype=torch.bool,
                        device=device,
                    )
                    padding_mask[:, :64] = True
                    for _ in range(repeats):
                        output = torch.matmul(left, right)
                        output = output + torch.sin(output.float()).to(output.dtype)
                        attention = torch.nn.functional.scaled_dot_product_attention(
                            query,
                            key,
                            value,
                        )
                        masked_attention = torch.nn.functional.scaled_dot_product_attention(
                            query,
                            key,
                            value,
                            attn_mask=padding_mask,
                        )
                        torch.cuda.synchronize(device)
                        digests.append(_tensors_sha256(output, attention, masked_attention))
                        del output, attention, masked_attention
                    peak_allocated_bytes = int(torch.cuda.max_memory_allocated(device))
                    peak_reserved_bytes = int(torch.cuda.max_memory_reserved(device))
                    del left, right, query, key, value
        except Exception as exc:
            errors.append(f"CUDA probe failed: {type(exc).__name__}: {exc}")

    repeatable = bool(digests) and len(set(digests)) == 1
    if digests and not repeatable:
        errors.append("probe outputs differed across repeats")
    if peak_allocated_bytes <= 0 or peak_reserved_bytes <= 0:
        errors.append("CUDA probe did not record positive peak memory")
    passed = not errors and repeatable
    return StrictCudaProbeReport(
        profile_id=profile.profile_id,
        qualified_sku=profile.qualified_sku,
        runtime=runtime,
        probe_seed=probe_seed,
        probe_repeats=repeats,
        probe_output_sha256=tuple(digests),
        repeatable=repeatable,
        peak_allocated_bytes=peak_allocated_bytes,
        peak_reserved_bytes=peak_reserved_bytes,
        passed=passed,
        errors=tuple(errors),
    )
