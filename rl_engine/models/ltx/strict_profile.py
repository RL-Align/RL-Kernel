# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""LTX-2.5 strict CUDA profile: approved values, recorder and check (RFC #1208 row 07).

``record_routes`` observes a run and returns the flat ``runtime`` mapping of an
``EvidenceManifest``. ``check_strict_run`` compares a manifest with the profile that its
``profiles.execution`` names. The check needs no GPU, and every row uses the same one.

The vendor's attention callables enter their own ``sdpa_kernel``, which replaces the one of
``strict_environment``. Call ``pin_vendor_attention`` on the vendor model as well.

A record describes only the run inside the block. PyTorch runs a compiled function eagerly while
it is being recorded, so a clean record says nothing about a later run without the recorder.

Move the inputs to the GPU before the block and capture tensors after it. If a block has no
recorded operator, a CPU tensor in it makes the device ``cpu+cuda``, which the check rejects.

What the recorder cannot see:

- Operators that run in another thread or process.
- Kernels that bypass the PyTorch dispatcher, such as Triton. Call those operators through
  ``RouteRecorder.run_registry_op``. For them the record holds the class that the registry
  returned and the last backward that the operator reported, not the kernel launch.
- The name of a custom operator registered as ``CompositeImplicitAutograd``, except under
  ``inference_mode``. Elsewhere PyTorch hands over only the operators that it calls.
- ``aten`` operators other than dense matrix products, convolutions, attention, the fused RMSNorm
  and LayerNorm, such as ``torch.sparse.mm``. Nor is their device reported next to a recorded
  operator.
- An RMSNorm that PyTorch splits into ``pow``, ``mean`` and ``rsqrt``, or the forward of RL-Kernel's
  own kernel, next to a fused one. Without a fused one, ``route.rms_norm`` is missing.
- The width that an RMSNorm or a LayerNorm normalizes over, and its ``eps``. A norm over single
  heads takes the same route. A shape check or a comparison of values finds the width. Within a
  tier, a wrong ``eps`` shows only in a state of low energy. A comparison of bits can find it at any
  energy.
- The batch size of anything but the forward of an attention call. Without one, also if its
  backward is in the block, ``compute_dtype`` and ``max_batch_size`` are what the caller declared.
- Dropout and ``is_causal`` of an attention call.
- Whether ``CUBLAS_WORKSPACE_CONFIG`` was set before the first CUDA call, as it must be.
- TorchScript, exported packages, and a function compiled with a backend that keeps the eager
  autograd graph when only its backward runs inside the block. See ``_in_compiled_call``.
"""

from __future__ import annotations

import collections
import contextlib
import functools
import importlib.metadata
import os
import shutil
import subprocess
import sys
import types
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Union

import torch
from torch._C import DispatchKey
from torch._dynamo import eval_frame
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

from rl_engine.models.ltx.evidence import EvidenceError, EvidenceManifest, _Record
from rl_engine.ops.autograd.backward_runtime import snapshot_backward_runtime
from rl_engine.runtime.provenance.identity import stable_operator_path

Scalar = Union[str, int, bool]

STRICT_FLAGS: Mapping[str, str | bool] = types.MappingProxyType(
    {
        "tf32": False,
        "cudnn_tf32": False,
        "float32_matmul_precision": "highest",
        # PyTorch's default is True, and the official run keeps it. On the RTX PRO 6000 Blackwell
        # it changes the bits of the output or of a gradient in most BF16 linear cases tried, by
        # up to 3.4e-3 in relative L2 on random inputs. Flash attention kept its bits.
        "bf16_reduced_precision_reduction": False,
        "deterministic": True,
        "deterministic_warn_only": False,
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
    }
)
# The flags that are plain attributes, with the object that holds each one.
_FLAG_ATTRIBUTES: Mapping[str, tuple[Any, str]] = {
    "cudnn_tf32": (torch.backends.cudnn, "allow_tf32"),
    "bf16_reduced_precision_reduction": (
        torch.backends.cuda.matmul,
        "allow_bf16_reduced_precision_reduction",
    ),
    "cudnn_deterministic": (torch.backends.cudnn, "deterministic"),
    "cudnn_benchmark": (torch.backends.cudnn, "benchmark"),
}
_IDENTITY = (
    "device_kind device_name compute_capability torch_version cuda_version driver triton_version"
).split()
# The two settings that PyTorch documents as deterministic for cuBLAS.
CUBLAS_WORKSPACE_CONFIGS = (":4096:8", ":16:8")
ATTENTION_PINS = {
    "attention_function": "SDPA[FLASH_ATTENTION]",
    "masked_attention_function": "SDPA[EFFICIENT_ATTENTION]",
}


@dataclass(frozen=True)
class OperatorRoute(_Record):
    """The approved kernel of one operator and its floating-point dtype.

    The dtype covers the inputs and, except for attention and the norms, the output.
    """

    route: str
    dtype: str | None


@dataclass(frozen=True)
class StrictProfile(_Record):
    """Everything that a strict run on one GPU model must match."""

    profile_id: str
    device_kind: str
    device_name: str
    compute_capability: str
    torch_version: str
    cuda_version: str
    driver: str
    triton_version: str
    flags: Mapping[str, str | bool]
    operators: Mapping[str, OperatorRoute]
    compute_dtype: str
    max_batch_size: int

    def runtime(self, operators: Iterable[str]) -> dict[str, Scalar]:
        """Return the approved runtime of a run that uses ``operators``."""
        expected: dict[str, Scalar] = {
            **{name: getattr(self, name) for name in _IDENTITY},
            "torch_compile": False,
            "autocast": False,
            **self.flags,
            "cublas_workspace_config": CUBLAS_WORKSPACE_CONFIGS[0],
        }
        routes = {name: self.operators[name] for name in self.operators if name in operators}
        for name, approved in routes.items():
            expected[f"route.{name}"] = approved.route
            if approved.dtype is not None:
                expected[f"dtype.{name}"] = approved.dtype
        expected["compute_dtype"] = self.compute_dtype
        expected["attention_route"] = str(expected.get("route.attention_unmasked", "none"))
        expected["max_batch_size"] = self.max_batch_size
        return expected


def profile_table(*profiles: StrictProfile) -> Mapping[str, StrictProfile]:
    table: dict[str, StrictProfile] = {}
    for profile in profiles:
        if profile.profile_id in table:
            raise EvidenceError("profile_id", f"{profile.profile_id!r} is defined twice")
        table[profile.profile_id] = profile
    return types.MappingProxyType(table)


_FLASH = "aten::_scaled_dot_product_flash_attention"
_EFFICIENT = "aten::_scaled_dot_product_efficient_attention"

STRICT_PROFILES = profile_table(
    StrictProfile(
        profile_id="ltx2.5-22b-dev-cuda-bf16-strict-rtx-pro-6000-bse-v1",
        device_kind="cuda",
        device_name="NVIDIA RTX PRO 6000 Blackwell Server Edition",
        compute_capability="12.0",
        torch_version="2.13.0+cu130",
        cuda_version="13.0",
        driver="580.105.08",
        triton_version="3.7.1",
        flags=STRICT_FLAGS,
        operators={
            "linear": OperatorRoute("aten::mm", "bfloat16"),
            "linear.backward": OperatorRoute("aten::mm", "bfloat16"),
            "linear_bias": OperatorRoute("aten::addmm", "bfloat16"),
            "linear_bias.backward": OperatorRoute("aten::mm", "bfloat16"),
            "attention_unmasked": OperatorRoute(_FLASH, "bfloat16"),
            "attention_unmasked.backward": OperatorRoute(f"{_FLASH}_backward", "bfloat16"),
            "attention_masked": OperatorRoute(_EFFICIENT, "bfloat16"),
            "attention_masked.backward": OperatorRoute(f"{_EFFICIENT}_backward", "bfloat16"),
            "det_gemm": OperatorRoute(
                "rl_engine.kernels.ops.triton.matmul.det_gemm.TritonDetGemmOp", "bfloat16"
            ),
            "det_gemm.backward": OperatorRoute("triton_det_gemm", None),
            "rms_norm": OperatorRoute("aten::_fused_rms_norm", "bfloat16"),
            "rms_norm.backward": OperatorRoute("aten::_fused_rms_norm_backward", "bfloat16"),
            "layer_norm": OperatorRoute("aten::native_layer_norm", "bfloat16"),
            "layer_norm.backward": OperatorRoute("aten::native_layer_norm_backward", "bfloat16"),
        },
        compute_dtype="bfloat16",
        max_batch_size=1,
    )
)


def check_strict_run(
    manifest: EvidenceManifest, operators: Iterable[str] | None = None
) -> StrictProfile:
    """Reject a recorded run that differs from its profile, naming the first differing key.

    Every operator of the profile must be in the record, unless ``operators`` names a smaller
    set. It may be empty, for a run of plain arithmetic. Operators that the record holds beyond
    that set are checked too.
    """
    profile_id, runtime = manifest.profiles.execution, manifest.runtime
    if profile_id not in STRICT_PROFILES:
        raise EvidenceError("profiles.execution", f"{profile_id!r} is not an approved profile")
    profile = STRICT_PROFILES[profile_id]
    names = set(profile.operators if operators is None else operators)
    for name in sorted(names - set(profile.operators)):
        raise EvidenceError("operators", f"{name!r} is not in {profile_id}")

    allowed = profile.runtime(profile.operators)
    for key in runtime:
        if key not in allowed:
            raise EvidenceError(key, f"is not a key of {profile_id}")
        prefix, _, name = key.partition(".")
        if prefix in ("route", "dtype"):
            names.add(name)
    for key, expected in profile.runtime(names).items():
        if key not in runtime:
            raise EvidenceError(key, f"is missing, expected {expected!r}")
        actual = runtime[key]
        if key == "cublas_workspace_config" and actual in CUBLAS_WORKSPACE_CONFIGS:
            continue
        if type(actual) is not type(expected) or actual != expected:
            raise EvidenceError(key, f"is {actual!r}, expected {expected!r}")
    return profile


def read_flags() -> dict[str, str | bool]:
    """Read the process-wide math flags. PyTorch raises if its two TF32 settings disagree."""
    return {
        "tf32": torch.backends.cuda.matmul.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        **{flag: getattr(*where) for flag, where in _FLAG_ATTRIBUTES.items()},
    }


def _write_flags(flags: Mapping[str, str | bool]) -> None:
    torch.set_float32_matmul_precision(str(flags["float32_matmul_precision"]))  # also sets tf32
    torch.use_deterministic_algorithms(
        bool(flags["deterministic"]), warn_only=bool(flags["deterministic_warn_only"])
    )
    for flag, (holder, name) in _FLAG_ATTRIBUTES.items():
        setattr(holder, name, flags[flag])


@contextlib.contextmanager
def strict_environment() -> Iterator[None]:
    """Set the strict math flags and allow only the approved attention kernels.

    It does not set ``CUBLAS_WORKSPACE_CONFIG``: cuBLAS reads that once, so setting it after the
    first CUDA call would hide a problem instead of fixing it.
    """
    config = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if config not in CUBLAS_WORKSPACE_CONFIGS:
        raise EvidenceError(
            "cublas_workspace_config", f"is {config!r}, expected one of {CUBLAS_WORKSPACE_CONFIGS}"
        )
    before = read_flags()
    try:
        _write_flags(STRICT_FLAGS)
        kernels = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
        with sdpa_kernel(kernels, set_priority=True), torch.autocast("cuda", enabled=False):
            yield
    finally:
        _write_flags(before)


_COMPOSITE = DispatchKey.CompositeImplicitAutograd
_MATRIX_PRODUCTS = frozenset(
    "bmm baddbmm addbmm mv addmv dot vdot _addmm_activation _foreach_mm _grouped_mm _int_mm "
    "_scaled_mm mkldnn_linear".split()
)
_LINEAR_NODES = {"MmBackward0": "linear.backward", "AddmmBackward0": "linear_bias.backward"}
_NORMS = {
    "_fused_rms_norm": "rms_norm",
    "_fused_rms_norm_backward": "rms_norm.backward",
    "native_layer_norm": "layer_norm",
    "native_layer_norm_backward": "layer_norm.backward",
}
# Of attention and the norms. Their other tensors include FP32 results of a BF16 forward.
_KERNEL_INPUTS = "query key value attn_mask attn_bias input weight grad_out grad_out_".split()


@functools.lru_cache(maxsize=None)
def _must_decompose(func: Any) -> bool:
    """Whether ``func`` only calls other operators and has no kernel of its own.

    Under ``inference_mode`` the dispatcher hands such an operator to the mode whole. The math
    attention kernel and custom operators can be one too, but their names say more than their parts.
    """
    name = func.name()
    if not name.startswith("aten::") or name.startswith("aten::_scaled_dot_product"):
        return False
    has_kernel = func.has_kernel_for_dispatch_key
    return has_kernel(_COMPOSITE) and not any(map(has_kernel, (DispatchKey.CUDA, DispatchKey.CPU)))


def _operator(name: str, arguments: Mapping[str, Any]) -> str | None:
    """Return the operator that ``name`` serves, its own name if the profile has none for it,
    or ``None`` if the operator is not recorded.

    Any operator outside ``aten`` may be a kernel that nobody approved. Only the markers of
    ``torch.profiler`` are not: every optimizer step emits them.
    """
    if not name.startswith("aten::"):
        return None if name.startswith("profiler::") else name
    base = name.removeprefix("aten::").rstrip("_")
    if base == "mm":
        node = torch._C._current_autograd_node()  # type: ignore[attr-defined]
        return _LINEAR_NODES.get(node.name() if node else "", "linear")
    if base == "addmm":
        return "linear_bias"
    if "attention" in base:
        mask = arguments.get("attn_mask", arguments.get("attn_bias"))
        operator = "attention_unmasked" if mask is None else "attention_masked"
        return f"{operator}.backward" if base.endswith("_backward") else operator
    if base in _NORMS:
        return _NORMS[base]
    return name if base in _MATRIX_PRODUCTS or "convolution" in base else None


def _in_compiled_call() -> bool:
    """Whether a ``torch.compile`` wrapper or a compiled backward is on this thread's stack.

    PyTorch 2.13 runs a compiled function eagerly while a dispatch mode is active, so the
    operators look the same as in an eager run. The wrapper's frame is what gives it away, also
    when compilation happened before the recording. The frame's ``callback`` is ``None`` for
    ``torch.compiler.disable``, which uses the same file.
    """
    frame = sys._getframe(1)
    while frame is not None:
        filename = frame.f_code.co_filename
        if filename == eval_frame.__file__ and callable(frame.f_locals.get("callback")):
            return True
        if "_aot_autograd" in filename:
            return True
        frame = frame.f_back  # type: ignore[assignment]
    return False


class RouteRecorder(TorchDispatchMode):
    """Collects what the operators of a run really used. Create it with ``record_routes``.

    The flags are read at both ends of the block and at each recorded operator. A flag that is
    changed and restored between two of these reads does not show. A key with several values holds
    all of them, joined with ``+``, which no profile approves.
    """

    def __init__(self) -> None:
        super().__init__()
        self._seen: dict[str, set[Scalar]] = collections.defaultdict(set)
        self._devices: set[torch.device] = set()  # of the recorded operators
        self._all_devices: set[torch.device] = set()
        self.attention_batches: list[int] = []

    def observe(self, key: str, value: Scalar) -> None:
        self._seen[key].add(value)

    def observe_flags(self) -> None:
        for key, value in read_flags().items():
            self.observe(key, value)
        config = os.environ.get("CUBLAS_WORKSPACE_CONFIG", "unset")
        self.observe("cublas_workspace_config", config)

    def _record(self, operator: str, route: str, values: Iterable[Any]) -> None:
        self.observe(f"route.{operator}", route)
        for tensor in _tensors(values):
            self._devices |= _placement(tensor)
            if tensor.is_floating_point():
                self.observe(f"dtype.{operator}", str(tensor.dtype).replace("torch.", ""))
        self.observe_flags()

    def __torch_dispatch__(
        self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: Any = None
    ) -> Any:
        kwargs = kwargs or {}
        if _must_decompose(func):
            with self:
                return func._op_dk(_COMPOSITE, *args, **kwargs)
        self.observe("torch_compile", _in_compiled_call())
        output = func(*args, **kwargs)
        for tensor in _tensors([*args, *kwargs.values()]):
            self._all_devices |= _placement(tensor)
        name = func.name().partition(".")[0]
        names = (argument.name for argument in func._schema.arguments)
        arguments = {**dict(zip(names, args)), **kwargs}
        operator = _operator(name, arguments)
        if operator is not None:
            values = [*arguments.values(), output]
            if operator.startswith(("attention", "rms_norm", "layer_norm")):
                values = [arguments.get(key) for key in _KERNEL_INPUTS]
            if operator in ("attention_unmasked", "attention_masked"):
                self.attention_batches.append(arguments["query"].shape[0])
            self._record(operator, name, values)
        return output

    def run_registry_op(self, operator: str, *tensors: torch.Tensor) -> torch.Tensor:
        """Run the operator that ``kernel_registry`` returns and record its class."""
        from rl_engine.runtime.registry import kernel_registry  # probes every backend

        implementation = kernel_registry.get_op(operator, tensors[0].device)
        output = implementation(*tensors)
        self._record(operator, stable_operator_path(implementation), (*tensors, output))
        return output

    def runtime(
        self, compute_dtype: str | None = None, max_batch_size: int | None = None
    ) -> dict[str, Scalar]:
        """Return the observed values under the keys of ``EvidenceManifest.runtime``.

        ``compute_dtype`` and ``max_batch_size`` come from the attention calls. Only a run without
        any uses the arguments: they are then the caller's claim. ``compute_dtype`` is the dtype
        that the model computes in, also for a block whose own arithmetic is FP32, such as
        guidance or an optimizer step. The device is that of the recorded operators, or of every
        tensor if there are none.
        """
        if not self._all_devices and not self._devices:
            raise EvidenceError("route", "no operator was recorded")
        declared = {"compute_dtype": compute_dtype, "max_batch_size": max_batch_size}
        for key, value in declared.items():
            if value is None and not self.attention_batches:
                raise EvidenceError(key, "no attention call was recorded, so it must be declared")
        seen = collections.defaultdict(set, {k: set(v) for k, v in self._seen.items()})
        for device in self._devices or self._all_devices:
            for key, value in _device_identity(device).items():
                seen[key].add(value)
        if self.attention_batches:
            for operator in ("attention_unmasked", "attention_masked"):
                seen["compute_dtype"] |= seen[f"dtype.{operator}"]
            max_batch_size = max(self.attention_batches)
        else:
            seen["compute_dtype"] = {str(compute_dtype)}
        runtime = {key: _merged(values) for key, values in seen.items() if values}
        return {
            **runtime,
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda),
            "triton_version": _version("triton"),
            "attention_route": runtime.get("route.attention_unmasked", "none"),
            "max_batch_size": int(max_batch_size or 0),
        }


def _tensors(values: Iterable[Any]) -> Iterator[torch.Tensor]:
    for value in values:
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, (list, tuple)):  # torch.cat and the foreach operators
            yield from _tensors(value)


def _placement(tensor: torch.Tensor) -> set[torch.device]:
    """The device of ``tensor``. Like PyTorch, treat a CPU scalar as a number without one."""
    is_number = tensor.dim() == 0 and tensor.device.type == "cpu"
    return set() if is_number else {tensor.device}


def _merged(values: set[Scalar]) -> Scalar:
    return next(iter(values)) if len(values) == 1 else "+".join(sorted(map(str, values)))


class _AutocastWatch(TorchFunctionMode):
    """Records autocast around each PyTorch call. Inside an operator it always reads as off."""

    def __init__(self, recorder: RouteRecorder) -> None:
        super().__init__()
        self._recorder = recorder

    def __torch_function__(
        self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: Any = None
    ) -> Any:
        enabled = any(map(torch.is_autocast_enabled, ("cuda", "cpu")))
        self._recorder.observe("autocast", enabled)
        return func(*args, **(kwargs or {}))


@contextlib.contextmanager
def record_routes() -> Iterator[RouteRecorder]:
    """Record the operators of the block. Read ``runtime()`` after the block has ended.

    Enter ``strict_environment`` first: the flags are read as soon as the recording starts.
    """
    recorder = RouteRecorder()
    recorder.observe_flags()
    before = snapshot_backward_runtime()
    with _AutocastWatch(recorder), recorder:
        yield recorder
    recorder.observe_flags()
    for kind, event in snapshot_backward_runtime().items():
        if event != before.get(kind):
            recorder.observe(f"route.{kind}.backward", event["impl"])


def _version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "none"


@functools.lru_cache(maxsize=None)
def _driver_version() -> str:
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return "unknown"
    command = [nvidia_smi, "--query-gpu=driver_version", "--format=csv,noheader"]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    return result.stdout.split()[0]


def _device_identity(device: torch.device) -> dict[str, Scalar]:
    if device.type != "cuda":
        kind = name = device.type
        capability = driver = "none"
    else:
        kind = "rocm" if torch.version.hip else "cuda"
        name = torch.cuda.get_device_name(device)
        capability = ".".join(map(str, torch.cuda.get_device_capability(device)))
        driver = _driver_version()
    return {
        "device_kind": kind,
        "device_name": name,
        "compute_capability": capability,
        "driver": driver,
    }


def pin_vendor_attention(model: torch.nn.Module) -> None:
    """Pin the attention of a vendor (``ltx_core``) model to the approved kernels."""
    from ltx_core.loader.attention_ops import set_attention_module_op
    from ltx_core.model.transformer.attention import AttentionFunction, MaskedAttentionFunction

    pins = set_attention_module_op(
        AttentionFunction.SDPA_FLASH, MaskedAttentionFunction.SDPA_EFFICIENT
    )
    pins.mutator(model)
    check_attention_pins(model)  # the vendor's op silently skips a model without attention


def check_attention_pins(model: torch.nn.Module) -> None:
    """Check both attention callables of every module, naming the first that is not pinned."""
    found = False
    for path, module in model.named_modules():
        if not all(hasattr(module, slot) for slot in ATTENTION_PINS):
            continue
        found = True
        for slot, expected in ATTENTION_PINS.items():
            function = getattr(module, slot)
            label = getattr(function, "label", type(function).__name__)
            if label != expected:
                name = f"{path}.{slot}" if path else slot
                raise EvidenceError(name, f"is {label!r}, expected {expected!r}")
    if not found:
        raise EvidenceError(
            "attention_function", f"{type(model).__name__} has no attention module to pin"
        )
