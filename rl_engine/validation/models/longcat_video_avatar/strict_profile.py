# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Strict CUDA profile of LongCat-Video-Avatar 1.6: environment, recorder and check.

``strict_profiles.json`` has one entry per card and software. Another card needs only another
entry (``strict_probe --propose``). A row uses it like this::

    profile_id = current_profile_id()
    with strict_environment(profile_id), record_run(profile_id, "dit") as run:
        output = block(...)
        output.backward(cotangent)
    check_strict_run(run.record, profile_id, "dit", required={
        "flash_attn::_flash_attn_forward": 3,
        "flash_attn::_flash_attn_backward[deterministic]": 3,
        "flash_attn::_flash_attn_varlen_forward": 1,
        "flash_attn::_flash_attn_varlen_backward[deterministic]": 1,
    })

The record counts each operator that PyTorch dispatched and that returned. The check refuses each
one whose name matches ``_LISTED``, unless the entry lists it with the dtypes of its inputs. A call
that raised is recorded as ``<route>[failed]``. For a listed name it is refused, even if a second
try succeeded. The record does not show:

- Kernels that bypass the dispatcher, such as those of Triton. A wrong count in
  ``required`` reveals one that replaced a listed call. ``check_vendor_attention`` reads the
  switches of the pinned model.
- Operators that another one calls inside, such as ``aten::cudnn_convolution``, or that a tensor
  subclass runs in place of one.
- Attention made of other operators: ``required={}`` states only that no FlashAttention route ran.
- The mode of a backward that did not run: FlashAttention's forward does not carry the
  ``deterministic`` argument. Its other arguments, such as dropout and scale, are not checked.
- The dtype and device of operators that ``_LISTED`` leaves out, such as ``aten::mul``. The record
  has the dtypes, and the device only if no listed operator ran.
- Which layer used which dtype, if a route is listed with more than one.
- The parts of a TorchScript function that PyTorch has fused, and autocast that such a function or
  another dispatch mode switches on itself.
- Work outside the block, in another process or in another Python thread, and whether the recorded
  environment variables had their values before the first CUDA call, as they must.
- Which copy of flash_attn was imported. ``flash_attn_version`` is the one of the installed wheel.
  It names the build only if the wheel has a local version.
- Which cuBLAS and cuDNN were loaded. ``cuda_version`` is the one that PyTorch was built for.
- The memory peak before a reset or a nested ``record_run`` inside the block.
- That the values are correct.

The probe must run every route of ``dit``. Add a component for others, such as collectives.

Move inputs to the GPU before the block and take timings outside it. The recorder and the flags
are ported from ``rl_engine/models/ltx/strict_profile.py`` (#1382).
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import os
import re
import subprocess
import sys
import traceback
import uuid
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch._C import DispatchKey
from torch._dynamo import eval_frame
from torch.utils._python_dispatch import TorchDispatchMode

from rl_engine.validation.cross_config._execution import canonical_fingerprint
from rl_engine.validation.cross_config._json import strict_json_loads
from rl_engine.validation.cross_config.schema import SerializableModel

PROFILES = Path(__file__).with_name("strict_profiles.json")
# The same for every card, so an entry cannot weaken them. The pinned demo keeps PyTorch's defaults,
# except cudnn.benchmark with --compile_vae. Without cuDNN, aten::convolution uses another kernel.
STRICT_FLAGS: dict[str, Any] = {
    "tf32": False,
    "cudnn_tf32": False,
    "float32_matmul_precision": "highest",
    "bf16_reduced_precision_reduction": False,
    "deterministic": True,
    "deterministic_warn_only": False,
    "cudnn_enabled": True,
    "cudnn_deterministic": True,
    "cudnn_benchmark": False,
    "cublas_workspace_config": ":4096:8",
    "nvidia_tf32_override": "unset",  # 1 turns TF32 on in cuBLAS, and PyTorch's flags stay off
    # cuBLASLt and the old cuDNN API give other bits under the same operator names.
    "blas_library": "Cublas",
    "torch_cudnn_v8_api_disabled": "unset",
}
_MATMUL, _CUDNN = torch.backends.cuda.matmul, torch.backends.cudnn
_FLAG_ATTRIBUTES: dict[str, tuple[Any, str]] = {
    "cudnn_tf32": (_CUDNN, "allow_tf32"),
    "bf16_reduced_precision_reduction": (_MATMUL, "allow_bf16_reduced_precision_reduction"),
    "cudnn_enabled": (_CUDNN, "enabled"),
    "cudnn_deterministic": (_CUDNN, "deterministic"),
    "cudnn_benchmark": (_CUDNN, "benchmark"),
}
# Names that an entry must list: common matrix products, attention, convolutions, normalizations,
# a failed call of one, and all outside aten except the markers of torch.profiler.
_LISTED = re.compile(
    r"(?!aten::|profiler::)|aten::(_softmax|v?dot|.*(mm|mv|_addmm_activation|mkldnn_linear)"
    r"|_transformer_encoder_layer.*|.*(attention|convolution|(layer|rms|batch|group|instance)_norm)"
    r".*)(\[failed\])?$"
)
_SIZES = ("peak_allocated_gib", "peak_reserved_gib", "total_gib")


class StrictProfileError(ValueError):
    """A run or a record that differs from the strict profile."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise StrictProfileError(message)


def _require_equal(where: str, actual: Mapping[str, Any], expected: Mapping[str, Any]) -> None:
    for name in sorted({*actual, *expected}):
        found, wanted = actual.get(name, "missing"), expected.get(name, "missing")
        same = type(found) is type(wanted) and found == wanted
        _require(same, f"{where}.{name} is {found!r}, expected {wanted!r}")


def load_profiles() -> dict[str, Any]:
    return strict_json_loads(PROFILES.read_text(encoding="utf-8"))


def _get_profile(profile_id: str, component: str | None = None) -> dict[str, Any]:
    profiles = load_profiles()
    _require(profile_id in profiles, f"profile {profile_id!r} is not registered")
    profile = profiles[profile_id]
    known = component is None or component in profile["components"]
    _require(known, f"component {component!r} is not in {profile_id}")
    return profile


def current_profile_id() -> str:
    """Return the entry of the current card and software."""
    identity = read_identity()
    found = [name for name, entry in load_profiles().items() if entry["identity"] == identity]
    _require(
        len(found) == 1,
        f"{len(found)} profiles match {identity}. To add an entry, run "
        "python -m rl_engine.validation.models.longcat_video_avatar.strict_probe --propose NEW_ID",
    )
    return found[0]


def read_identity(device: torch.device | None = None) -> dict[str, str]:
    """Read the card, by default the current one, and the software that is installed."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kind = name = device.type
    capability = driver = flash_attn_version = "none"
    if kind == "cuda":
        name = torch.cuda.get_device_name(device)
        capability = ".".join(map(str, torch.cuda.get_device_capability(device)))
        command = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
        driver = subprocess.check_output(command, text=True).split()[0]
    with contextlib.suppress(importlib.metadata.PackageNotFoundError):
        # Not flash_attn.__version__, which leaves out the local part that names the build.
        flash_attn_version = importlib.metadata.version("flash-attn")
    return {
        "device_kind": kind,
        "device_name": name,
        "compute_capability": capability,
        "driver": driver,
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
        "flash_attn_version": flash_attn_version,
    }


def read_flags() -> dict[str, Any]:
    return {
        "tf32": _MATMUL.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG", "unset"),
        "nvidia_tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE", "unset"),
        "blas_library": torch.backends.cuda.preferred_blas_library().name,
        "torch_cudnn_v8_api_disabled": os.environ.get("TORCH_CUDNN_V8_API_DISABLED", "unset"),
        **{flag: getattr(*where) for flag, where in _FLAG_ATTRIBUTES.items()},
    }


def _write_flags(flags: Mapping[str, Any]) -> None:
    torch.set_float32_matmul_precision(flags["float32_matmul_precision"])  # also sets tf32
    torch.backends.cuda.preferred_blas_library(flags["blas_library"].lower())
    torch.use_deterministic_algorithms(
        flags["deterministic"], warn_only=flags["deterministic_warn_only"]
    )
    for flag, (holder, name) in _FLAG_ATTRIBUTES.items():
        setattr(holder, name, flags[flag])


@contextlib.contextmanager
def strict_environment(profile_id: str) -> Iterator[None]:
    """Check the card and the software, set the strict flags, and restore the old ones.

    Environment variables are only checked: the libraries read them once, so setting them here would
    hide a problem.
    """
    _require_equal("identity", read_identity(), _get_profile(profile_id)["identity"])
    before = read_flags()
    try:
        _write_flags(STRICT_FLAGS)
        _require_equal("flags", read_flags(), STRICT_FLAGS)
        yield
    finally:
        _write_flags(before)


@dataclass(frozen=True)
class RunRecord(SerializableModel):
    """What one run really used. A setting that changed during the run is joined with ``+``."""

    profile_id: str
    component: str
    run_id: str
    identity: dict[str, str]
    flags: dict[str, Any]
    routes: dict[str, int]
    dtypes: dict[str, list[str]]  # one text per kind of call, such as "bfloat16+float32"
    memory: dict[str, Any]
    digest: str

    @classmethod
    def seal(cls, **fields: Any) -> RunRecord:
        """Add the digest. It reveals a later edit, not a record that never was a real run."""
        return cls(**fields, digest=canonical_fingerprint(fields))

    @classmethod
    def from_json(cls, text: str) -> RunRecord:
        try:
            return cls(**strict_json_loads(text))
        except TypeError as error:
            raise StrictProfileError(f"not a run record: {error}") from error


def check_strict_run(
    record: RunRecord, profile_id: str, component: str, *, required: Mapping[str, int]
) -> None:
    """Refuse a record that differs from the profile, and name the first difference.

    ``required`` gives the exact call count of routes that must have run. It must name every
    FlashAttention route of the run, so ``{}`` states that no such route ran.
    """
    content = record.to_dict()
    digest = content.pop("digest")
    _require(digest == canonical_fingerprint(content), "digest does not match the record")
    _require(record.profile_id == profile_id, f"profile_id is {record.profile_id!r}")
    _require(record.component == component, f"component is {record.component!r}")
    profile = _get_profile(profile_id, component)
    _require(bool(record.routes), "no operator was recorded")
    _require_equal("identity", record.identity, profile["identity"])

    flags = dict(record.flags)
    autocast = str(flags.pop("autocast", "missing"))
    allowed = {"none", "float32"}  # the pinned model computes its modulation in FP32
    _require(set(autocast.split("+")) <= allowed, f"flags.autocast is {autocast!r}")
    _require_equal("flags", flags, {**STRICT_FLAGS, "torch_compile": False})

    approved = profile["components"][component]
    for route in filter(_LISTED.match, record.routes):
        dtypes, expected = record.dtypes.get(route), approved.get(route, [])
        _require(
            bool(dtypes) and set(dtypes or ()) <= set(expected),
            f"route {route} with {dtypes} is not approved for {component}, approved: {expected}",
        )
    attention = {route for route in record.routes if route.startswith("flash_attn::")}
    for route in sorted({*attention, *required}):
        count, wanted = record.routes.get(route, 0), required.get(route, 0)
        _require(count == wanted, f"{route} ran {count} times, expected {wanted}")
    check_memory(record.memory)


def check_memory(memory: Mapping[str, Any]) -> None:
    """Refuse a memory record without a valid rank, or with sizes that contradict each other."""
    sizes: list[Any] = [memory.get(name) for name in _SIZES]
    ranks: list[Any] = [0, memory.get("rank"), memory.get("world_size")]
    _require(
        [type(x) for x in ranks + sizes] == [int] * 3 + [float] * 3
        and ranks[0] <= ranks[1] < ranks[2]
        and 0 < sizes[0] <= sizes[1] <= sizes[2],
        f"memory is incomplete or inconsistent: {dict(memory)}",
    )


def _read_memory() -> dict[str, Any]:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        rank, world_size = torch.distributed.get_rank(), torch.distributed.get_world_size()
    else:
        rank, world_size = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    sizes = [0, 0, 0]
    if torch.cuda.is_available():
        sizes = [torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()]
        sizes.append(torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory)
    gib = {name: size / 2**30 for name, size in zip(_SIZES, sizes)}
    return {"rank": rank, "world_size": world_size, **gib}


def check_vendor_attention(model: torch.nn.Module) -> None:
    """Refuse a pinned model if a switch of any module selects another attention route."""
    found = False
    for path, module in model.named_modules():
        switches = {name: on for name, on in vars(module).items() if name.startswith("enable_")}
        if "enable_flashattn2" in switches:
            found = True
            _require_equal(path, switches, {n: n == "enable_flashattn2" for n in switches})
    _require(found, f"{type(model).__name__} has no attention switch")


def _tensors(values: Iterable[Any]) -> Iterator[torch.Tensor]:
    for value in values:
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, (list, tuple)):
            yield from _tensors(value)


def _joined(values: set[Any]) -> Any:
    return next(iter(values)) if len(values) == 1 else "+".join(sorted(map(str, values)))


def _in_compiled_call() -> bool:
    """Whether a ``torch.compile`` wrapper or a compiled backward is on this thread's stack.

    PyTorch runs a compiled function eagerly while it is being recorded, so the operators look the
    same. The ``callback`` of the wrapper is ``None`` for ``torch.compiler.disable``.
    """
    return any(
        "_aot_autograd" in frame.f_code.co_filename
        or frame.f_code.co_filename == eval_frame.__file__
        and callable(frame.f_locals.get("callback"))
        for frame, _ in traceback.walk_stack(sys._getframe())
    )


class StrictRun(TorchDispatchMode):
    """Collects the operators of a run. Create it with ``record_run``."""

    def __init__(self) -> None:
        super().__init__()
        self._record: RunRecord | None = None
        self._routes: Counter[str] = Counter()
        self._dtypes: dict[str, set[str]] = defaultdict(set)
        self._flags: dict[str, set[Any]] = defaultdict(set)
        self._devices: dict[bool, set[torch.device]] = defaultdict(set)

    @property
    def record(self) -> RunRecord:
        if self._record is None:
            raise StrictProfileError("no record: the block has not ended, or it failed")
        return self._record

    def _observe_flags(self) -> None:
        for name, value in read_flags().items():
            self._flags[name].add(value)

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        kwargs = kwargs or {}
        self._observe_flags()
        self._flags["torch_compile"].add(_in_compiled_call())
        with torch._C._RestorePythonTLSSnapshot():  # inside an operator, autocast reads as off
            autocast = torch.is_autocast_enabled("cuda")
        dtype = str(torch.get_autocast_dtype("cuda")).removeprefix("torch.")
        self._flags["autocast"].add(dtype if autocast else "none")
        composite, *kernels = map(
            func.has_kernel_for_dispatch_key,
            (DispatchKey.CompositeImplicitAutograd, DispatchKey.CUDA, DispatchKey.CPU),
        )
        if composite and not any(kernels) and func.namespace == "aten":
            with self:  # inference_mode hands over linear or matmul whole: record its parts
                return func._op_dk(DispatchKey.CompositeImplicitAutograd, *args, **kwargs)
        route = func.name().partition(".")[0].rstrip("_")
        named = {**dict(zip((x.name for x in func._schema.arguments), args)), **kwargs}
        if "deterministic" in named:
            route += "[deterministic]" if named["deterministic"] else "[nondeterministic]"
        tensors = list(_tensors(named.values()))
        dtypes = {str(x.dtype).removeprefix("torch.") for x in tensors if x.is_floating_point()}
        self._dtypes[route].add("+".join(sorted(dtypes)))
        # Like PyTorch, treat a CPU scalar as a number without a device.
        listed = bool(_LISTED.match(route))
        self._devices[listed] |= {x.device for x in tensors if x.dim() or x.is_cuda}
        try:
            output = func(*args, **kwargs)
        except Exception:
            self._routes[f"{route}[failed]"] += 1
            raise
        self._routes[route] += 1
        return output

    def _finish(self, profile_id: str, component: str) -> None:
        self._observe_flags()
        # The listed operators decide the device, because others may prepare inputs on the CPU.
        devices = self._devices[True] or self._devices[False] or {torch.device("cpu")}
        for device in devices:
            current = device.type != "cuda" or device.index == torch.cuda.current_device()
            _require(current, f"the run used {device}, but memory is read from the current card")
        identities = [read_identity(device) for device in devices]
        self._record = RunRecord.seal(
            profile_id=profile_id,
            component=component,
            run_id=uuid.uuid4().hex,
            identity={name: _joined({x[name] for x in identities}) for name in identities[0]},
            flags={name: _joined(values) for name, values in self._flags.items()},
            routes=dict(self._routes),
            dtypes={route: sorted(dtypes) for route, dtypes in self._dtypes.items()},
            memory=_read_memory(),
        )


@contextlib.contextmanager
def record_run(profile_id: str, component: str) -> Iterator[StrictRun]:
    """Record the operators of the block, and read ``run.record`` after it.

    It changes no flag, and it resets PyTorch's peak memory statistics. The flags are read at both
    ends and at each operator. In all, the recorder adds about 20 us per operator on an idle host.
    """
    _get_profile(profile_id, component)
    run = StrictRun()
    run._observe_flags()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    with run:
        yield run
    run._finish(profile_id, component)
