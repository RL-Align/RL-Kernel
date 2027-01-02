# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import importlib

import torch

from rl_engine.platforms.constants import DeviceType
from rl_engine.utils.logger import logger


def _npu_available() -> bool:
    """torch.npu only exists after torch_npu is imported; probe defensively."""
    try:
        import torch_npu  # noqa: F401

        return hasattr(torch, "npu") and torch.npu.is_available()
    except Exception:
        return False


def is_musa_available() -> bool:
    """Return whether torch_musa is installed and a MUSA device is usable."""
    try:
        importlib.import_module("torch_musa")
    except ModuleNotFoundError as exc:
        # Only the absent vendor runtime is normal; a missing submodule or
        # dependency of an installed torch_musa must not be mistaken for
        # "no MUSA hardware".
        if exc.name == "torch_musa":
            return False
        logger.warning("MUSA availability check failed: %s", exc)
        return False
    except Exception as exc:
        logger.warning("MUSA availability check failed: %s", exc)
        return False
    if not hasattr(torch, "musa"):
        logger.warning("torch_musa imported but torch.musa is unavailable")
        return False
    try:
        return bool(torch.musa.is_available())
    except Exception as exc:
        logger.warning("MUSA availability check failed: %s", exc)
        return False


def runtime_device_type() -> str:
    """Return the backend that actually executes in this process.

    A vendor runtime can sit behind a CUDA-shaped API: ROCm reports its devices
    through ``torch.cuda``, and a Moore Threads environment can alias the same
    names. The vendor runtime therefore wins over the API surface, so a device
    name is never mistaken for the hardware that runs it.
    """

    if is_musa_available():
        return DeviceType.MUSA.value
    if _npu_available():
        return DeviceType.NPU.value
    if getattr(torch.version, "hip", None) is not None and torch.cuda.is_available():
        return DeviceType.ROCM.value
    if torch.cuda.is_available():
        return DeviceType.CUDA.value
    return DeviceType.CPU.value


def resolve_device_type(requested: str) -> str:
    """Classify a requested device name for dispatch.

    This answers what the caller asked for, not what can execute here:
    ``runtime_device_type`` reports the executable hardware, and the two
    intentionally differ on, for example, a headless ROCm build.

    ``cuda``/``gpu`` keep their declared meaning unless the process runs on a
    vendor runtime that aliases the CUDA API; then the vendor name wins so
    dispatch cannot select an NVIDIA backend on hardware that is not NVIDIA.
    A machine without that vendor runtime keeps the requested name, including
    the CPU-only case where ``cuda`` still describes the caller's intent.
    Explicit vendor names are trusted as written; ``hip`` normalizes to
    ``rocm``, and ``musa``/``npu`` pass through. Dispatch is responsible for
    rejecting a request it cannot satisfy: a ``musa`` request without a MUSA
    runtime raises, while a ``rocm``/``hip`` request is passed through to the
    ROCm platform.

    The MUSA and NPU alias decisions reuse ``device_ctx`` rather than probing
    the runtime again, so they cost nothing per request. ROCm is decided by
    build identity: a ROCm wheel cannot run NVIDIA kernels even when no device
    is visible.
    """

    name = str(requested).strip().lower()
    if name.startswith("torch.device("):
        name = name.removeprefix("torch.device(").removesuffix(")").strip("'\"")
    name = name.split(":", 1)[0]
    if name in {"cuda", "gpu"}:
        if device_ctx.device_type == DeviceType.MUSA.value:
            return DeviceType.MUSA.value
        if device_ctx.device_type == DeviceType.NPU.value:
            return DeviceType.NPU.value
        if getattr(torch.version, "hip", None) is not None:
            return DeviceType.ROCM.value
        return DeviceType.CUDA.value
    return {"hip": DeviceType.ROCM.value}.get(name, name)


class DeviceContext:
    """
    Hardware-aware context manager for high-performance RL tasks.

    Provides transparent support for AMD (ROCm/HIP), NVIDIA (CUDA) and Huawei
    Ascend (NPU/CANN) architectures to ensure backend-agnostic scaling for RL
    operators.
    Provides transparent support for AMD (ROCm/HIP), NVIDIA (CUDA), and
    Moore Threads (MUSA) architectures.
    """

    def __init__(self):
        self.device_type = runtime_device_type()
        self.is_musa = self.device_type == DeviceType.MUSA.value
        self.is_rocm = self.device_type == DeviceType.ROCM.value
        self.backend_version = "N/A"

        if self.device_type == DeviceType.MUSA.value:
            self.device = torch.device(DeviceType.MUSA.value)
            self.backend_version = str(getattr(torch.version, "musa", "N/A"))
            logger.info_once(
                "RL-Engine initialized with Moore Threads MUSA backend"
                f" (Version: {self.backend_version})"
            )
        elif self.device_type == DeviceType.ROCM.value:
            self.device = torch.device(DeviceType.CUDA.value)
            self.backend_version = torch.version.hip
            logger.info_once(
                f"RL-Engine initialized with AMD ROCm backend (Version: {self.backend_version})"
            )
        elif self.device_type == DeviceType.CUDA.value:
            self.device = torch.device(DeviceType.CUDA.value)
            self.backend_version = torch.version.cuda
            logger.info_once(
                f"RL-Engine initialized with NVIDIA CUDA backend"
                f" (Version: {self.backend_version})"
            )
        elif self.device_type == DeviceType.NPU.value:
            self.device = torch.device(DeviceType.NPU.value)
            self.backend_version = getattr(torch.version, "cann", None) or "N/A"
            logger.info_once(
                f"RL-Engine initialized with Huawei Ascend NPU backend"
                f" (CANN Version: {self.backend_version})"
            )
        else:
            self.device = torch.device(DeviceType.CPU.value)
            logger.warning("No GPU detected. RL-Engine is falling back to CPU mode.")

    def get_preferred_dtype(self):
        """
        Returns the optimal data type for the current hardware.
        AMD ROCm and Moore Threads MUSA typically use bfloat16 for RL workloads.
        """
        return torch.bfloat16 if self.is_rocm or self.is_musa else torch.float16


device_ctx = DeviceContext()
