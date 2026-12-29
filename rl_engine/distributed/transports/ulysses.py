# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Torch-distributed transport for Ulysses all-to-all exchange."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from rl_engine.distributed.algorithms.ulysses_sp import UlyssesSPError, UlyssesSPUnavailable

_SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16, torch.int32)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _normalize_device(device: Any) -> tuple[str, int | None] | None:
    if device is None:
        return None
    if isinstance(device, bool):
        raise UlyssesSPError("device bool is invalid")
    if isinstance(device, int):
        if device < 0:
            raise UlyssesSPError("device index must be nonnegative")
        return "cuda", device
    if isinstance(device, str):
        if device == "cpu":
            return "cpu", None
        if device == "cuda":
            return "cuda", None
        if device.startswith("cuda:"):
            suffix = device[5:]
            if suffix.isascii() and suffix.isdigit():
                return "cuda", int(suffix)
        raise UlyssesSPError(f"invalid device {device!r}")
    if isinstance(device, torch.device):
        if device.type == "cpu":
            return "cpu", None
        if device.type == "cuda":
            if device.index is not None and device.index < 0:
                raise UlyssesSPError("device index must be nonnegative")
            return "cuda", device.index
        raise UlyssesSPError(f"unsupported device type {device.type!r}")
    raise UlyssesSPError(f"invalid device {device!r}")


class TorchDistributedUlyssesTransport:
    """Transport over ``torch.distributed.all_to_all_single`` / ``all_gather_object``."""

    def __init__(
        self,
        group: Any = None,
        *,
        device: Any = None,
        dist_module: Any = None,
    ) -> None:
        self._configured = _normalize_device(device)
        self.group = group
        self.dist_module = torch.distributed if dist_module is None else dist_module
        required = (
            "is_available",
            "is_initialized",
            "get_backend",
            "get_rank",
            "get_world_size",
            "all_gather_object",
        )
        for name in required:
            if not callable(getattr(self.dist_module, name, None)):
                raise UlyssesSPUnavailable(f"distributed module is missing callable {name}()")
        try:
            available = bool(self.dist_module.is_available())
            initialized = bool(self.dist_module.is_initialized())
        except Exception as exc:
            raise UlyssesSPUnavailable(f"distributed availability check failed: {exc}") from exc
        if not (available and initialized):
            raise UlyssesSPUnavailable("torch.distributed is not available/initialized")
        try:
            rank = self.dist_module.get_rank(self.group)
            world = self.dist_module.get_world_size(self.group)
        except Exception as exc:
            raise UlyssesSPUnavailable(f"cannot read process-group rank/world: {exc}") from exc
        if not _is_int(rank) or not _is_int(world) or world <= 0 or not (0 <= rank < world):
            raise UlyssesSPUnavailable("invalid process-group rank/world size")
        self.rank = rank
        self.world_size = world
        self.device = device

    def _configured_device_string(self) -> tuple[str | None, str | None]:
        if self._configured is None:
            return None, None
        kind, index = self._configured
        if kind == "cpu":
            return "cpu", None
        if index is None:
            if not torch.cuda.is_available():
                return None, "configured CUDA device is unavailable"
            return f"cuda:{torch.cuda.current_device()}", None
        return f"cuda:{index}", None

    def observe(self) -> dict[str, Any]:
        observe_error: str | None = None
        backend_raw: str | None = None
        try:
            backend_raw = self.dist_module.get_backend(self.group)
        except Exception as exc:
            observe_error = f"get_backend failed: {type(exc).__name__}: {exc}"
        backend = backend_raw.lower() if isinstance(backend_raw, str) else None
        if torch.version.hip is not None and backend == "nccl":
            backend = "rccl"
        supported = backend in {"gloo", "nccl"}
        device_type = {"gloo": "cpu", "nccl": "cuda", "rccl": "cuda"}.get(backend)
        current_cuda_device: int | None = None
        if device_type == "cuda":
            try:
                if torch.cuda.is_available():
                    current_cuda_device = int(torch.cuda.current_device())
            except Exception as exc:
                observe_error = (
                    observe_error or f"current_device failed: {type(exc).__name__}: {exc}"
                )
        configured_device, configured_error = self._configured_device_string()
        if configured_error and observe_error is None:
            observe_error = configured_error
        api_available = callable(getattr(self.dist_module, "all_to_all_single", None))
        return {
            "backend": backend,
            "backend_supported": supported,
            "backend_device_type": device_type,
            "api_available": api_available,
            "group_rank": self.rank,
            "group_world_size": self.world_size,
            "configured_device": configured_device,
            "current_cuda_device": current_cuda_device,
            "observe_error": observe_error,
        }

    def preflight(self, local_record: dict[str, Any]) -> tuple[dict[str, Any], ...]:
        gathered: list[Any] = [None] * self.world_size
        try:
            self.dist_module.all_gather_object(gathered, local_record, group=self.group)
        except Exception as exc:
            raise UlyssesSPUnavailable(f"all_gather_object failed: {exc}") from exc
        if len(gathered) != self.world_size:
            raise UlyssesSPUnavailable("all_gather_object returned an unexpected length")
        return tuple(gathered)

    def all_to_all_single(
        self,
        input: torch.Tensor,
        *,
        input_split_sizes: Sequence[int],
        output_split_sizes: Sequence[int],
    ) -> torch.Tensor:
        if not isinstance(input, torch.Tensor):
            raise UlyssesSPError("all_to_all_single input must be a Tensor")
        if bool(getattr(input, "is_nested", False)):
            raise UlyssesSPError("all_to_all_single input must be a dense non-nested Tensor")
        if input.ndim < 1:
            raise UlyssesSPError("all_to_all_single input must be 1-D-or-higher Tensor")
        if not input.is_contiguous():
            raise UlyssesSPError("all_to_all_single input must be contiguous")
        if input.dtype not in _SUPPORTED_DTYPES:
            raise UlyssesSPError(f"unsupported all_to_all_single dtype {input.dtype}")
        for name, splits in (
            ("input_split_sizes", input_split_sizes),
            ("output_split_sizes", output_split_sizes),
        ):
            if isinstance(splits, (str, bytes)) or not isinstance(splits, Sequence):
                raise UlyssesSPError(f"{name} must be a sequence")
            if len(splits) != self.world_size:
                raise UlyssesSPError(f"{name} length must equal world_size")
            if any(not _is_int(v) or v < 0 for v in splits):
                raise UlyssesSPError(f"{name} entries must be nonnegative ints")
        if sum(input_split_sizes) != input.shape[0]:
            raise UlyssesSPError("input_split_sizes must sum to input rows")
        output = torch.empty(
            (sum(output_split_sizes), *input.shape[1:]), dtype=input.dtype, device=input.device
        )
        try:
            self.dist_module.all_to_all_single(
                output,
                input,
                output_split_sizes=list(output_split_sizes),
                input_split_sizes=list(input_split_sizes),
                group=self.group,
            )
        except Exception as exc:
            raise UlyssesSPUnavailable(f"all_to_all_single failed: {exc}") from exc
        return output


__all__ = ["TorchDistributedUlyssesTransport"]
