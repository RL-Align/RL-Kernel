# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ascend NPU deterministic sampling backend (Issue #563 Task 49)."""

from __future__ import annotations

from typing import Any

import torch

from rl_engine.backends.cpu.sampling.deterministic_sampling import (
    PyTorchDeterministicSamplingOp,
)


class DeterministicSamplingAscendOp(PyTorchDeterministicSamplingOp):
    """Ascend NPU deterministic sampling with FP32 math and ascending-token-ID tie-breaking.

    Runs natively on NPU tensors via deterministic PyTorch / torch_npu ops. By
    default (``require_npu=True``) it fails closed on non-NPU tensors; unit tests
    may opt into CPU execution via ``DeterministicSamplingAscendOp(require_npu=False)``.
    """

    backend_id = "ascend.sampling.deterministic.v1"
    platform = "npu"

    def __init__(self, *, require_npu: bool = True) -> None:
        if not isinstance(require_npu, bool):
            raise TypeError(f"require_npu must be a bool, got {type(require_npu).__name__}")
        self._require_npu = require_npu

    @property
    def require_npu(self) -> bool:
        return self._require_npu

    def _validate_device(self, logits: torch.Tensor) -> None:
        super()._validate_device(logits)
        device_type = logits.device.type
        if self._require_npu:
            if device_type != "npu":
                raise RuntimeError(
                    f"DeterministicSamplingAscendOp requires NPU tensors, got {logits.device}"
                )
        elif device_type not in ("npu", "cpu"):
            raise RuntimeError(
                "DeterministicSamplingAscendOp(require_npu=False) only supports NPU or CPU "
                f"tensors, got {logits.device}"
            )

    def _validate_deterministic(self, deterministic: Any) -> None:
        super()._validate_deterministic(deterministic)
        if not deterministic:
            raise ValueError("DeterministicSamplingAscendOp only supports deterministic=True")

    def provenance(self, *, device: torch.device | str | None = None) -> dict[str, Any]:
        info = super().provenance(device=device)
        info["device_policy"] = "npu_strict" if self._require_npu else "npu_or_cpu_test"
        return info


__all__ = ["DeterministicSamplingAscendOp"]
