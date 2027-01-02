# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Versions, extension and device of this process, for the header of a readback line."""

from __future__ import annotations

import functools
import hashlib
import importlib.metadata
import os
from collections.abc import Iterable
from typing import Any

import torch


def versions(packages: Iterable[str]) -> dict[str, str | None]:
    """Installed version of each distribution, with the CUDA or HIP version of PyTorch."""
    record: dict[str, str | None] = {"cuda": torch.version.cuda, "hip": torch.version.hip}
    for name in packages:
        try:
            record[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            record[name] = None
    return record


@functools.lru_cache(maxsize=1)
def extension() -> dict[str, Any]:
    """The loaded ``rl_engine._C``: path and SHA-256, since an editable install can move it."""
    try:
        from rl_engine import _C
    except ImportError as exc:
        return {"loaded": False, "error": repr(exc)}
    path = os.path.realpath(_C.__file__)
    with open(path, "rb") as handle:
        return {"loaded": True, "path": path, "sha256": hashlib.sha256(handle.read()).hexdigest()}


def read_platform() -> str:
    """``cuda-8.9`` with the compute capability, ``rocm-gfx942``, or ``cpu``."""
    if not torch.cuda.is_available():
        return "cpu"
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    if torch.version.hip is not None:
        return f"rocm-{properties.gcnArchName.split(':')[0]}"
    return f"cuda-{properties.major}.{properties.minor}"
