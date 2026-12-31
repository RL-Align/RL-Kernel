# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Paired native measurements, independent of a model's sampling algorithm."""

from __future__ import annotations

import json
import os
import subprocess
from collections import Counter
from collections.abc import Callable, Container, Iterable, Mapping, Sequence
from contextlib import suppress
from importlib import import_module
from importlib.metadata import PackageNotFoundError, distribution, version
from importlib.util import find_spec
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any, TypeVar

import torch

from rl_engine.validation.common.artifacts import sha256_file

T = TypeVar("T")
DEFAULT_PACKAGES = (
    "torch",
    "diffusers",
    "transformers",
    "peft",
    "safetensors",
    "vllm",
    "triton",
)


def source_revision(name: str) -> str:
    """Read VCS metadata for checkouts, source archives and direct URL installs."""
    source = import_module(name).__file__
    if source:
        path = Path(source).resolve()
        for root in path.parents:
            if root.name in {"site-packages", "dist-packages"}:
                break  # A virtualenv inside a checkout does not belong to that checkout.
            if not (root / ".git").exists():
                continue
            # Resolve both objects so an enclosing checkout cannot claim an unpacked archive.
            relative = path.relative_to(root).as_posix()
            with suppress(FileNotFoundError):
                git = subprocess.run(
                    ["git", "-C", str(root), "rev-parse", "HEAD", f"HEAD:{relative}"],
                    capture_output=True,
                    text=True,
                )
                if git.returncode == 0:
                    return git.stdout.splitlines()[0]
            break
    if rev := os.getenv(name.upper() + "_REVISION"):
        return rev
    try:
        url = distribution(name).read_text("direct_url.json")
    except PackageNotFoundError:
        url = None
    commit = json.loads(url or "{}").get("vcs_info", {}).get("commit_id")
    if not commit:
        raise ValueError(
            f"Missing {name} revision. Set {name.upper()}_REVISION for source archives."
        )
    return commit


def provenance(
    *sources: str,
    packages: Iterable[str] = DEFAULT_PACKAGES,
    files: Mapping[str, str | Path] | None = None,
) -> dict[str, Any]:
    """Record installed package versions, upstream source revisions and script digests."""
    versions = {}
    for name in packages:
        if find_spec(name) is not None:
            with suppress(PackageNotFoundError):  # Source checkouts can lack installed metadata.
                versions[name] = version(name)
    info: dict[str, Any] = {
        "versions": versions,
        "revisions": {k: source_revision(k) for k in sources},
    }
    if files:
        for key, path in files.items():
            info[key] = sha256_file(Path(path))
    return info


def environment(
    *,
    packages: tuple[str, ...],
    sources: tuple[str, ...],
    device: torch.device | str | int | None = None,
) -> dict:
    """Record the primary CUDA device used by measure_steps."""
    if device is None:
        device = torch.cuda.current_device()
    # nvidia-smi repeats the host driver version for every GPU.
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    )
    return {
        "gpu": torch.cuda.get_device_name(device),
        "sm": torch.cuda.get_device_capability(device),
        "driver": driver.splitlines()[0].strip(),
        "cuda": torch.version.cuda,
        **provenance(*sources, packages=packages),
    }


def sdpa_backends(events: Iterable[Any]) -> dict[str, int]:
    """Count lowered ATen SDPA kernel dispatches from profiler events."""
    counts = Counter(e.name for e in events)
    return {
        k: n
        for k, n in counts.items()
        if k.startswith("aten::_scaled_dot_product_") and "attention" in k
    }


def check_sdpa_backends(
    kernels: Mapping[str, int],
    *,
    expected_calls: int,
    allowed_backends: Container[str] | None = None,
) -> None:
    """Verify the total number of lowered SDPA calls and their allowed backend names."""
    total = sum(kernels.values())
    invalid = any(
        count <= 0 or (allowed_backends is not None and name not in allowed_backends)
        for name, count in kernels.items()
    )
    if total != expected_calls or invalid:
        raise ValueError(f"expected {expected_calls} SDPA calls, got {dict(kernels)}")


def profile_sdpa(
    forward: Callable[[], T],
    *,
    expected_calls: int,
    allowed_backends: Container[str] | None = None,
) -> tuple[T, dict[str, int]]:
    """Run forward under the CPU profiler and verify lowered SDPA kernel dispatches."""
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
        result = forward()
    kernels = sdpa_backends(trace.events())
    check_sdpa_backends(kernels, expected_calls=expected_calls, allowed_backends=allowed_backends)
    return result, kernels


def differences(
    reference: Mapping[str, torch.Tensor], actual: Mapping[str, torch.Tensor]
) -> dict[str, float]:
    """Max absolute error at each aligned boundary. Never broadcast a missing dimension."""
    if reference.keys() != actual.keys():
        raise ValueError(f"unpaired observations: {reference.keys() ^ actual.keys()}")
    result = {}
    for name, left in reference.items():
        right = actual[name]
        if left.shape != right.shape:
            raise ValueError(f"{name}: {left.shape} != {right.shape}")
        dtype = torch.float64 if torch.float64 in (left.dtype, right.dtype) else torch.float32
        result[name] = (left.to(dtype) - right.to(dtype)).abs().max().item()
    return result


def measure_steps(
    steps: Mapping[str, Callable[[], None]],
    *,
    device: torch.device | str | int | None = None,
    extra_devices: Sequence[torch.device | str | int] = (),
    warmup: int = 5,
    repeats: int = 20,
    rounds: int = 3,
) -> dict:
    """Time completed CUDA steps with host overhead, alternating order each round.

    Report memory on device (default: current GPU at entry). For multi-GPU steps,
    list all other participating devices in extra_devices to wait for them too.
    """
    if device is None:
        device = torch.cuda.current_device()

    def synchronize():
        torch.cuda.synchronize(device)
        for other in extra_devices:
            torch.cuda.synchronize(other)

    names = list(steps)
    times: dict[str, list[float]] = {name: [] for name in names}
    peaks = dict.fromkeys(names, 0)
    allocated = dict.fromkeys(names, 0)
    for _ in range(rounds):
        for name in names:
            step = steps[name]
            for _ in range(warmup):
                step()
            synchronize()
            live = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            for _ in range(repeats):
                start = perf_counter()
                step()
                synchronize()
                times[name].append((perf_counter() - start) * 1000)
            peak = torch.cuda.max_memory_allocated(device)
            peaks[name] = max(peaks[name], peak - live)
            allocated[name] = max(allocated[name], peak)
        names.reverse()
    return {
        "warmup": warmup,
        "repeats": repeats,
        "rounds": rounds,
        "median_ms": {k: median(v) for k, v in times.items()},
        "step_ms": times,
        "peak_extra_bytes": peaks,
        "peak_allocated_bytes": allocated,
    }
