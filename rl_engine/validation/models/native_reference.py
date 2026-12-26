# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Paired native measurements, independent of a model's sampling algorithm."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable, Mapping
from importlib import import_module
from importlib.metadata import distribution, version
from pathlib import Path
from statistics import median
from time import perf_counter

import torch


def source_revision(name: str) -> str:
    """Read VCS metadata for checkouts, source archives and direct URL installs."""
    root = Path(import_module(name).__file__ or "").resolve().parents[1]
    if (root / ".git").exists():
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()
    if rev := os.getenv(name.upper() + "_REVISION"):
        return rev
    url = distribution(name).read_text("direct_url.json")
    commit = json.loads(url or "{}").get("vcs_info", {}).get("commit_id")
    if not commit:
        raise ValueError(
            f"Missing {name} revision. Set {name.upper()}_REVISION for source archives."
        )
    return commit


def environment(*, packages: tuple[str, ...], sources: tuple[str, ...]) -> dict:
    return {
        "gpu": torch.cuda.get_device_name(),
        "sm": torch.cuda.get_device_capability(),
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip(),
        "cuda": torch.version.cuda,
        "versions": {k: version(k) for k in packages},
        "revisions": {k: source_revision(k) for k in sources},
    }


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
        result[name] = (left.float() - right.float()).abs().max().item()
    return result


def measure_steps(
    steps: Mapping[str, Callable[[], None]], *, warmup: int = 5, repeats: int = 20, rounds: int = 3
) -> dict:
    """Time completed CUDA steps with host overhead, alternating order in each round."""
    names = list(steps)
    times: dict[str, list[float]] = {name: [] for name in names}
    peaks = dict.fromkeys(names, 0)
    allocated = dict.fromkeys(names, 0)
    for _ in range(rounds):
        for name in names:
            step = steps[name]
            for _ in range(warmup):
                step()
            torch.cuda.synchronize()
            live = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            for _ in range(repeats):
                start = perf_counter()
                step()
                torch.cuda.synchronize()
                times[name].append((perf_counter() - start) * 1000)
            peak = torch.cuda.max_memory_allocated()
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
