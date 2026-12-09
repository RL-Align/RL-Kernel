# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Per-rank provenance of the strict SGLang binding: plugin and library versions.

A strict claim needs to show *which* code served the request, so every readback
line carries:

* ``plugin``: the ``SGLANG_EXTERNAL_MODEL_PACKAGE`` value, the class SGLang actually
  instantiated (module + qualname), the native class it overrides, and the mode;
* ``versions``: torch / CUDA / Triton / SGLang / Miles versions and, where the
  package sits in a git checkout, its commit; RL-Kernel's commit and dirty flag;
* ``extension``: the ``rl_engine._C`` file that was loaded and its SHA-256 (the
  editable install can point at another worktree's build);
* ``device``: index, name, compute capability.

Version probes run once per process (``versions()`` is cached).
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import importlib.metadata
import os
import subprocess
from typing import Any

import torch


def _git(path: str) -> dict[str, Any] | None:
    """``{"commit", "dirty"}`` of the git checkout containing ``path`` (None if none)."""
    directory = path if os.path.isdir(path) else os.path.dirname(path)
    try:
        commit = subprocess.check_output(
            ["git", "-C", directory, "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, timeout=20
        ).decode()
        status = subprocess.check_output(
            ["git", "-C", directory, "status", "--porcelain", "--untracked-files=no"],
            stderr=subprocess.DEVNULL,
            timeout=60,
        ).decode()
    except (OSError, subprocess.SubprocessError):
        return None
    return {"commit": commit.strip(), "dirty": bool(status.strip())}


def _dist_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _module_record(module: str, dists: tuple[str, ...]) -> dict[str, Any] | None:
    try:
        mod = importlib.import_module(module)
    except Exception:  # not installed in this process
        return None
    path = os.path.dirname(os.path.abspath(getattr(mod, "__file__", "") or ""))
    version = getattr(mod, "__version__", None)
    for dist in dists:
        version = version or _dist_version(dist)
    return {"version": version, "path": path, "git": _git(path)}


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@functools.lru_cache(maxsize=1)
def extension() -> dict[str, Any]:
    """The loaded ``rl_engine._C``: real path and SHA-256 (None when it does not load)."""
    try:
        from rl_engine import _C
    except Exception as exc:  # the strict seams then refuse to bind
        return {"loaded": False, "error": repr(exc)}
    path = os.path.realpath(_C.__file__)
    return {"loaded": True, "path": path, "sha256": _sha256(path)}


@functools.lru_cache(maxsize=1)
def versions() -> dict[str, Any]:
    import rl_engine

    record: dict[str, Any] = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": _dist_version("triton"),
        "sglang": _module_record("sglang", ("sglang",)),
        "sglang_kernel": _dist_version("sglang-kernel") or _dist_version("sgl-kernel"),
        "miles": _module_record("miles", ("miles",)),
        "rl_kernel": {
            "path": os.path.dirname(os.path.abspath(rl_engine.__file__)),
            "git": _git(os.path.dirname(os.path.abspath(rl_engine.__file__))),
            # set by launchers that serve a frozen copy of a commit (no .git in the copy)
            "source_commit": os.environ.get("RL_KERNEL_SOURCE_COMMIT"),
        },
    }
    return record


def device() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"cuda": False}
    index = torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(index)
    return {
        "index": index,
        "name": torch.cuda.get_device_name(index),
        "capability": f"{major}.{minor}",
        "visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def plugin(model: Any, native_cls: type, mode: str) -> dict[str, Any]:
    cls = type(model)
    return {
        "package_env": os.environ.get("SGLANG_EXTERNAL_MODEL_PACKAGE"),
        "class": f"{cls.__module__}.{cls.__qualname__}",
        "overrides": f"{native_cls.__module__}.{native_cls.__qualname__}",
        "mode": mode,
    }


def rank_record(model: Any, native_cls: type, mode: str) -> dict[str, Any]:
    """Everything above for this process (the per-rank header of a readback line)."""
    record = {
        "pid": os.getpid(),
        "device": device(),
        "plugin": plugin(model, native_cls, mode),
        "versions": versions(),
        "extension": extension(),
    }
    try:  # SGLang's own parallel ranks, when the distributed state is up
        from sglang.srt.distributed.parallel_state import get_tp_group

        group = get_tp_group()
        record["tp"] = {"rank": group.rank_in_group, "size": group.world_size}
    except Exception as exc:
        record["tp"] = {"error": repr(exc)}
    return record


__all__ = ["device", "extension", "plugin", "rank_record", "versions"]
