# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Loader for the CUDA strict DSA sparse attention forward (``k31_dsa_sparse_fwd.cu``).

``rl_engine._C`` is used when it exports ``k31_dsa_sparse_fwd``. A source tree without a built
extension falls back to a JIT build of that single ``.cu`` file, unless
``RL_KERNEL_REQUIRE_EXT=1`` (the GPU CI switch) forbids it. A failed JIT build stays failed
for the process. ROCm has no build of this source.
"""

from __future__ import annotations

import os
import pathlib
import threading
from typing import Any

import torch

from rl_engine.backends.extension import _C, _EXT_AVAILABLE

__all__ = ["CUDA_SPARSE_ATTN_PROFILE", "backend", "backend_name"]

#: Numeric profile implemented by the CUDA source (same bits as the PyTorch golden on CUDA).
CUDA_SPARSE_ATTN_PROFILE = "k31-sparse-attn-tree-fp32-v2"

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
_CU_SOURCE = _REPO_ROOT / "csrc" / "cuda" / "attention" / "k31_dsa_sparse_fwd.cu"
_AOT_SYMBOLS = ("k31_dsa_sparse_fwd", "k31_dsa_sparse_fwd_workspace_bytes")

_lock = threading.Lock()
_impl: Any = None
_impl_error: BaseException | None = None


def _aot_available() -> bool:
    return _EXT_AVAILABLE and _C is not None and all(hasattr(_C, s) for s in _AOT_SYMBOLS)


def _jit_load() -> Any:
    require_ext = os.environ.get("RL_KERNEL_REQUIRE_EXT", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if require_ext:
        raise RuntimeError(
            "CUDA DSA sparse attention requires the compiled rl_engine._C extension; the JIT "
            "fallback is disabled because RL_KERNEL_REQUIRE_EXT=1."
        )
    if torch.version.hip is not None:
        raise RuntimeError(f"{CUDA_SPARSE_ATTN_PROFILE} has no ROCm build")
    if not _CU_SOURCE.exists():
        raise RuntimeError(f"CUDA DSA sparse attention source not found at {_CU_SOURCE}")
    from torch.utils.cpp_extension import load

    return load(
        name="rl_engine_k31_dsa_sparse_fwd",
        sources=[str(_CU_SOURCE)],
        extra_cuda_cflags=["-O3", "-DRL_KERNEL_K31_DSA_FWD_STANDALONE"],
        verbose=False,
    )


def backend() -> Any:
    """The module exporting ``k31_dsa_sparse_fwd``: ``rl_engine._C`` (AOT) or the JIT build."""
    global _impl, _impl_error
    if _impl is not None:
        return _impl
    with _lock:
        if _impl is not None:
            return _impl
        if _impl_error is not None:
            raise RuntimeError(
                "CUDA DSA sparse attention JIT build failed earlier in this process"
            ) from _impl_error
        try:
            _impl = _C if _aot_available() else _jit_load()
        except BaseException as exc:
            _impl_error = exc
            raise
        return _impl


def backend_name() -> str:
    """``"aot"`` when the symbol comes from ``rl_engine._C``, else ``"jit"``."""
    return "aot" if _aot_available() else "jit"
