# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Shared transformers>=5.26 venv switch for Qwen4 vision parity tests.

Mutating ``sys.path`` / ``sys.modules`` is process-scoped. Callers still use the
autouse ``_restore_hf526_after_module`` fixture for per-module teardown; this
module also registers an idempotent ``atexit`` rollback when a switch is taken
so a collection-time failure cannot leave the 5.26 venv sticky for later tests.
Failed switches restore immediately so a half-purged module cache cannot leak.
"""

from __future__ import annotations

import atexit
import sys
from pathlib import Path

import pytest

# Venv-owned import roots only. Do not tear down torch/torchvision — their Meta
# kernel registration is process-global and re-import blows up with
# ``already a kernel registered ... roi_align``.
_TF_ROOTS = ("transformers", "huggingface_hub", "tokenizers", "kernels", "hf_xet")
_VENV_TF = Path(__file__).resolve().parents[3] / ".venv_hf526"
_backup: dict[str, object] | None = None
_atexit_registered = False


def _purge_modules(*roots: str) -> None:
    for name in list(sys.modules):
        if any(name == root or name.startswith(root + ".") for root in roots):
            del sys.modules[name]


def _snapshot() -> dict[str, object]:
    return {
        "path": list(sys.path),
        "modules": {
            name: mod
            for name, mod in sys.modules.items()
            if any(name == root or name.startswith(root + ".") for root in _TF_ROOTS)
        },
    }


def restore_interpreter() -> None:
    """Restore ``sys.path`` and the ``transformers`` stack from the snapshot.

    Only the venv-owned import roots are torn down. Unrelated modules that were
    imported while the 5.26 venv was active (``torch``/``torchvision``, which
    register C++/Meta kernels at import time) must stay cached: deleting them
    makes the next import re-register kernels and blow up with
    ``already a kernel registered ... roi_align``.
    """
    global _backup
    if _backup is None:
        return
    sys.path[:] = list(_backup["path"])  # type: ignore[arg-type]
    # Names present at snapshot may still point at venv objects (TF roots were
    # re-imported after purge). Force the snapshotted graphs back in.
    _purge_modules(*_TF_ROOTS)
    for name, mod in _backup["modules"].items():  # type: ignore[union-attr]
        sys.modules[name] = mod  # type: ignore[assignment]
    _backup = None


def _register_atexit_restore() -> None:
    global _atexit_registered
    if _atexit_registered:
        return
    atexit.register(restore_interpreter)
    _atexit_registered = True


def _major_minor(version: str) -> tuple[int, int] | None:
    """Parse ``major.minor``; return None for editorial/malformed strings."""
    try:
        parts = version.split(".")[:2]
        return int(parts[0]), int(parts[1])
    except (TypeError, ValueError, IndexError):
        return None


def ensure_transformers_526() -> None:
    """Prefer the local 5.26 venv when the process still has an older install."""
    global _backup
    try:
        import transformers
    except ImportError:
        transformers = None  # type: ignore[assignment]

    if transformers is not None:
        major_minor = _major_minor(transformers.__version__)
        if major_minor is not None and major_minor >= (5, 26):
            # Missing symbol / broken 5.26 install must fail hard, not fall through.
            from transformers import Qwen4MoeVisionModel  # noqa: F401

            return
        # Malformed / editorial version strings fall through to the venv attempt.

    py = f"python{sys.version_info.major}.{sys.version_info.minor}"
    site = _VENV_TF / "lib" / py / "site-packages"
    if not site.is_dir():
        pytest.skip(f"transformers>=5.26 venv missing at {_VENV_TF}")

    if _backup is None:
        _backup = _snapshot()
        _register_atexit_restore()

    skip_msg: str | None = None
    try:
        _purge_modules(*_TF_ROOTS)
        sys.path.insert(0, str(site))
        import transformers

        major_minor = _major_minor(transformers.__version__)
        if major_minor is None or major_minor < (5, 26):
            skip_msg = f"need transformers>=5.26, got {transformers.__version__}"
        else:
            from transformers import Qwen4MoeVisionModel  # noqa: F401
    except Exception:
        restore_interpreter()
        raise

    if skip_msg is not None:
        restore_interpreter()
        pytest.skip(skip_msg)
