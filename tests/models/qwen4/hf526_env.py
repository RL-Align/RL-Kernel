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

_TF_ROOTS = ("transformers", "huggingface_hub", "tokenizers")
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
        "module_names": set(sys.modules.keys()),
        "modules": {
            name: mod
            for name, mod in sys.modules.items()
            if any(name == root or name.startswith(root + ".") for root in _TF_ROOTS)
        },
    }


def restore_interpreter() -> None:
    """Restore ``sys.path`` and drop modules imported after the switch snapshot.

    Reinstalls the snapshotted ``transformers`` / ``huggingface_hub`` /
    ``tokenizers`` graphs. Any other ``sys.modules`` entries that appeared only
    while the 5.26 venv was active are removed so later tests reload from the
    ambient environment.
    """
    global _backup
    if _backup is None:
        return
    sys.path[:] = list(_backup["path"])  # type: ignore[arg-type]
    kept_names: set[str] = _backup["module_names"]  # type: ignore[assignment]
    for name in list(sys.modules):
        if name not in kept_names:
            del sys.modules[name]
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


def ensure_transformers_526() -> None:
    """Prefer the local 5.26 venv when the process still has an older install."""
    global _backup
    try:
        import transformers
    except ImportError:
        transformers = None  # type: ignore[assignment]

    if transformers is not None:
        major_minor = tuple(int(x) for x in transformers.__version__.split(".")[:2])
        if major_minor >= (5, 26):
            # Missing symbol / broken 5.26 install must fail hard, not fall through.
            from transformers import Qwen4MoeVisionModel  # noqa: F401

            return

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

        if tuple(int(x) for x in transformers.__version__.split(".")[:2]) < (5, 26):
            skip_msg = f"need transformers>=5.26, got {transformers.__version__}"
        else:
            from transformers import Qwen4MoeVisionModel  # noqa: F401
    except Exception:
        restore_interpreter()
        raise

    if skip_msg is not None:
        restore_interpreter()
        pytest.skip(skip_msg)
