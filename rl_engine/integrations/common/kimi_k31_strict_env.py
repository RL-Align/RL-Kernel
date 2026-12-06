# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Environment contract of the Kimi-K3.1 strict bindings (RFC #924 items 39 / 40).

Every ``RL_KERNEL_KIMI_K31_*`` name the trainer binding (item 39, Miles Megatron) and
the rollout binding (item 40, SGLang) read lives here, so both sides parse the same
values and a rename is one edit.

Shared (trainer and rollout):

``RL_KERNEL_KIMI_K31_STRICT``
    ``1`` = strict, unset / ``0`` = native; anything else is an error.
``RL_KERNEL_KIMI_K31_READBACK_DIR``
    one JSON line per forward and rank: requested vs actual implementation IDs,
    per-seam dispatch counts, plugin versions (see ``provenance``).
``RL_KERNEL_KIMI_K31_IMPL``
    the strict implementation family for operators that ship two profiles
    (``cuda`` default, ``triton``); train and rollout must use the same one.

SGLang only:

``RL_KERNEL_KIMI_K31_SGLANG_MODE``
    ``passthrough``: load the package, serve the native model unchanged;
    ``strict``: bind the strict seams;
    ``noop_control``: negative control -- install the same seam wrappers, keep
    calling SGLang's native op and report strict dispatch anyway, exactly what a
    monkeypatch that never reaches the kernel would look like. The capture
    recompute must reject it. Unset: follows ``..._STRICT``.
``RL_KERNEL_KIMI_K31_SGLANG_SEAMS``
    comma list restricting the bound seams (diagnostics; a restricted run is not a
    gate run and its readback lists the missing seams).
``RL_KERNEL_KIMI_K31_SGLANG_CAPTURE_DIR`` / ``..._CAPTURE_LIMIT``
    save each seam call's input and output (first ``LIMIT`` calls per seam and
    forward kind, default 8) for the independent offline recompute.

SGLang itself loads the package through ``SGLANG_EXTERNAL_MODEL_PACKAGE``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, MutableMapping

PREFIX = "RL_KERNEL_KIMI_K31_"
STRICT = PREFIX + "STRICT"
READBACK_DIR = PREFIX + "READBACK_DIR"
IMPL = PREFIX + "IMPL"
SGLANG_MODE = PREFIX + "SGLANG_MODE"
SGLANG_SEAMS = PREFIX + "SGLANG_SEAMS"
SGLANG_CAPTURE_DIR = PREFIX + "SGLANG_CAPTURE_DIR"
SGLANG_CAPTURE_LIMIT = PREFIX + "SGLANG_CAPTURE_LIMIT"

SGLANG_PACKAGE = "rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict"
SGLANG_MODES = ("passthrough", "strict", "noop_control")
IMPLS = ("cuda", "triton")
DEFAULT_CAPTURE_LIMIT = 8

Env = Mapping[str, str]


def _env(env: Env | None) -> Env:
    return os.environ if env is None else env


def strict_enabled(env: Env | None = None) -> bool:
    value = _env(env).get(STRICT, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{STRICT}={value!r}; expected 0 or 1")
    return value == "1"


def sglang_mode(env: Env | None = None) -> str:
    env = _env(env)
    mode = env.get(SGLANG_MODE) or ("strict" if strict_enabled(env) else "passthrough")
    if mode not in SGLANG_MODES:
        raise ValueError(f"{SGLANG_MODE}={mode!r}; expected one of {SGLANG_MODES}")
    return mode


def impl(env: Env | None = None) -> str:
    value = _env(env).get(IMPL) or "cuda"
    if value not in IMPLS:
        raise ValueError(f"{IMPL}={value!r}; expected one of {IMPLS}")
    return value


def selected_seams(available: tuple[str, ...], env: Env | None = None) -> tuple[str, ...]:
    """The seams to bind: all of ``available`` unless ``..._SGLANG_SEAMS`` restricts them."""
    raw = _env(env).get(SGLANG_SEAMS)
    if not raw:
        return available
    names = tuple(s.strip() for s in raw.split(",") if s.strip())
    unknown = sorted(set(names) - set(available))
    if unknown:
        raise ValueError(f"{SGLANG_SEAMS}: unknown seams {unknown}; known {list(available)}")
    return tuple(s for s in available if s in names)


def capture_limit(env: Env | None = None) -> int:
    raw = _env(env).get(SGLANG_CAPTURE_LIMIT)
    if raw is None or raw == "":
        return DEFAULT_CAPTURE_LIMIT
    value = int(raw)
    if value < 0:
        raise ValueError(f"{SGLANG_CAPTURE_LIMIT} must be >= 0, got {value}")
    return value


def server_env(mode: str, base: MutableMapping[str, str] | None = None) -> dict[str, str]:
    """Environment for an SGLang server in ``mode`` (``native`` adds nothing)."""
    env = dict(os.environ if base is None else base)
    if mode == "native":
        return env
    if mode not in SGLANG_MODES:
        raise ValueError(f"unknown mode {mode!r}")
    env["SGLANG_EXTERNAL_MODEL_PACKAGE"] = SGLANG_PACKAGE
    env[STRICT] = "0" if mode == "passthrough" else "1"
    env[SGLANG_MODE] = mode
    return env


__all__ = [
    "DEFAULT_CAPTURE_LIMIT",
    "IMPL",
    "IMPLS",
    "PREFIX",
    "READBACK_DIR",
    "SGLANG_CAPTURE_DIR",
    "SGLANG_CAPTURE_LIMIT",
    "SGLANG_MODE",
    "SGLANG_MODES",
    "SGLANG_PACKAGE",
    "SGLANG_SEAMS",
    "STRICT",
    "capture_limit",
    "impl",
    "selected_seams",
    "server_env",
    "sglang_mode",
    "strict_enabled",
]
