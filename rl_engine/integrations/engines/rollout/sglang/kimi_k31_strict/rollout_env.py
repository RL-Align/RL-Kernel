# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Rollout side of the Kimi-K3.1 strict environment contract (RFC #924 item 40).

The shared names (``STRICT``, ``MODE``, ``ARITH``, ``<OP>_BACKEND``, ``READBACK_DIR``)
and their parsing live in :mod:`rl_engine.integrations.common.kimi_k31_strict_env`,
which the trainer binding (item 39) reads too; this module only adds the SGLang-side
diagnostics, under the same prefix:

``RL_KERNEL_KIMI_K31_SGLANG_MODE``
    ``strict`` (default under ``MODE=strict``): bind the strict seams;
    ``passthrough`` (default otherwise): load the package, serve the native model;
    ``noop_control``: negative control, needs ``MODE=strict``. It installs the same
    seam wrappers, keeps calling SGLang's native op and reports strict dispatch
    anyway: what a monkeypatch that never reaches the kernel looks like. The
    capture recompute must reject it.
``RL_KERNEL_KIMI_K31_SGLANG_CAPTURE_DIR`` / ``..._SGLANG_CAPTURE_LIMIT``
    save each seam call's input and output (first ``LIMIT`` calls per seam and forward
    kind, default 8) for the independent offline recompute.

Torch-free, like the shared module.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, MutableMapping

from rl_engine.integrations.common import kimi_k31_strict_env as contract

SGLANG_MODE = contract.PREFIX + "SGLANG_MODE"
SGLANG_CAPTURE_DIR = contract.PREFIX + "SGLANG_CAPTURE_DIR"
SGLANG_CAPTURE_LIMIT = contract.PREFIX + "SGLANG_CAPTURE_LIMIT"

SGLANG_PACKAGE = "rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict"
SGLANG_MODES = ("passthrough", "strict", "noop_control")
DEFAULT_CAPTURE_LIMIT = 8

#: Contract operator groups the SGLang seams implement (one seam per group, same name);
#: SGLang call sites outside the contract are listed in ``seams.PENDING_SEAMS``.
SEAM_OF_GROUP = {
    "situ_glu": "situ_glu",
    "attn_res": "attn_res",
    "kda": "kda",
    "dsa_topk": "dsa_topk",
    "rmsnorm": "rmsnorm",
    "logp": "logp",
    "kda_conv": "kda_conv",
    "kda_norm": "kda_norm",
    "gemm": "gemm",
    "tp_reduce": "tp_reduce",
    "mla": "mla",
    "moe": "moe",
    "lm_head": "lm_head",
}
#: Bound in strict mode but outside the contract's operator groups (no trainer
#: counterpart under ``ARITH=v1``): one CUDA implementation, no override.
EXTRA_SEAMS = ("router_top16",)

Env = Mapping[str, str]


def _env(env: Env | None) -> Env:
    return os.environ if env is None else env


def sglang_mode(env: Env | None = None) -> str:
    env = _env(env)
    shared = contract.mode(env)  # validates STRICT / MODE
    value = env.get(SGLANG_MODE) or ("strict" if shared == "strict" else "passthrough")
    if value not in SGLANG_MODES:
        raise ValueError(f"{SGLANG_MODE}={value!r}; expected one of {SGLANG_MODES}")
    if value != "passthrough" and shared != "strict":
        raise ValueError(f"{SGLANG_MODE}={value} needs {contract.STRICT}=1")
    return value


def bound_seams(backends: Mapping[str, object]) -> dict[str, str]:
    """``{seam: backend}`` to install for ``contract.backend_names()``.

    A contract group whose backend is ``native`` (a diagnostic override) is left
    unbound; the router has no override and is always bound. A group that asks for a
    strict backend and has no seam here is refused: running it native would give the
    rollout other bits than the trainer.
    """
    missing = [g for g, b in backends.items() if g in contract.OP_GROUPS
               and b != "native" and g not in SEAM_OF_GROUP]  # fmt: skip
    if missing:
        raise ValueError(
            f"{contract.ARITH}={backends.get('arith')}: no SGLang seam for the groups {missing}"
        )
    seams = {
        seam: str(backends[group])
        for group, seam in SEAM_OF_GROUP.items()
        if backends[group] != "native"
    }
    for seam in EXTRA_SEAMS:
        seams[seam] = "cuda"
    return seams


def capture_limit(env: Env | None = None) -> int:
    raw = _env(env).get(SGLANG_CAPTURE_LIMIT)
    if raw is None or raw == "":
        return DEFAULT_CAPTURE_LIMIT
    value = int(raw)
    if value < 0:
        raise ValueError(f"{SGLANG_CAPTURE_LIMIT} must be >= 0, got {value}")
    return value


def server_env(mode: str, base: MutableMapping[str, str] | None = None) -> dict[str, str]:
    """Environment of an SGLang server in ``mode`` (``native`` adds nothing)."""
    env = dict(os.environ if base is None else base)
    if mode == "native":
        return env
    if mode not in SGLANG_MODES:
        raise ValueError(f"unknown mode {mode!r}")
    env["SGLANG_EXTERNAL_MODEL_PACKAGE"] = SGLANG_PACKAGE
    if mode == "passthrough":
        env[contract.STRICT] = "0"
        env[contract.MODE] = "off"
    else:
        env[contract.STRICT] = "1"
        env[contract.MODE] = "strict"
    env[SGLANG_MODE] = mode
    return env


__all__ = [
    "DEFAULT_CAPTURE_LIMIT",
    "EXTRA_SEAMS",
    "SEAM_OF_GROUP",
    "SGLANG_CAPTURE_DIR",
    "SGLANG_CAPTURE_LIMIT",
    "SGLANG_MODE",
    "SGLANG_MODES",
    "SGLANG_PACKAGE",
    "bound_seams",
    "capture_limit",
    "server_env",
    "sglang_mode",
]
