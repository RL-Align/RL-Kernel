# SPDX-License-Identifier: Apache-2.0
"""Environment of the SGLang side of the INK-56 strict worker.

Shared with the trainer binding (``rl_engine.integrations.common.inkling2_strict_env``
on the Miles-binding branch; same names, same values):

``RL_KERNEL_INKLING2_STRICT``
    ``1`` = strict, unset / ``0`` = native; anything else is an error.
``RL_KERNEL_INKLING2_READBACK_DIR``
    one JSON line per forward in ``<dir>/sglang-gpu<device>-<pid>.jsonl``
    (``t``, ``side``, ``arith``, ``backends``, ``kernels``, ``ptxas``, ``logical_visits``,
    ``complete``, ``fallback_free``, ``fallbacks``, ``rows``, ``graph_replay``), read per step
    by ``miles_run_report --readback``.
``RL_KERNEL_INKLING2_ARITH``
    the strict arithmetic contract, ``v1``, ``v2`` (default) or ``v3``; it selects the
    GEMM, attention and MoE backends together (:data:`ARITH_BACKENDS`), so the
    trainer and SGLang cannot mix contracts.
``RL_KERNEL_INKLING2_GEMM_BACKEND`` / ``..._ATTENTION_BACKEND`` / ``..._MOE_BACKEND``
    diagnostic per-op overrides; a run with any of them is not a gate run, and
    its readback lines list them as fallbacks.

SGLang only (diagnostics):

``RL_KERNEL_INKLING2_SGLANG_MODE``
    ``passthrough`` loads this package but serves the native SGLang model;
    ``strict`` forces strict. Unset: follows ``RL_KERNEL_INKLING2_STRICT``.
``RL_KERNEL_INKLING2_SGLANG_VERIFY_WEIGHTS``
    checkpoint dir: after the first load every weight view is compared bitwise.
``RL_KERNEL_INKLING2_SGLANG_ROUTES_DIR``
    one file per eager forward with each request's ``[rows, 48, 8]`` routes.
``RL_KERNEL_INKLING2_SGLANG_DECODE_GRAPH``
    ``1``: keep SGLang's decode CUDA graphs (ARITH v2 or v3; prefill stays eager).
``RL_KERNEL_INKLING2_SGLANG_CHECK_RANKS``
    ``1`` with ``--tp-size`` > 1: after every sampled step compare the token ids and the
    returned logprobs across the ranks, bitwise (synchronizes the host).

SGLang loads this package through its own ``SGLANG_EXTERNAL_MODEL_PACKAGE``
(value :data:`PACKAGE`).
"""

import os

PREFIX = "RL_KERNEL_INKLING2_"
STRICT = PREFIX + "STRICT"
READBACK_DIR = PREFIX + "READBACK_DIR"
ARITH = PREFIX + "ARITH"
GEMM_BACKEND = PREFIX + "GEMM_BACKEND"
ATTENTION_BACKEND = PREFIX + "ATTENTION_BACKEND"
MOE_BACKEND = PREFIX + "MOE_BACKEND"
SGLANG_MODE = PREFIX + "SGLANG_MODE"
VERIFY_WEIGHTS = PREFIX + "SGLANG_VERIFY_WEIGHTS"
ROUTES_DIR = PREFIX + "SGLANG_ROUTES_DIR"
DECODE_GRAPH = PREFIX + "SGLANG_DECODE_GRAPH"
CHECK_RANKS = PREFIX + "SGLANG_CHECK_RANKS"
CAPTURE_DIR = PREFIX + "SGLANG_CAPTURE_DIR"  # diagnostics: per-visit residuals of eager forwards
PACKAGE = "rl_engine.integrations.engines.rollout.sglang.inkling2_strict"
MODES = ("passthrough", "strict")
DEFAULT_ARITH = "v2"
# same table as rl_engine.integrations.common.inkling2_strict_env (trainer side); used for
# readback lines only: the strict model selects its own backends from the same variables
ARITH_BACKENDS: dict[str, dict[str, str]] = {
    "v1": {"gemm": "det", "attention": "reference", "moe": "reference"},
    "v2": {"gemm": "tc", "attention": "triton", "moe": "triton"},
    "v3": {"gemm": "tc", "attention": "triton", "moe": "triton"},  # + fused norms and LM head
}
# how the reported selected-token logprob is computed
ARITH_LOGPROB: dict[str, str] = {"v1": "unembed", "v2": "unembed", "v3": "lm_head_tc"}
_OVERRIDES = {"gemm": GEMM_BACKEND, "attention": ATTENTION_BACKEND, "moe": MOE_BACKEND}


def strict_enabled(env=None) -> bool:
    value = (os.environ if env is None else env).get(STRICT, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{STRICT}={value!r}; expected 0 or 1")
    return value == "1"


def selected_mode(env=None) -> str:
    env = os.environ if env is None else env
    mode = env.get(SGLANG_MODE) or ("strict" if strict_enabled(env) else "passthrough")
    if mode not in MODES:
        raise ValueError(f"{SGLANG_MODE}={mode!r}; expected one of {MODES}")
    return mode


def arith(env=None) -> str:
    value = (os.environ if env is None else env).get(ARITH) or DEFAULT_ARITH
    if value not in ARITH_BACKENDS:
        raise ValueError(f"{ARITH}={value!r}; expected one of {tuple(ARITH_BACKENDS)}")
    return value


def backend_names(env=None) -> dict:
    """``{"arith", "gemm", "attention", "moe", "logprob", "overrides"}`` for this process."""
    env = os.environ if env is None else env
    version = arith(env)
    names = dict(ARITH_BACKENDS[version])
    overrides = []
    for op, var in _OVERRIDES.items():
        value = env.get(var)
        if value and value != names[op]:
            names[op] = value
            overrides.append(f"{op}={value}")
    return {"arith": version, **names, "logprob": ARITH_LOGPROB[version], "overrides": overrides}


def pin_arith(env=None) -> str:
    """Write the contract's version into the environment when it is unset, so the strict
    model (which reads ``RL_KERNEL_INKLING2_ARITH`` with its own default) runs the same
    version this process reports."""
    env = os.environ if env is None else env
    version = arith(env)
    env.setdefault(ARITH, version)
    return version


def decode_graph(env=None) -> bool:
    env = os.environ if env is None else env
    value = env.get(DECODE_GRAPH, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{DECODE_GRAPH}={value!r}; expected 0 or 1")
    if value == "1":
        names = backend_names(env)
        if names["arith"] == "v1" or names["overrides"]:
            raise ValueError(f"{DECODE_GRAPH}=1 needs {ARITH}=v2 or v3 without per-op overrides")
    return value == "1"


PTXAS_BLACKWELL = "TRITON_PTXAS_BLACKWELL_PATH"


def pin_ptxas(env=None) -> str | None:
    """Fix the ptxas Triton uses for Blackwell before any strict kernel compiles.

    The strict kernels' bits depend on the ptxas that assembles them (B200, ARITH v3:
    Triton's bundled ptxas vs CUDA 13.0's differ from the first message-gated visit).
    ``flashinfer.triton`` sets ``TRITON_PTXAS_BLACKWELL_PATH`` to the system ptxas
    (CUDA >= 13) when it is imported, so a process's choice would depend on its imports.
    Apply the same rule up front, unless the variable is already set, so the engine,
    the trainer and an offline recompute assemble the same code.
    """
    import re
    import shutil
    import subprocess

    env = os.environ if env is None else env
    if env.get(PTXAS_BLACKWELL):
        return env[PTXAS_BLACKWELL]
    ptxas = shutil.which("ptxas")
    if not ptxas:
        return None
    try:
        out = subprocess.check_output([ptxas, "--version"], stderr=subprocess.STDOUT).decode()
    except (OSError, subprocess.CalledProcessError):
        return None
    m = re.search(r"release (\d+)\.", out)
    if m and int(m.group(1)) >= 13:
        env[PTXAS_BLACKWELL] = ptxas
        return ptxas
    return None


PTXAS_VARS = ("TRITON_PTXAS_PATH", PTXAS_BLACKWELL)
_RELEASES: dict[str, str | None] = {}


def _ptxas_release(path: str) -> str | None:
    """``"13.0"``-style release of a ptxas binary (cached: readback lines are per forward)."""
    if path not in _RELEASES:
        import re
        import subprocess

        try:
            out = subprocess.check_output([path, "--version"], stderr=subprocess.STDOUT).decode()
        except (OSError, subprocess.CalledProcessError):
            out = ""
        m = re.search(r"release (\d+\.\d+)", out)
        _RELEASES[path] = m.group(1) if m else None
    return _RELEASES[path]


def ptxas_record(env=None) -> dict:
    """``{var: {"path", "release"} or None}`` for ``TRITON_PTXAS_*``, as the trainer records."""
    env = os.environ if env is None else env
    return {
        var: {"path": env[var], "release": _ptxas_release(env[var])} if env.get(var) else None
        for var in PTXAS_VARS
    }
