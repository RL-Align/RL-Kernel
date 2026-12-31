# SPDX-License-Identifier: Apache-2.0
"""INK-56: the environment contract that turns the Inkling 2 strict worker on.

Both arms of the paired run launch the same Miles ``scripts/run_inkling2_mini.py``
with the same arguments (same ``recipe_sha256``); only the environment differs.
The trainer (Miles TorchTitan) and the rollout (SGLang) bindings read the same
variables:

``RL_KERNEL_INKLING2_STRICT``
    ``1`` turns the strict worker on in every process that sees it; unset or
    ``0`` is the native arm. Any other value is an error.
``RL_KERNEL_INKLING2_READBACK_DIR``
    Directory for per-forward provenance lines (``<side>-...jsonl``, fields
    ``t``, ``side``, ``logical_visits``, ``complete``, ``fallback_free``,
    ``fallbacks``); ``miles_run_report --readback`` reads them per step.
``RL_KERNEL_INKLING2_ARITH``
    The strict arithmetic contract, ``v1``, ``v2`` (default since the v2
    Miles 8-GPU, M1 and SGLang S2 gates passed bit for bit) or ``v3``. It
    selects the GEMM, attention and MoE backends together
    (:data:`ARITH_BACKENDS`) and the selected-token logprob
    (:data:`ARITH_LOGPROB`), read through :func:`backend_names`, so the trainer
    and the rollout cannot mix contracts. ``v3`` is ``v2`` with the fused
    tensor-core LM head logprob (``lm_head_logprob_tc``: no FP32 logits, the full
    stored ``[201024, H]`` table, softcap 30). Launchers set it explicitly so
    ``run.json`` and the runtime_env carry it.
``RL_KERNEL_INKLING2_GEMM_BACKEND`` / ``..._ATTENTION_BACKEND`` / ``..._MOE_BACKEND``
    Diagnostics only: override one backend of the chosen contract. A run with
    any override is not a gate run; bindings record it as a visit fallback
    (``override:<op>=<name>``), so it is never ``fallback_free``.
``RL_KERNEL_INKLING2_TRAIN_MODE``
    Trainer-only diagnostic override: ``passthrough`` loads the RL-Kernel model
    package but builds the unchanged Miles model (proves the seam is inert).
``RL_KERNEL_INKLING2_SGLANG_MODE``
    Rollout-only override: ``passthrough`` loads the RL-Kernel SGLang package but
    serves the native model, with its routes for Miles' routing replay.
``RL_KERNEL_INKLING2_ROUTE_CHECK``
    With Miles' ``--use-rollout-routing-replay``: ``enforce`` (default) fails the strict
    old-logprob pass on a rollout route the trainer would not take itself, ``record``
    only counts them (``rl_engine.integrations.common.inkling2_routing_replay``).
``RL_KERNEL_INKLING2_DETERMINISTIC`` (``1``), ``..._DETERMINISTIC_PIECES``,
``..._DETERMINISTIC_COLLECTIVE``, ``..._VISIT_ORDER``, ``..._STEP_DIGEST_DIR``,
``..._WEIGHT_SYNC_CHECK`` (``enforce`` / ``record``), ``..._WEIGHT_SYNC_DIR``
    WS2 (deterministic EP/FSDP2 gradients, weight-sync checks), read by
    ``rl_engine.integrations.common.inkling2_ws2`` in the Miles trainer actor.
    ``DETERMINISTIC=1``, ``STEP_DIGEST_DIR`` or ``WEIGHT_SYNC_CHECK`` alone also
    load the RL-Kernel model package; without ``STRICT=1`` it builds the
    unchanged Miles model (passthrough).

``TRITON_PTXAS_BLACKWELL_PATH`` (Triton's own variable)
    On B200 the strict kernels' bits depend on the ptxas that assembles them (ARITH v3:
    Triton's bundled ptxas and CUDA 13.0's differ from the first message-gated visit).
    ``flashinfer.triton`` sets it to the system ptxas (release >= 13) when imported,
    unless it is set, so SGLang uses CUDA's ptxas while a process that never imports
    flashinfer would use Triton's. Every strict process applies that rule up front
    (:func:`pin_ptxas`); an explicit value wins. Readback lines and run manifests
    record the choice (:func:`ptxas_record`). H100 is not affected by this rule;
    ``TRITON_PTXAS_PATH`` is recorded too.

``PYTHONPATH`` must hold the RL-Kernel root and :data:`BOOTSTRAP_DIR`, whose
``sitecustomize`` makes Miles' ``--titan-model-name inkling2`` resolve to the
RL-Kernel package, copies the ``RL_KERNEL_INKLING2_*`` variables into each Miles
Ray job's runtime_env (Miles forwards ``PYTHONPATH`` itself), and, when the
checkout has the strict SGLang package, sets SGLang's
``SGLANG_EXTERNAL_MODEL_PACKAGE`` to it.
"""

import os
from pathlib import Path

PREFIX = "RL_KERNEL_INKLING2_"
STRICT = PREFIX + "STRICT"
TRAIN_MODE = PREFIX + "TRAIN_MODE"
READBACK_DIR = PREFIX + "READBACK_DIR"
ARITH = PREFIX + "ARITH"
GEMM_BACKEND = PREFIX + "GEMM_BACKEND"
ATTENTION_BACKEND = PREFIX + "ATTENTION_BACKEND"
MOE_BACKEND = PREFIX + "MOE_BACKEND"
DEFAULT_ARITH = "v2"
# The backend names each contract binds; every backend registers under these names
# (rl_engine.models.inkling2.strict: register_gemm_backend / register_attention_backend /
# register_moe_backend). v1: the validated FP32-FFMA det tile and the PyTorch references.
# v2: tensor-core GEMM (moe-kernels fast_gemm_fp32, registered as "tc"), Triton attention,
# Triton MoE.
ARITH_BACKENDS: dict[str, dict[str, str]] = {
    "v1": {"gemm": "det", "attention": "reference", "moe": "reference"},
    "v2": {"gemm": "tc", "attention": "triton", "moe": "triton"},
    "v3": {"gemm": "tc", "attention": "triton", "moe": "triton"},
}
# The selected-token logprob of each contract. "unembed": FP32 logits of the valid
# vocabulary through the contract's GEMM, softcap, INK-32 selected_logprob.
# "lm_head_tc": rl_engine.models.inkling2.lm_head_logprob.lm_head_logprob_tc over the full
# stored unembedding table (fused GEMM + softcap + logprob over 64 fixed vocabulary tiles).
ARITH_LOGPROB: dict[str, str] = {"v1": "unembed", "v2": "unembed", "v3": "lm_head_tc"}
_OVERRIDES = {"gemm": GEMM_BACKEND, "attention": ATTENTION_BACKEND, "moe": MOE_BACKEND}
TRAIN_MODES = ("passthrough", "strict")
PTXAS_BLACKWELL = "TRITON_PTXAS_BLACKWELL_PATH"
PTXAS_VARS = ("TRITON_PTXAS_PATH", PTXAS_BLACKWELL)
DETERMINISTIC = PREFIX + "DETERMINISTIC"
STEP_DIGEST_DIR = PREFIX + "STEP_DIGEST_DIR"
WEIGHT_SYNC_CHECK = PREFIX + "WEIGHT_SYNC_CHECK"

RL_KERNEL_ROOT = Path(__file__).resolve().parents[3]
BOOTSTRAP_DIR = RL_KERNEL_ROOT / "rl_engine/integrations/orchestrators/miles/titan_bootstrap"


def strict_enabled(env=None) -> bool:
    value = (os.environ if env is None else env).get(STRICT, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{STRICT}={value!r}; expected 0 or 1")
    return value == "1"


def train_mode(env=None) -> str:
    env = os.environ if env is None else env
    mode = env.get(TRAIN_MODE) or ("strict" if strict_enabled(env) else "passthrough")
    if mode not in TRAIN_MODES:
        raise ValueError(f"{TRAIN_MODE}={mode!r}; expected one of {TRAIN_MODES}")
    return mode


def arith(env=None) -> str:
    value = (os.environ if env is None else env).get(ARITH) or DEFAULT_ARITH
    if value not in ARITH_BACKENDS:
        raise ValueError(f"{ARITH}={value!r}; expected one of {tuple(ARITH_BACKENDS)}")
    return value


def backend_names(env=None) -> dict:
    """``{"arith", "gemm", "attention", "moe", "logprob", "overrides"}`` for this process.

    ``overrides`` lists ``"<op>=<name>"`` for each diagnostic per-op variable that
    changes the contract's choice; a gate run has none.
    """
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


def strict_launch_env(
    *, readback_dir=None, base_pythonpath: str | None = None, arith_version: str | None = None
) -> dict[str, str]:
    """The variables a strict-arm launch adds to the native environment."""
    paths = [str(BOOTSTRAP_DIR), str(RL_KERNEL_ROOT)]
    if base_pythonpath:
        paths.append(base_pythonpath)
    version = arith({ARITH: arith_version} if arith_version else {})
    env = {STRICT: "1", ARITH: version, "PYTHONPATH": os.pathsep.join(paths)}
    if readback_dir is not None:
        env[READBACK_DIR] = str(readback_dir)
    return env


def recorded(env=None) -> dict[str, str]:
    """The ``RL_KERNEL_INKLING2_*`` and ``TRITON_PTXAS_*`` variables of ``env``, for a manifest."""
    env = os.environ if env is None else env
    return {k: env[k] for k in sorted(env) if k.startswith(PREFIX) or k in PTXAS_VARS}


def _ptxas_release(path: str) -> str | None:
    import re
    import subprocess

    try:
        out = subprocess.check_output([path, "--version"], stderr=subprocess.STDOUT).decode()
    except (OSError, subprocess.CalledProcessError):
        return None
    m = re.search(r"release (\d+\.\d+)", out)
    return m.group(1) if m else None


def pin_ptxas(env=None) -> str | None:
    """Fix the ptxas Triton uses for Blackwell before any strict kernel compiles.

    ``flashinfer.triton``'s rule, applied up front so the choice does not depend on what a
    process imports: an explicit ``TRITON_PTXAS_BLACKWELL_PATH`` wins; else, when the
    ``ptxas`` on ``PATH`` is release 13 or newer, set the variable to it; else leave it
    unset (Triton's bundled ptxas). Returns the pinned path or ``None``.
    """
    import shutil

    env = os.environ if env is None else env
    if env.get(PTXAS_BLACKWELL):
        return env[PTXAS_BLACKWELL]
    ptxas = shutil.which("ptxas", path=env.get("PATH"))
    release = _ptxas_release(ptxas) if ptxas else None
    if ptxas and release and int(release.split(".")[0]) >= 13:
        env[PTXAS_BLACKWELL] = ptxas
        return ptxas
    return None


def ptxas_record(env=None) -> dict:
    """``{var: {"path", "release"} or None}`` for ``TRITON_PTXAS_*``, for readback lines."""
    env = os.environ if env is None else env
    out: dict = {}
    for var in PTXAS_VARS:
        path = env.get(var)
        out[var] = {"path": path, "release": _ptxas_release(path)} if path else None
    return out
