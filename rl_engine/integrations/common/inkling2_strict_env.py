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
``RL_KERNEL_INKLING2_ATTENTION_BACKEND`` / ``RL_KERNEL_INKLING2_MOE_BACKEND``
    Registered strict backend names (default ``reference``).
``RL_KERNEL_INKLING2_TRAIN_MODE``
    Trainer-only diagnostic override: ``passthrough`` loads the RL-Kernel model
    package but builds the unchanged Miles model (proves the seam is inert).
``RL_KERNEL_INKLING2_DETERMINISTIC`` (``1``), ``..._DETERMINISTIC_PIECES``,
``..._DETERMINISTIC_COLLECTIVE``, ``..._VISIT_ORDER``, ``..._STEP_DIGEST_DIR``,
``..._WEIGHT_SYNC_CHECK`` (``enforce`` / ``record``), ``..._WEIGHT_SYNC_DIR``
    WS2 (deterministic EP/FSDP2 gradients, weight-sync checks), read by
    ``rl_engine.integrations.common.inkling2_ws2`` in the Miles trainer actor.
    ``DETERMINISTIC=1``, ``STEP_DIGEST_DIR`` or ``WEIGHT_SYNC_CHECK`` alone also
    load the RL-Kernel model package; without ``STRICT=1`` it builds the
    unchanged Miles model (passthrough).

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
ATTENTION_BACKEND = PREFIX + "ATTENTION_BACKEND"
MOE_BACKEND = PREFIX + "MOE_BACKEND"
TRAIN_MODES = ("passthrough", "strict")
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


def strict_launch_env(*, readback_dir=None, base_pythonpath: str | None = None) -> dict[str, str]:
    """The variables a strict-arm launch adds to the native environment."""
    paths = [str(BOOTSTRAP_DIR), str(RL_KERNEL_ROOT)]
    if base_pythonpath:
        paths.append(base_pythonpath)
    env = {STRICT: "1", "PYTHONPATH": os.pathsep.join(paths)}
    if readback_dir is not None:
        env[READBACK_DIR] = str(readback_dir)
    return env


def recorded(env=None) -> dict[str, str]:
    """The ``RL_KERNEL_INKLING2_*`` variables of ``env``, for a run manifest."""
    env = os.environ if env is None else env
    return {k: env[k] for k in sorted(env) if k.startswith(PREFIX)}
