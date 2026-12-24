# SPDX-License-Identifier: Apache-2.0
"""Environment contract of the strict Muse-Glimmer Miles run (track M, plan 6.4/6.5, item 28).

Ported from [I] origin/test-Inkling ae646522b ``rl_engine/integrations/common/inkling2_strict_env.py``
(names, ``strict_launch_env``/``recorded``) and adapted to Muse: one ``RL_KERNEL_MUSE_*`` prefix,
gen 2 on both sides, fail closed on every unknown switch. Torch-free: the bootstrap and the launcher
import it at interpreter start. The variable names are the cross-track contract
(``~/rlk-muse/miles/CONTRACTS.md``, Track M section).
"""

from __future__ import annotations

import os
from collections.abc import Mapping

PREFIX = "RL_KERNEL_MUSE_"
STRICT = PREFIX + "STRICT"
SGLANG_MODE = PREFIX + "SGLANG_MODE"
SKIP_ADAPTER_SYNC = PREFIX + "SKIP_ADAPTER_SYNC"  # read by L1 lora.install_adapters (NC-A)
GATE_SELFTEST = PREFIX + "GATE_SELFTEST"  # NC-C
GATE_MODE = PREFIX + "GATE_MODE"
GATE_DIR = PREFIX + "GATE_DIR"
READBACK_DIR = PREFIX + "READBACK_DIR"
OVERLAY = PREFIX + "OVERLAY"
GEN2 = PREFIX + "GEN2"
GEN2_OPS = PREFIX + "GEN2_OPS"
ALLOW_UNPINNED = PREFIX + "ALLOW_UNPINNED"  # diagnostic of the S api_check: refused in gated runs
CANONICAL_TP = "RL_KERNEL_STRICT_CANONICAL_TP"
SGLANG_PACKAGE_ENV = "SGLANG_EXTERNAL_MODEL_PACKAGE"
SGLANG_PACKAGE = "rl_engine.integrations.engines.rollout.sglang.models"  # plan 6.2 (track S)
TITAN_MODEL_ROOT = "rl_engine.integrations.engines.train.torchtitan.models"  # plan W7 (track T)
TITAN_MODEL_NAME = "rlk_muse_glimmer"  # plan item 3: a name distinct from torchtitan's muse_glimmer

# Trainer dX without a gen-2 backward: cuBLASLt without split-K (plan item 28)
CUBLAS_ENV = {"CUBLASLT_WORKSPACE_SIZE": "1", "CUBLAS_WORKSPACE_CONFIG": ":16:8"}
# torch 2.15's default "nccl" is nccl2 (torchcomms engine), which binds a device to the trainer's default group
# at creation; Miles' copied init_process_group (distributed_utils.py:113-160, empty rank list) is then built by
# splitting that world-1 group and comes back as NON_GROUP_MEMBER, so the disaggregated broadcast weight sync
# gets a None work handle (broadcast.py:192). SGLang already pins stock NCCL (sglang/srt/utils/common.py:74);
# the trainer side must match it (measured: rung 4 try 2, 12-24 18:33Z).
NCCL_ENV = {"TORCH_DIST_USE_NCCL2": "0"}

SGLANG_MODES = ("strict", "passthrough")
GATE_MODES = ("enforce", "observe")
TP_F_ERROR = "TP>1 not yet qualified (milestone TP-F)"

# Every RL_KERNEL_MUSE_* name this integration knows; any other one in a gated run is refused.
KNOWN = frozenset(
    {
        STRICT,
        SGLANG_MODE,
        SKIP_ADAPTER_SYNC,
        GATE_SELFTEST,
        GATE_MODE,
        GATE_DIR,
        READBACK_DIR,
        OVERLAY,
        GEN2,
        GEN2_OPS,
        ALLOW_UNPINNED,
        # L1 / track S diagnostics that a gated run may carry (values recorded, never defaulted)
        PREFIX + "CHECK_SLOTS",
        PREFIX + "SGLANG_LORA",
    }
)
# Forwarded into Ray's runtime_env besides every RL_KERNEL_* name (hook H3)
FORWARDED_EXACT = (SGLANG_PACKAGE_ENV, CANONICAL_TP, *CUBLAS_ENV, *NCCL_ENV)


class StrictEnvError(RuntimeError):
    """A gated run's environment is missing, unknown or inconsistent."""


def strict_enabled(env: Mapping[str, str] = os.environ) -> bool:
    return env.get(STRICT, "0") == "1"


def require_tp1(world: int, where: str) -> None:
    """Item 23: every Miles-track L2 entry point refuses TP>1 before any weight loads."""
    if type(world) is not int or world < 1:
        raise StrictEnvError(f"{where}: TP world must be a positive int, got {world!r}")
    if world != 1:
        raise RuntimeError(f"{where}: {TP_F_ERROR}")


def sglang_mode(env: Mapping[str, str] = os.environ) -> str:
    mode = env.get(SGLANG_MODE, "strict")
    if mode not in SGLANG_MODES:
        raise StrictEnvError(f"{SGLANG_MODE}={mode!r}: expected one of {SGLANG_MODES}")
    return mode


def gate_mode(env: Mapping[str, str] = os.environ) -> str:
    mode = env.get(GATE_MODE, "enforce")
    if mode not in GATE_MODES:
        raise StrictEnvError(f"{GATE_MODE}={mode!r}: expected one of {GATE_MODES}")
    return mode


def selftest_k(env: Mapping[str, str] = os.environ) -> int:
    raw = env.get(GATE_SELFTEST, "")
    if raw == "":
        return 0
    try:
        k = int(raw)
    except ValueError:
        raise StrictEnvError(f"{GATE_SELFTEST}={raw!r} is not an integer") from None
    if k < 1:
        raise StrictEnvError(f"{GATE_SELFTEST}={k}: k must be >= 1 (unset the variable to disable)")
    return k


def gen2_ops(env: Mapping[str, str] = os.environ) -> tuple[str, ...]:
    raw = env.get(GEN2_OPS, "")
    ops = tuple(op for op in (p.strip() for p in raw.split(",")) if op)
    if len(set(ops)) != len(ops):
        raise StrictEnvError(f"{GEN2_OPS}={raw!r} names an op twice")
    return ops


def gen2_record(env: Mapping[str, str] = os.environ) -> dict[str, object]:
    """The gen-2 switch as both sides must carry it (plan item 28); recorded in every marker."""
    return {
        "overlay": env.get(OVERLAY, "0") == "1",
        "gen2": env.get(GEN2, "0") == "1",
        "ops": list(gen2_ops(env)),
    }


def check_known(env: Mapping[str, str] = os.environ) -> None:
    unknown = sorted(k for k in env if k.startswith(PREFIX) and k not in KNOWN)
    if unknown:
        raise StrictEnvError(f"unknown {PREFIX}* variables (fail closed): {unknown}")


def gated_env(
    *,
    gate_dir: str,
    readback_dir: str,
    control: str | None = None,
    selftest: int = 8,
    gen2: bool = True,
    gen2_ops: str | None = None,
    observe: bool = False,
    base: Mapping[str, str] = os.environ,
) -> dict[str, str]:
    """The variables a gated launch exports on BOTH sides (trainer actors and SGLang engines).

    ``control``: ``None`` (baseline), ``"nc-a"`` (skip adapter sync), ``"nc-b"`` (passthrough
    rollout), ``"nc-c"`` (gate selftest flipping ``selftest`` positions). Controls run the gate in
    observe mode. ``gen2`` sets ``RL_KERNEL_MUSE_OVERLAY=1 RL_KERNEL_MUSE_GEN2=1`` and passes the op
    list from ``gen2_ops`` or the inherited ``RL_KERNEL_MUSE_GEN2_OPS`` (never invented here).
    """
    out = {
        STRICT: "1",
        SGLANG_MODE: "strict",
        GATE_DIR: str(gate_dir),
        READBACK_DIR: str(readback_dir),
        GATE_MODE: "observe" if (observe or control) else "enforce",
        **CUBLAS_ENV,
        **NCCL_ENV,
        SGLANG_PACKAGE_ENV: SGLANG_PACKAGE,
    }
    if gen2:
        out[OVERLAY] = "1"
        out[GEN2] = "1"
        ops = gen2_ops if gen2_ops is not None else base.get(GEN2_OPS)
        if ops:
            out[GEN2_OPS] = ops
    if control is None:
        pass
    elif control == "nc-a":
        out[SKIP_ADAPTER_SYNC] = "1"
    elif control == "nc-b":
        out[SGLANG_MODE] = "passthrough"
    elif control == "nc-c":
        if selftest < 1:
            raise StrictEnvError("NC-C needs k >= 1")
        out[GATE_SELFTEST] = str(selftest)
    else:
        raise StrictEnvError(f"unknown control {control!r} (nc-a | nc-b | nc-c)")
    if base.get(ALLOW_UNPINNED):
        raise StrictEnvError(f"{ALLOW_UNPINNED} is set: a gated run must use the pinned SGLang files")
    return out


def forwarded(env: Mapping[str, str] = os.environ) -> dict[str, str]:
    """What hook H3 copies into the Ray job's runtime_env."""
    out = {k: v for k, v in env.items() if k.startswith("RL_KERNEL_")}
    out.update({k: env[k] for k in FORWARDED_EXACT if k in env})
    return out


def recorded(env: Mapping[str, str] = os.environ) -> dict[str, str]:
    """The strict-relevant part of an environment, for ``run.json``."""
    keep = forwarded(env)
    for k in ("PYTHONPATH", "CUDA_VISIBLE_DEVICES", "CUDA_HOME", "SGLANG_RUST_BUILD_MODE"):
        if k in env:
            keep[k] = env[k]
    return dict(sorted(keep.items()))
