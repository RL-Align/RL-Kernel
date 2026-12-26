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

# Names read by the other tracks (S: SGLang package env, T: TorchTitan package, L1: overlay subset). Kept as
# literals here because this module is torch-free (the bootstrap imports it at interpreter start);
# tests/integrations/orchestrators/miles/test_env_names.py asserts this set equals every RL_KERNEL_MUSE_*
# name the tree reads, so a rename on either side fails a CPU test instead of being refused/ignored at run time.
SGLANG_VERIFY_WEIGHTS = PREFIX + "SGLANG_VERIFY_WEIGHTS"  # S: bitwise view check vs the checkpoint (plan 6.1)
SGLANG_CHECK_SLOTS = PREFIX + "SGLANG_CHECK_SLOTS"  # S: KV slot / position checks
SGLANG_DUMP_LOGITS = PREFIX + "SGLANG_DUMP_LOGITS"  # S: sampling-logits dump dir (probe diagnostic)
SGLANG_LORA = PREFIX + "SGLANG_LORA"  # S: native | strict_only
SGLANG_GRAPHS = PREFIX + "SGLANG_GRAPHS"  # S: eager | decode (plan item 25 strict decode CUDA graphs)
SGLANG_GRAPH_NC_STALE = PREFIX + "SGLANG_GRAPH_NC_STALE"  # S: negative control (stale captured adapters)
SGLANG_BACKEND = PREFIX + "BACKEND"  # S: L1 backend (cuda default); named in the contract id
TITAN_BACKEND = PREFIX + "TITAN_BACKEND"  # T: L1 backend (cuda default); named in the contract id
OVERLAY_OPS = PREFIX + "OVERLAY_OPS"  # L1 overlay subset: refused in gated runs (item 28)
# M2 evidence dir (items 26-27): the trainer writes <dir>/weight_identity/rank<r>.jsonl (forward -> backward ->
# optimizer weight identity, probes/m2/fwd_bwd_identity.py records) and <dir>/adapters/step_<k>/adapter.pt (every
# adapter export, step_0 = initial), the layout probes/m2/m2_step_report.py and nc_gate.py read
M2_DIR = PREFIX + "M2_DIR"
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
        SGLANG_VERIFY_WEIGHTS,
        SGLANG_CHECK_SLOTS,
        SGLANG_DUMP_LOGITS,
        SGLANG_LORA,
        SGLANG_GRAPHS,
        SGLANG_GRAPH_NC_STALE,
        SGLANG_BACKEND,
        TITAN_BACKEND,
        OVERLAY_OPS,
        M2_DIR,
    }
)
# Caller values the launcher passes through on purpose (diagnostics that do not change the arithmetic);
# every other inherited RL_KERNEL_MUSE_* must be absent or equal to the planned value.
PASSTHROUGH = frozenset({SGLANG_DUMP_LOGITS})
# Deterministic Triton codegen on both sides: Triton 3.9's default for fp fusion, set and recorded so a
# Triton upgrade (3.10 flips the default) cannot change kernel bytes silently (rehearsal-L16 finding 6).
TRITON_ENV = {"TRITON_DEFAULT_FP_FUSION": "1"}
# Forwarded into Ray's runtime_env besides every RL_KERNEL_* name (hook H3)
FORWARDED_EXACT = (SGLANG_PACKAGE_ENV, CANONICAL_TP, *CUBLAS_ENV, *NCCL_ENV, *TRITON_ENV)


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


def check_inherited(inherited: Mapping[str, str], planned: Mapping[str, str]) -> dict[str, str]:
    """The caller's ``RL_KERNEL_MUSE_*`` against the launch plan (rehearsal-L16 finding 4: a control switch
    set by the caller must never be dropped silently). Unknown names raise; a known name whose value differs
    from the plan raises (use the launcher flag that sets it, e.g. ``--control``); :data:`PASSTHROUGH` names
    are returned to be passed on."""
    mine = {k: v for k, v in inherited.items() if k.startswith(PREFIX)}
    check_known(mine)
    keep: dict[str, str] = {}
    for k, v in sorted(mine.items()):
        if k in PASSTHROUGH:
            keep[k] = v
        elif planned.get(k) != v:
            raise StrictEnvError(
                f"inherited {k}={v!r} differs from the launch plan ({planned.get(k)!r}); set it through the "
                "launcher's flags (--control / --observe / --verify-weights ...) or unset it"
            )
    return keep


def gated_env(
    *,
    gate_dir: str,
    readback_dir: str,
    control: str | None = None,
    selftest: int = 8,
    gen2: bool = True,
    gen2_ops: str | None = None,
    observe: bool = False,
    verify_weights: str | None = None,
    check_slots: bool = True,
    m2_dir: str | None = None,
    decode_graphs: bool = False,
    base: Mapping[str, str] = os.environ,
) -> dict[str, str]:
    """The variables a gated launch exports on BOTH sides (trainer actors and SGLang engines).

    ``control``: ``None`` (baseline), ``"nc-a"`` (skip adapter sync), ``"nc-b"`` (passthrough
    rollout), ``"nc-c"`` (gate selftest flipping ``selftest`` positions). Controls run the gate in
    observe mode. ``gen2`` sets ``RL_KERNEL_MUSE_OVERLAY=1 RL_KERNEL_MUSE_GEN2=1`` with every gen-2 op
    (item 28: an op subset in ``gen2_ops`` or the inherited ``RL_KERNEL_MUSE_GEN2_OPS`` / ``_OVERLAY_OPS``
    is refused). ``verify_weights`` (checkpoint dir) turns on SGLang's bitwise view check at load (plan 6.1,
    M1 exit); ``check_slots`` the per-forward KV slot / position checks.
    """
    out = {
        STRICT: "1",
        SGLANG_MODE: "strict",
        GATE_DIR: str(gate_dir),
        READBACK_DIR: str(readback_dir),
        GATE_MODE: "observe" if (observe or control) else "enforce",
        **CUBLAS_ENV,
        **NCCL_ENV,
        **TRITON_ENV,
        SGLANG_PACKAGE_ENV: SGLANG_PACKAGE,
    }
    if check_slots:
        out[SGLANG_CHECK_SLOTS] = "1"
    if verify_weights:
        out[SGLANG_VERIFY_WEIGHTS] = str(verify_weights)
    if m2_dir:
        out[M2_DIR] = str(m2_dir)
    out[SGLANG_GRAPHS] = "decode" if decode_graphs else "eager"
    if base.get(SGLANG_GRAPH_NC_STALE):
        raise StrictEnvError(f"{SGLANG_GRAPH_NC_STALE} is a probe-only negative control, refused in a gated run")
    for name, value in ((GEN2_OPS, gen2_ops if gen2_ops is not None else base.get(GEN2_OPS)),
                        (OVERLAY_OPS, base.get(OVERLAY_OPS))):
        if value:
            raise StrictEnvError(f"{name}={value!r}: a gated run runs every gen-2 / overlay op (plan item 28)")
    if gen2:
        out[OVERLAY] = "1"
        out[GEN2] = "1"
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
