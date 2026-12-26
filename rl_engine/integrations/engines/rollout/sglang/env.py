# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Environment of the strict Muse Glimmer SGLang rollout (plan 6.1; track S contract).

Ported from [I] origin/test-Inkling ae646522b
``rl_engine/integrations/engines/rollout/sglang/inkling2_strict/env.py`` (mode selection, names
shared with the trainer side), adapted to Muse: every value is checked, an unknown
``RL_KERNEL_MUSE_SGLANG_*`` name raises, and an unset mode raises instead of serving native.

``RL_KERNEL_MUSE_SGLANG_MODE``
    ``strict`` (RL-Kernel L1 forward, strict head) or ``passthrough`` (native SGLang classes; the
    NC-B negative control). Unset: ``RL_KERNEL_MUSE_STRICT`` (``1`` strict, ``0`` passthrough);
    both unset raises (loading this package without saying what it serves is refused).
``RL_KERNEL_MUSE_BACKEND``
    L1 operator backend, ``cuda`` (default), ``triton`` or ``reference``.
``RL_KERNEL_MUSE_READBACK_DIR``
    one JSON line per strict forward / adapter install in ``sglang-gpu<dev>-<pid>.jsonl``.
``RL_KERNEL_MUSE_SGLANG_VERIFY_WEIGHTS``
    checkpoint dir: after the first load every weight view is compared bitwise (raw norms).
``RL_KERNEL_MUSE_SGLANG_CHECK_SLOTS``
    ``1``: check every KV slot the strict forward writes against SGLang's own (host sync).
``RL_KERNEL_MUSE_SGLANG_LORA``
    ``native`` (default: SGLang's LoRA manager runs first, then the strict install) or
    ``strict_only`` (plan 6.1 fallback; not implemented yet, raises).
``RL_KERNEL_MUSE_SGLANG_DUMP_LOGITS``
    diagnostic dir: the sampler hook saves the first sampled steps' (hidden, logits SGLang samples
    from) so a probe can check them bitwise against ``MuseHead.logits`` (no double scale/softcap).
``RL_KERNEL_MUSE_ALLOW_UNPINNED``
    ``1``: diagnostic, serve over SGLang files whose sha256 differs from the pin (marker says so).
``RL_KERNEL_MUSE_OVERLAY`` / ``RL_KERNEL_MUSE_GEN2`` / ``RL_KERNEL_MUSE_GEN2_OPS``
    read by L1 itself; this package only refuses them when the loaded L1 has no such switch.
"""

from __future__ import annotations

import functools
import importlib
import os
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

PREFIX = "RL_KERNEL_MUSE_"
SGLANG_PREFIX = PREFIX + "SGLANG_"
MODE = SGLANG_PREFIX + "MODE"
STRICT = PREFIX + "STRICT"
BACKEND = PREFIX + "BACKEND"
READBACK_DIR = PREFIX + "READBACK_DIR"
VERIFY_WEIGHTS = SGLANG_PREFIX + "VERIFY_WEIGHTS"
CHECK_SLOTS = SGLANG_PREFIX + "CHECK_SLOTS"
LORA_MODE = SGLANG_PREFIX + "LORA"
DUMP_LOGITS = SGLANG_PREFIX + "DUMP_LOGITS"  # diagnostic: dir for sampling-logits equality dumps
GRAPHS = SGLANG_PREFIX + "GRAPHS"  # eager (default) | decode: strict decode CUDA graphs (graphs.py, plan item 25)
GRAPH_NC_STALE = SGLANG_PREFIX + "GRAPH_NC_STALE"  # NC only: adapters not copied into the captured slots
ALLOW_UNPINNED = PREFIX + "ALLOW_UNPINNED"
OVERLAY = PREFIX + "OVERLAY"
GEN2 = PREFIX + "GEN2"
GEN2_OPS = PREFIX + "GEN2_OPS"
OVERLAY_OPS = PREFIX + "OVERLAY_OPS"
SKIP_ADAPTER_SYNC = PREFIX + "SKIP_ADAPTER_SYNC"  # = rl_engine.models.muse_glimmer.lora
PACKAGE = "rl_engine.integrations.engines.rollout.sglang.models"
MODES = ("strict", "passthrough")
BACKENDS = ("cuda", "triton", "reference")
LORA_MODES = ("native", "strict_only")
TP_NOT_QUALIFIED = "TP>1 not yet qualified (milestone TP-F)"

_SGLANG_NAMES = frozenset({MODE, VERIFY_WEIGHTS, CHECK_SLOTS, LORA_MODE, DUMP_LOGITS, GRAPHS, GRAPH_NC_STALE})
_FORWARD_PREFIXES = (PREFIX, "RL_KERNEL_STRICT_CANONICAL_TP", "CUBLAS")
_FORWARD_NAMES = ("SGLANG_EXTERNAL_MODEL_PACKAGE", "PYTHONPATH", "CUBLASLT_WORKSPACE_SIZE")


class StrictEnvError(ValueError):
    """An environment value strict serving does not accept."""


def _env(env: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if env is None else env


def check_env(env: Mapping[str, str] | None = None) -> None:
    """Raise on any unknown ``RL_KERNEL_MUSE_SGLANG_*`` name (a typo must not be ignored)."""
    unknown = sorted(k for k in _env(env) if k.startswith(SGLANG_PREFIX) and k not in _SGLANG_NAMES)
    if unknown:
        raise StrictEnvError(f"unknown SGLang strict variables {unknown}; known {sorted(_SGLANG_NAMES)}")


def flag01(name: str, env: Mapping[str, str] | None = None) -> bool:
    value = _env(env).get(name, "0")
    if value not in ("0", "1"):
        raise StrictEnvError(f"{name}={value!r}; expected 0 or 1")
    return value == "1"


def selected_mode(env: Mapping[str, str] | None = None) -> str:
    e = _env(env)
    check_env(e)
    mode = e.get(MODE)
    if mode is None:
        if STRICT not in e:
            raise StrictEnvError(
                f"{PACKAGE} loaded but neither {MODE} nor {STRICT} is set; refusing to guess "
                "whether to serve strict or native"
            )
        mode = "strict" if flag01(STRICT, e) else "passthrough"
    if mode not in MODES:
        raise StrictEnvError(f"{MODE}={mode!r}; expected one of {MODES}")
    return mode


def backend(env: Mapping[str, str] | None = None) -> str:
    value = _env(env).get(BACKEND, "cuda")
    if value not in BACKENDS:
        raise StrictEnvError(f"{BACKEND}={value!r}; expected one of {BACKENDS}")
    return value


def lora_mode(env: Mapping[str, str] | None = None) -> str:
    value = _env(env).get(LORA_MODE, "native")
    if value not in LORA_MODES:
        raise StrictEnvError(f"{LORA_MODE}={value!r}; expected one of {LORA_MODES}")
    if value == "strict_only":
        raise NotImplementedError(f"{LORA_MODE}=strict_only (plan 6.1 fallback) is not implemented")
    return value


def check_slots(env: Mapping[str, str] | None = None) -> bool:
    return flag01(CHECK_SLOTS, env)


def allow_unpinned(env: Mapping[str, str] | None = None) -> bool:
    return flag01(ALLOW_UNPINNED, env)


def readback_dir(env: Mapping[str, str] | None = None) -> str | None:
    return _env(env).get(READBACK_DIR) or None


def verify_weights_dir(env: Mapping[str, str] | None = None) -> str | None:
    return _env(env).get(VERIFY_WEIGHTS) or None


# --- L1 switches (gen 2, overlay): L1 reads them; refuse them when L1 cannot ------------------
_L1_SWITCH_MODULES = {
    GEN2: "rl_engine.models.muse_glimmer.gen2_lora",
    OVERLAY: "rl_engine.models.muse_glimmer.overlay",
}


def _l1_module(name: str) -> Any | None:
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
        return None


def l1_switches(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """The L1 contract switches that are on, each checked against the loaded L1.

    A switch that is set but that this L1 does not implement raises: a run that asked for gen 2
    must never silently run gen 1.
    """
    e = _env(env)
    out: dict[str, Any] = {}
    for name, module in _L1_SWITCH_MODULES.items():
        if not flag01(name, e):
            continue
        mod = _l1_module(module)
        if mod is None:
            raise StrictEnvError(f"{name}=1 but the loaded L1 has no {module} (gen-1 L1?)")
        out[name] = mod
    if GEN2_OPS in e and GEN2 not in out:
        raise StrictEnvError(f"{GEN2_OPS} is set but {GEN2} is not 1")
    return out


def contract_id(model: Any, *, lora: bool | None = None) -> str:
    """The strict-marker contract id of a bound L1 ``MuseModel``: ``"+".join(sorted(kernel ids))``
    of the forward evidence its forwards produce, the LoRA kernel id included when adapters are
    on (``lora``; default: an adapter is installed). Same formula as Track T's
    ``strict_contract`` (torchtitan/models/muse_glimmer/model.py), read from L1, never a literal;
    ``RL_KERNEL_MUSE_GEN2=1`` without the FULL gen-2 + overlay kernel set raises
    (``common.muse_strict.check_gen2_contract``, plan 0.1 item 28)."""
    on = (getattr(model, "lora", None) is not None) if lora is None else bool(lora)
    ids = list(model.kernel_ids)
    if on:
        record = model.forward_evidence(
            side="rollout", engine="sglang", mode="score", rows=1, lora=[True], adapter_sha256="0" * 64
        )
        ids = list(record["kernel_ids"])
    l1_switches()
    # item 28: under RL_KERNEL_MUSE_GEN2=1 every gen-2 and overlay op of this L1 must be named
    from rl_engine.integrations.common.muse_strict import check_gen2_contract

    check_gen2_contract(ids)
    return "+".join(sorted(ids))


@functools.lru_cache(maxsize=1)
def git_tree() -> str:
    """``<tree sha>[+dirty]`` of the RL-Kernel checkout this package runs from."""
    root = Path(__file__).resolve().parents[5]
    try:
        tree = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD^{tree}"],
            capture_output=True, text=True, timeout=20, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, timeout=20, check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "nogit"
    return tree + ("+dirty" if dirty else "")


def forwarded_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """What a launcher must put in Ray's ``runtime_env`` so SGLang schedulers see the package."""
    e = _env(env)
    return {
        k: v for k, v in e.items() if k.startswith(_FORWARD_PREFIXES) or k in _FORWARD_NAMES
    }
