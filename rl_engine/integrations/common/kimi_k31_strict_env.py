# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1 (RFC #924 items 39/40): the environment contract of the strict Miles arm.

Both arms of a paired run launch the same Miles recipe with the same arguments; only
the environment differs. The trainer binding (Miles Megatron, item 39) and the rollout
binding (Miles SGLang, item 40) read the same variables, so trainer and rollout cannot
select different arithmetic:

``RL_KERNEL_KIMI_K31_STRICT``
    ``1`` turns the strict binding on in every process that sees it; unset or ``0`` is
    the native arm. Any other value is an error.
``RL_KERNEL_KIMI_K31_MODE``
    ``off`` | ``audit`` | ``strict`` (the #980 / item 42 modes). Optional: it defaults
    to ``strict`` when ``STRICT=1`` and ``off`` otherwise; ``STRICT=1`` with another
    mode is an error. ``audit`` keeps Miles' native kernels and only records an
    independent RL-Kernel selected-token logprob next to Miles' own (never blocks).
``RL_KERNEL_KIMI_K31_ARITH``
    The strict arithmetic contract (default ``v3``). It names one backend per operator
    group (:data:`ARITH_BACKENDS`); the trainer and the rollout must bind the same
    implementation for every group that runs on both sides (KDA recurrence, KDA short
    conv, KDA gated output norm, SiTU-GLU, AttnRes, DSA top-k, RMSNorm, selected logprob).
    ``v1`` is ``v2`` with the KDA short conv and gated output norm left native (the
    contract before those two groups were bound). ``v3`` is ``v2`` with the gated output
    norm's weight gradient reduced by the fixed-shape tile tree
    (:data:`ARITH_PARAMS` ``kda_norm_dw_tile_rows``) instead of the ascending-row left fold;
    every forward is the same as under ``v2``.
    ``v4`` binds every remaining group (full strict); ``v5`` is ``v4`` with another BF16 GEMM
    (:data:`ARITH_GEMM`). Results of the two are not comparable bit for bit.
``RL_KERNEL_KIMI_K31_MLP_ROW_SLICES``
    ``v5`` only: canonical K slices of the ``down_proj`` of a dense MLP and of the shared experts,
    8 (default), 16 or 32 (:func:`mlp_row_slices`). These are the only row-parallel GEMMs that
    SGLang shards over its whole TP group, and a TP size must divide the slices, so a rollout at
    TP 32 needs 32. It is part of the contract: another value gives other bits, both sides must
    use the same one, and it is in the ``gemm`` profile id.
``RL_KERNEL_KIMI_K31_<OP>_BACKEND`` (``SITU_GLU``, ``ATTN_RES``, ``KDA``, ``DSA_TOPK``,
``RMSNORM``, ``LOGP``, ``KDA_CONV``, ``KDA_NORM``)
    Diagnostics only: override one operator group of the contract, ``native`` unbinds
    it. A run with any override is not a gate run; bindings record it as
    ``override:<op>=<name>`` and the run is never ``fallback_free``.
``RL_KERNEL_KIMI_K31_READBACK_DIR``
    Directory for per-process provenance lines (``<side>-r<rank>-p<pid>.jsonl``; fields
    ``t``, ``side``, ``rank``, ``mode``, ``arith``, ``ops`` (requested / actual / visits
    per operator group), ``unbound``, ``overrides``, ``fallbacks``, ``complete``,
    ``fallback_free``). :mod:`rl_engine.integrations.orchestrators.miles.kimi_k31_megatron.readback`
    reads them back.
``RL_KERNEL_KIMI_K31_PERF_DIR``
    Row 55 timing / token probe (either arm): per-process ``perf-<host>-p<pid>.jsonl``
    with Miles timer phases, the driver's weight syncs and per-rollout token counts.
    It changes no operator and does not by itself turn a binding on.
``RL_KERNEL_KIMI_K31_TRAIN_MODE``
    Trainer-only diagnostic: ``passthrough`` installs the hooks but keeps every Miles
    function native (proves the seam is inert); ``strict`` is the default under
    ``STRICT=1``.
``RL_KERNEL_KIMI_K31_MULTIUPDATE_DIR``
    Row 54 observer (both arms): directory for the per-step multi-update evidence
    (trainer recompute and rollout logprobs per token, grad norm, per-shard adapter and
    frozen-base checksums at every weight sync, and the adapter digests each SGLang rank
    received). Unset: nothing is observed.
``RL_KERNEL_KIMI_K31_MULTIUPDATE_CONTROL``
    Row 54 negative controls, never set on a gate run: ``stale_adapter`` streams the
    previous version's adapter bytes under the new version, ``skip_sync`` skips the
    weight sync, both from sync ``..._MULTIUPDATE_CONTROL_SYNC`` (default 2) on.

``PYTHONPATH`` must hold :data:`BOOTSTRAP_DIR` and the RL-Kernel root. The bootstrap's
``sitecustomize`` patches Miles at import time only (no Miles source edits) and copies
every ``RL_KERNEL_KIMI_K31_*`` variable into the Ray job's runtime_env, so trainer actors
and SGLang engines on every node see the same switch.

This module imports nothing heavy (no torch): the bootstrap runs at every interpreter
start, SGLang schedulers included.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

PREFIX = "RL_KERNEL_KIMI_K31_"
STRICT = PREFIX + "STRICT"
MODE = PREFIX + "MODE"
ARITH = PREFIX + "ARITH"
MLP_ROW_SLICES = PREFIX + "MLP_ROW_SLICES"
READBACK_DIR = PREFIX + "READBACK_DIR"
TRAIN_MODE = PREFIX + "TRAIN_MODE"
MULTIUPDATE_DIR = PREFIX + "MULTIUPDATE_DIR"
MULTIUPDATE_CONTROL = PREFIX + "MULTIUPDATE_CONTROL"
MULTIUPDATE_CONTROL_SYNC = PREFIX + "MULTIUPDATE_CONTROL_SYNC"
MULTIUPDATE_CONTROLS = ("none", "stale_adapter", "skip_sync")
PERF_DIR = PREFIX + "PERF_DIR"

MODES = ("off", "audit", "strict")
TRAIN_MODES = ("passthrough", "strict")
DEFAULT_ARITH = "v3"

#: Operator groups bound by the strict arm, in a fixed order. ``kda_conv`` / ``kda_norm`` were
#: added after ``situ_glu`` .. ``logp``; appending keeps the earlier groups' order.
OP_GROUPS = (
    "situ_glu",
    "attn_res",
    "kda",
    "dsa_topk",
    "rmsnorm",
    "logp",
    "kda_conv",
    "kda_norm",
    "gemm",
    "tp_reduce",
    "mla",
    "moe",
    "lm_head",
)
#: Groups added by ARITH ``v4`` (full strict); ``v1``-``v3`` leave them native on both sides.
FULL_GROUPS = ("gemm", "tp_reduce", "mla", "moe", "lm_head")

#: Backend of every operator group per arithmetic contract. ``v1``: the CUDA kernels of
#: #931 (``situ-glu-cuda-v1``), #935 (``attn-res-cuda-v1``), #930 (``kda-recurrent-cuda-v1``),
#: #932 (batch-invariant ``stable_topk``), the canonical RMSNorm of the Megatron adapter and
#: the WS2 vocab-parallel selected-token logprob (``cuda-vocab-parallel-logp-ws2``); the KDA
#: short conv and gated output norm stay native. ``v2``: ``v1`` plus the KDA q/k/v short conv
#: of #983 (``k31-kda-short-conv-v1``) and the sigmoid-gated RMSNorm of #468
#: (``rmsnorm-gated-sigmoid-cuda-v1``). ``v3``: the ``v2`` backends; only the gated norm's
#: dweight reduction changes (``rmsnorm-gated-sigmoid-cuda-v2``, see :data:`ARITH_PARAMS`).
_V1 = {
    "situ_glu": "cuda",
    "attn_res": "cuda",
    "kda": "cuda",
    "dsa_topk": "cuda",
    "rmsnorm": "canonical",
    "logp": "cuda",
    "kda_conv": "native",
    "kda_norm": "native",
    **{op: "native" for op in FULL_GROUPS},
}
#: ``v4``: the ``v3`` backends plus every seam that ``v3`` leaves native on both sides
#: (:mod:`rl_engine.integrations.common.kimi_k31_strict_math`): ``gemm`` (every dense and
#: LoRA-base BF16 GEMM through the det_gemm midpoint K-tree), ``tp_reduce`` (TP all-reduce /
#: reduce-scatter as the item 31 fixed tree), ``mla`` (the MLA + DSA attention block: projections,
#: FP8-payload indexer, stable top-2048, FP32 tree sparse attention, output gate), ``moe`` (strict
#: router weights, exact MXFP4 dequant, det-GEMM experts, slot-order combine) and ``lm_head``
#: (det-GEMM logits feeding the ``logp`` seam).
_V3 = {**_V1, "kda_conv": "cuda", "kda_norm": "cuda"}
ARITH_BACKENDS: dict[str, dict[str, str]] = {
    "v1": dict(_V1),
    "v2": dict(_V3),
    "v3": dict(_V3),
    "v4": {**_V3, **{op: "cuda" for op in FULL_GROUPS}},
    "v5": {**_V3, **{op: "cuda" for op in FULL_GROUPS}},
}

#: BF16 GEMM behind the ``gemm`` / ``mla`` / ``moe`` / ``lm_head`` groups. ``det``: the det_gemm
#: midpoint K-tree of ``v4``. ``quack``: the quack CuTe DSL GEMM with a fixed K split, which is
#: batch-invariant too but has other bits, hence its own contract ``v5``; every other operator
#: of ``v5`` is the ``v4`` one.
ARITH_GEMM: dict[str, str] = {"v1": "det", "v2": "det", "v3": "det", "v4": "det", "v5": "quack"}

#: Values of :data:`MLP_ROW_SLICES`; the first is the default.
MLP_ROW_SLICE_CHOICES = (8, 16, 32)

#: Fixed numeric parameters of each contract that both sides must share.
#: ``logp_num_vocab_tiles`` is part of the WS2 logprob identity (it fixes the tile order).
#: ``kda_norm_dw_tile_rows`` fixes the gated output norm's dweight reduction: ``0`` is the
#: ascending-row FP32 left fold (#468); ``256`` folds each 256-row tile (anchored at row 0) in
#: ascending order and sums the tile partials with a pairwise tree, so the tree depends only on
#: the row count. Forward-only consumers (the rollout) are unaffected by it.
ARITH_PARAMS: dict[str, dict[str, int]] = {
    "v1": {"logp_num_vocab_tiles": 64, "kda_norm_dw_tile_rows": 0},
    "v2": {"logp_num_vocab_tiles": 64, "kda_norm_dw_tile_rows": 0},
    "v3": {"logp_num_vocab_tiles": 64, "kda_norm_dw_tile_rows": 256},
    "v4": {"logp_num_vocab_tiles": 64, "kda_norm_dw_tile_rows": 256},
    "v5": {"logp_num_vocab_tiles": 64, "kda_norm_dw_tile_rows": 256},
}

#: Profile of the CUDA gated output norm per ``kda_norm_dw_tile_rows``.
KDA_NORM_CUDA_PROFILES: dict[int, str] = {
    0: "rmsnorm-gated-sigmoid-cuda-v1",
    256: "rmsnorm-gated-sigmoid-cuda-v2",
}

#: Values an override may take per group (``native`` unbinds the group).
ALLOWED_BACKENDS: dict[str, tuple[str, ...]] = {
    "situ_glu": ("cuda", "triton", "native"),
    "attn_res": ("cuda", "native"),
    "kda": ("cuda", "triton", "native"),
    "dsa_topk": ("cuda", "golden", "native"),
    "rmsnorm": ("canonical", "native"),
    "logp": ("cuda", "reference", "native"),
    "kda_conv": ("cuda", "golden", "native"),
    "kda_norm": ("cuda", "golden", "native"),
    **{op: ("cuda", "native") for op in FULL_GROUPS},
}

#: Numeric profile ids recorded in provenance for each (group, backend).
PROFILES: dict[tuple[str, str], str] = {
    ("situ_glu", "cuda"): "situ-glu-cuda-v1",
    ("situ_glu", "triton"): "situ-glu-triton-v1",
    ("attn_res", "cuda"): "attn-res-cuda-v1",
    ("kda", "cuda"): "kda-recurrent-cuda-v1",
    ("kda", "triton"): "kda-recurrent-triton-v1",
    ("dsa_topk", "cuda"): "stable-topk-cuda-dsa-k31",
    ("dsa_topk", "golden"): "stable-topk-golden-dsa-k31",
    ("rmsnorm", "canonical"): "canonical-rms-norm",
    ("logp", "cuda"): "cuda-vocab-parallel-logp-ws2",
    ("logp", "reference"): "vocab-parallel-logp-ws2",
    ("kda_conv", "cuda"): "k31-kda-short-conv-v1",
    ("kda_conv", "golden"): "k31-kda-short-conv-golden-v1",
    ("kda_norm", "cuda"): "rmsnorm-gated-sigmoid-cuda-v1",
    ("kda_norm", "golden"): "rmsnorm-gated-sigmoid-golden-v1",
    ("gemm", "cuda"): "k31-det-gemm-midpoint-ktree-v1+canonical-k-chunks",
    ("tp_reduce", "cuda"): "k31-tp-fixed-tree-bf16-v1",
    ("mla", "cuda"): "k31-mla-nonabsorbed-gated-v1+indexer-fp8-tree+sparse-attn-tree-fp32-v1",
    ("moe", "cuda"): "k31-moe-mxfp4-lut-det-gemm-slot-combine-v1",
    ("lm_head", "cuda"): "k31-det-gemm-midpoint-ktree-v1",
}

#: Profile ids of the groups whose GEMM is quack (:data:`ARITH_GEMM`), instead of :data:`PROFILES`.
QUACK_PROFILES: dict[str, str] = {
    "gemm": "k31-quack-gemm-fixed-ksplit-v1+row-k-slices8-tree-bf16",
    "mla": "k31-mla-nonabsorbed-gated-quack-v1+indexer-fp8-tree+sparse-attn-tree-fp32-v1",
    "moe": "k31-moe-mxfp4-lut-quack-gemm-slot-combine-v1",
    "lm_head": "k31-quack-gemm-fixed-ksplit-v1",
}


def profile_id(
    group: str, backend: str, arith_version: str, env: Mapping[str, str] | None = None
) -> str | None:
    """Profile id of ``group`` on ``backend`` under contract ``arith_version``; the one lookup
    the trainer and the rollout both record. Two things depend on the version, both on ``cuda``:
    the dweight reduction of ``kda_norm`` (:data:`KDA_NORM_CUDA_PROFILES`) and the GEMM of the
    :data:`QUACK_PROFILES` groups; every other id is :data:`PROFILES` ``[(group, backend)]``.
    ``gemm`` also names a :func:`mlp_row_slices` that is not the default."""
    if arith_version not in ARITH_PARAMS:
        raise ValueError(f"unknown ARITH {arith_version!r}; expected one of {tuple(ARITH_PARAMS)}")
    if (group, backend) == ("kda_norm", "cuda"):
        return KDA_NORM_CUDA_PROFILES[ARITH_PARAMS[arith_version]["kda_norm_dw_tile_rows"]]
    if backend == "cuda" and ARITH_GEMM[arith_version] == "quack" and group in QUACK_PROFILES:
        slices = mlp_row_slices({**_env(env), ARITH: arith_version})
        if group == "gemm" and slices != MLP_ROW_SLICE_CHOICES[0]:
            return f"{QUACK_PROFILES[group]}+mlp-row-k-slices{slices}"
        return QUACK_PROFILES[group]
    return PROFILES.get((group, backend))


def backend_env_var(op: str) -> str:
    if op not in OP_GROUPS:
        raise ValueError(f"unknown Kimi-K3.1 operator group {op!r}; expected one of {OP_GROUPS}")
    return f"{PREFIX}{op.upper()}_BACKEND"


RL_KERNEL_ROOT = Path(__file__).resolve().parents[3]
BOOTSTRAP_DIR = (
    RL_KERNEL_ROOT / "rl_engine/integrations/orchestrators/miles/kimi_k31_megatron/bootstrap"
)


def _env(env: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if env is None else env


def strict_enabled(env: Mapping[str, str] | None = None) -> bool:
    value = _env(env).get(STRICT, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{STRICT}={value!r}; expected 0 or 1")
    return value == "1"


def mode(env: Mapping[str, str] | None = None) -> str:
    """``off`` / ``audit`` / ``strict`` for this process (fails on a contradiction)."""
    env = _env(env)
    strict = strict_enabled(env)
    value = (env.get(MODE) or ("strict" if strict else "off")).strip().lower()
    if value == "native":
        value = "off"
    if value not in MODES:
        raise ValueError(f"{MODE}={value!r}; expected one of {MODES}")
    if strict and value != "strict":
        raise ValueError(f"{STRICT}=1 contradicts {MODE}={value!r}")
    if value == "strict" and not strict:
        raise ValueError(f"{MODE}=strict needs {STRICT}=1 (the switch both sides read)")
    return value


def train_mode(env: Mapping[str, str] | None = None) -> str:
    env = _env(env)
    value = env.get(TRAIN_MODE) or ("strict" if mode(env) == "strict" else "passthrough")
    if value not in TRAIN_MODES:
        raise ValueError(f"{TRAIN_MODE}={value!r}; expected one of {TRAIN_MODES}")
    return value


def arith(env: Mapping[str, str] | None = None) -> str:
    value = _env(env).get(ARITH) or DEFAULT_ARITH
    if value not in ARITH_BACKENDS:
        raise ValueError(f"{ARITH}={value!r}; expected one of {tuple(ARITH_BACKENDS)}")
    return value


def gemm_impl(env: Mapping[str, str] | None = None) -> str:
    """``det`` or ``quack``: the BF16 GEMM of this process's contract (:data:`ARITH_GEMM`)."""
    return ARITH_GEMM[arith(env)]


def mlp_row_slices(env: Mapping[str, str] | None = None) -> int:
    """Canonical K slices of an MLP ``down_proj`` in this process (:data:`MLP_ROW_SLICES`)."""
    env = _env(env)
    default = MLP_ROW_SLICE_CHOICES[0]
    value = env.get(MLP_ROW_SLICES) or str(default)
    if value not in map(str, MLP_ROW_SLICE_CHOICES):
        raise ValueError(f"{MLP_ROW_SLICES}={value!r}; expected one of {MLP_ROW_SLICE_CHOICES}")
    if int(value) != default and gemm_impl(env) != "quack":
        raise ValueError(f"{MLP_ROW_SLICES}={value} needs {ARITH}=v5; {arith(env)} has no K slices")
    return int(value)


def backend_names(env: Mapping[str, str] | None = None) -> dict[str, object]:
    """``{"arith", <op>: backend for every group, "overrides": [...]}`` for this process.

    ``overrides`` lists ``"<op>=<name>"`` for each diagnostic variable that changes the
    contract's choice; a gate run has none.
    """
    env = _env(env)
    version = arith(env)
    names: dict[str, object] = dict(ARITH_BACKENDS[version])
    overrides: list[str] = []
    for op in OP_GROUPS:
        value = env.get(backend_env_var(op))
        if not value or value == names[op]:
            continue
        if value not in ALLOWED_BACKENDS[op]:
            raise ValueError(
                f"{backend_env_var(op)}={value!r}; expected one of {ALLOWED_BACKENDS[op]}"
            )
        names[op] = value
        overrides.append(f"{op}={value}")
    return {"arith": version, **names, "overrides": overrides}


def readback_dir(env: Mapping[str, str] | None = None) -> str | None:
    return _env(env).get(READBACK_DIR) or None


def requested(env: Mapping[str, str] | None = None) -> bool:
    """True when any binding must install its hooks (strict, audit or a diagnostic)."""
    env = _env(env)
    return mode(env) != "off" or bool(env.get(TRAIN_MODE))


def strict_launch_env(
    *,
    readback: str | os.PathLike[str] | None = None,
    base_pythonpath: str | None = None,
    arith_version: str | None = None,
) -> dict[str, str]:
    """The variables a strict-arm launch adds to the native environment."""
    paths = [str(BOOTSTRAP_DIR), str(RL_KERNEL_ROOT)]
    if base_pythonpath:
        paths.append(base_pythonpath)
    version = arith({ARITH: arith_version} if arith_version else {})
    env = {STRICT: "1", MODE: "strict", ARITH: version, "PYTHONPATH": os.pathsep.join(paths)}
    if readback is not None:
        env[READBACK_DIR] = str(readback)
    return env


def recorded(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """The ``RL_KERNEL_KIMI_K31_*`` variables of ``env``, for a run manifest."""
    env = _env(env)
    return {k: env[k] for k in sorted(env) if k.startswith(PREFIX)}


__all__ = [
    "ALLOWED_BACKENDS",
    "ARITH",
    "ARITH_BACKENDS",
    "ARITH_GEMM",
    "ARITH_PARAMS",
    "BOOTSTRAP_DIR",
    "DEFAULT_ARITH",
    "FULL_GROUPS",
    "KDA_NORM_CUDA_PROFILES",
    "MLP_ROW_SLICES",
    "MLP_ROW_SLICE_CHOICES",
    "MODE",
    "MODES",
    "MULTIUPDATE_CONTROL",
    "MULTIUPDATE_CONTROLS",
    "MULTIUPDATE_CONTROL_SYNC",
    "MULTIUPDATE_DIR",
    "OP_GROUPS",
    "PREFIX",
    "PROFILES",
    "profile_id",
    "READBACK_DIR",
    "RL_KERNEL_ROOT",
    "STRICT",
    "TRAIN_MODE",
    "TRAIN_MODES",
    "arith",
    "backend_env_var",
    "backend_names",
    "mlp_row_slices",
    "mode",
    "readback_dir",
    "recorded",
    "requested",
    "strict_enabled",
    "strict_launch_env",
    "train_mode",
]
