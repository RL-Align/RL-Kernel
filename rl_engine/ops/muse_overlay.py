# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Muse kernel overlay switch: kernel-loop ops whose bytes equal the reference kernels' (same bits
as 68edae5c7 / bundle0), selected per op at the reference call sites.

``RL_KERNEL_MUSE_OVERLAY=1`` turns the overlay on; unset, empty or ``0`` is the reference
(bundle0) behaviour exactly: no overlay kernel runs and no overlay id is reported. Any other
value raises. ``RL_KERNEL_MUSE_OVERLAY_OPS=<comma list>`` narrows it (unset, empty or ``all`` =
:data:`DEFAULT_OPS`). An entry is an op name (``gated_attn``) or one path of it
(``gated_attn.decode``); any other entry raises, so a typo cannot silently run the reference.
An op or path left out runs its reference kernel.

Ops and paths (:data:`OPS`):

* ``gated_attn``: ``decode`` = the split schedule (single-token rows), ``prefill`` = the paged
  monolithic forward, ``train`` = the packed forward and the backward.
* ``res_f1``: ``no_grad`` = residual + F1 norm (``fused_add_norm``) after o_proj / down in
  forwards without autograd (rollout, scoring); autograd forwards keep the reference kernel.
* ``lmhead_logp``: ``forward`` = the softcap LM-head selected log-probability forward (TP1 and
  the vocabulary-parallel partials); ``backward`` = the TP1 op's bounded-scratch backward
  (bias-free SM90 BF16; the vocabulary-parallel TP > 1 backward stays the reference). SM100
  builds add ``sample``: one projection per sampled step (TP1), from which the engine samples and
  then reads the selected log-probability; without it the sampling logits take their own GEMM.

Where an op's scope ends (another backend, dtype, width, bias ...) the call runs the reference
kernel. An op that is switched on but whose kernels are missing from ``rl_engine._C`` (or whose
build identity differs) raises; it never falls back silently.

Readback: :func:`kernel_ids` names every selected op (``muse_overlay.<op>@<commit>{<paths>}
[<kernel symbols>]``); the Muse L1 model appends them to its forward-evidence ``kernel_ids``
(``rlk.muse.forward_evidence.v1``, the strict kernel-set readback that ``check_forward_evidence``
compares across forwards). They depend only on the switch and the backends, so the trainer and
rollout of one run report the same set when both run with the same overlay environment. The first
time an op's overlay kernel runs on a path, one line ``[rlk-muse-overlay] pid=.. op=.. path=..
commit=.. kernels=.. kernel_id=..`` goes to stderr (once per process and path); :func:`ran` and
:func:`readback` list the (op, path) pairs that actually ran, with call counts.
"""

from __future__ import annotations

import os
import sys
import threading
from dataclasses import dataclass, replace
from typing import Any

from rl_engine.backends.extension import sm100_build
from rl_engine.contracts.operators import seg8_sm100

OVERLAY_ENV = "RL_KERNEL_MUSE_OVERLAY"
OVERLAY_OPS_ENV = "RL_KERNEL_MUSE_OVERLAY_OPS"


@dataclass(frozen=True)
class OverlayOp:
    name: str
    # Kernel-loop commit the overlay kernels were taken from (its bit gates passed there).
    commit: str
    paths: tuple[str, ...]
    # Which L1 backend decides whether the op dispatches: the layer kernels ("l1") or the head.
    site: str
    backends: tuple[str, ...]
    # _C entry points the overlay needs; optionally a build identity it must report, or a
    # compiled marker that must return True.
    entry_points: tuple[str, ...]
    symbols: dict[str, tuple[str, ...]]
    build_id_fn: str | None = None
    build_id: str | None = None
    compiled_fn: str | None = None

    def kernel_id(self, paths=None) -> str:
        """``muse_overlay.<op>@<commit>{<paths>}[<kernel symbols>]`` for the given paths."""
        paths = tuple(sorted(self.paths if paths is None else paths))
        syms = sorted({s for path in paths for s in self.symbols[path]})
        return f"muse_overlay.{self.name}@{self.commit[:9]}{{{','.join(paths)}}}[{'+'.join(syms)}]"


_GA_NS = "rlk_gated_attention_ov_attn"
GATED_ATTN = OverlayOp(
    name="gated_attn",
    commit="6ceb637edf4809ac1c00ec1ce4b30b544113d93a",
    paths=("decode", "prefill", "train"),
    site="l1",
    backends=("cuda",),
    entry_points=("gated_attention_ov_attn_forward", "gated_attention_ov_attn_backward"),
    build_id_fn="gated_attention_ov_attn_build_id",
    build_id="gated_attn@6ceb637edf4809ac1c00ec1ce4b30b544113d93a;sm90a=1",
    symbols={
        "decode": (f"{_GA_NS}::fwd_split_partial_kernel", f"{_GA_NS}::fwd_split_merge_kernel"),
        "prefill": (f"{_GA_NS}::wg::fwd_wgmma_kernel",),
        "train": (
            f"{_GA_NS}::wg::fwd_wgmma_kernel",
            f"{_GA_NS}::wg::bwd_delta_dq_kernel",
            f"{_GA_NS}::wg::bwd_dkdv_wgmma_kernel",
            f"{_GA_NS}::bwd_combine_kernel",
        ),
    },
)

# o_proj / down + residual + F1 norm: the res_f1 consumer kernel (kernel loop res_f1 6e10bd8e,
# S2 verifier gate ready/res_f1/s1.5) on the reference BF16 projection output (fixed_leaf_linear +
# LoRA delta, unchanged). P = 0 input (BF16 hidden): bytes == fused_add_norm_fwd_kernel.
RES_F1 = OverlayOp(
    name="res_f1",
    commit="6e10bd8efa7374ea62a0ef99cefe14a4c1ccb94f",
    paths=("no_grad",),
    site="l1",
    backends=("cuda",),
    entry_points=("seg8_res_f1_persist_sm90",),
    compiled_fn="seg8_res_f1_sm90_compiled",
    symbols={"no_grad": ("seg8_res_f1_persist_kernel<P=0>",)},
)

# Softcap LM-head selected log-prob forward on TMA + WGMMA (kernel loop lmhead_logp a944346a
# forward instances, verifier ready/lmhead_logp/s1.1; same canonical 128-tile partials as the
# reference forward, whose merge kernel is unchanged) and the bounded-scratch TP1 backward of
# gen2/lmhead-bwd-bounded 9f52c6809 (reference backward bytes; out-gen2fix/lmhead/REPORT.md).
LMHEAD_LOGP = OverlayOp(
    name="lmhead_logp",
    commit="9f52c6809c4b5837dc8236fad91fbc526999e3b9",
    paths=("backward", "forward"),
    site="head",
    backends=("cuda",),
    entry_points=(
        "fused_softcap_linear_logp_wgmma_sm90",
        "softcap_projection_wgmma_sm90",
        "softcap_z_bf16",
        "softcap_dz_vjp_bf16",
        "softcap_dh_wgmma_sm90",
        "softcap_dw_wgmma_sm90",
    ),
    symbols={
        "forward": ("softcap_linear_logp_wgmma_sm90_kernel",),
        "backward": (
            "softcap_linear_logp_wgmma_sm90_kernel<kProjOnly>",
            "softcap_z_bf16_kernel",
            "softcap_dz_vjp_bf16_kernel",
            "softcap_dh_wgmma_sm90_kernel",
            "softcap_dw_wgmma_sm90_kernel",
        ),
    },
)

# SM100 build (KERNEL_ALIGN_SM100=1): the same ops on kernels for B200, under their own ids.
# gated_attn runs the schedules of csrc/cuda/attention/gated_attention_sm100.cuh, which return the
# bytes of the mma.sync kernels of the pinned source. An op without its SM100 kernels in _C raises
# (``require``), as on SM90.
if sm100_build():
    GATED_ATTN = replace(
        GATED_ATTN,
        build_id="gated_attn@6ceb637edf4809ac1c00ec1ce4b30b544113d93a;sm100a=2",
        symbols={
            "decode": (
                f"{_GA_NS}::sm100::decode_sm100_kernel",
                f"{_GA_NS}::sm100::decode_merge_sm100_kernel",
            ),
            "prefill": (f"{_GA_NS}::sm100::fwd_sm100_kernel",),
            "train": (
                f"{_GA_NS}::sm100::fwd_sm100_kernel",
                f"{_GA_NS}::bwd_preprocess_kernel",
                f"{_GA_NS}::sm100::bwd_dq_sm100_kernel",
                f"{_GA_NS}::sm100::bwd_dkdv_sm100_kernel",
                f"{_GA_NS}::bwd_combine_kernel",
            ),
        },
    )
    RES_F1 = replace(
        RES_F1,
        entry_points=("seg8_res_f1_persist_sm100",),
        compiled_fn=None,
        symbols={"no_grad": ("seg8_res_f1_persist_sm100:seg8_res_f1_persist_kernel<P=0>",)},
    )
    LMHEAD_LOGP = replace(
        LMHEAD_LOGP,
        commit=seg8_sm100.SOURCE_ID,
        paths=("backward", "forward", "sample"),
        entry_points=(
            "softcap_linear_logp_sm100",
            "softcap_sample_sm100",
            "softcap_sampled_logp_sm100",
            "softcap_projection_sm100",
            "softcap_z_bf16",
            "softcap_dz_vjp_bf16",
            "softcap_dh_sm100",
            "softcap_dw_sm100",
        ),
        symbols={
            "forward": ("softcap_linear_logp_sm100",),
            "backward": (
                "softcap_projection_sm100",
                "softcap_z_bf16_kernel",
                "softcap_dz_vjp_bf16_kernel",
                "softcap_dh_sm100",
                "softcap_dw_sm100",
            ),
            "sample": ("softcap_sample_sm100", "softcap_sampled_logp_sm100"),
        },
    )

OPS: dict[str, OverlayOp] = {op.name: op for op in (GATED_ATTN, RES_F1, LMHEAD_LOGP)}
# The ops an unqualified RL_KERNEL_MUSE_OVERLAY=1 runs: those that passed the L1 overlay gate
# (OFF == ON bytes on the real-weight layer cuts; ~/rlk-muse/out-overlay/REPORT.md).
DEFAULT_OPS: tuple[str, ...] = ("gated_attn", "lmhead_logp", "res_f1")

_lock = threading.Lock()
_announced: set[tuple[str, str]] = set()
_counts: dict[tuple[str, str], int] = {}
_checked: set[str] = set()
_cache: dict[tuple[str | None, str | None], dict[str, frozenset[str]]] = {}


def _parse(flag: str | None, raw: str | None) -> dict[str, frozenset[str]]:
    flag = (flag or "").strip()
    if flag in ("", "0"):
        return {}
    if flag != "1":
        raise ValueError(f"{OVERLAY_ENV} must be 0 or 1, got {flag!r}")
    if raw is None or raw.strip().lower() in ("", "all"):
        return {name: frozenset(OPS[name].paths) for name in DEFAULT_OPS}
    chosen: dict[str, set[str]] = {}
    for entry in (part.strip() for part in raw.split(",")):
        if not entry:
            continue
        name, _, path = entry.partition(".")
        op = OPS.get(name)
        if op is None or (path and path not in op.paths):
            known = sorted(OPS) + sorted(f"{n}.{p}" for n, o in OPS.items() for p in o.paths)
            raise ValueError(f"{OVERLAY_OPS_ENV} names {entry!r}; known entries: {known}")
        chosen.setdefault(name, set()).update([path] if path else op.paths)
    return {name: frozenset(paths) for name, paths in chosen.items()}


def _selection() -> dict[str, frozenset[str]]:
    """Op name -> active paths under the current environment (empty when the overlay is off)."""
    key = (os.environ.get(OVERLAY_ENV), os.environ.get(OVERLAY_OPS_ENV))
    got = _cache.get(key)
    if got is None:
        got = _parse(*key)  # raises on a bad value, every time (nothing cached)
        with _lock:
            _cache[key] = got
    return got


def active(op: str, path: str) -> bool:
    """Whether ``op`` runs its overlay kernels on ``path`` now."""
    if op not in OPS:
        raise KeyError(f"{op!r} is not an integrated Muse overlay op")
    return path in _selection().get(op, frozenset())


def active_ops() -> dict[str, tuple[str, ...]]:
    return {name: tuple(sorted(paths)) for name, paths in _selection().items() if paths}


def kernel_ids(backend: str | None = None, head_backend: str | None = None) -> tuple[str, ...]:
    """Forward-evidence ids of the selected ops (empty when the overlay is off). With ``backend``
    (the L1 layer kernels' backend) / ``head_backend`` given, only the ops that dispatch on those
    backends are named (``head_backend`` defaults to ``backend``)."""
    if head_backend is None:
        head_backend = backend
    out = []
    for name, paths in sorted(active_ops().items()):
        op = OPS[name]
        where = backend if op.site == "l1" else head_backend
        if where is None or where in op.backends:
            out.append(op.kernel_id(paths))
    return tuple(out)


def require(op: str, ext) -> None:
    """Fail closed unless ``ext`` (``rl_engine._C``) carries ``op``'s overlay build."""
    if op in _checked:
        return
    spec = OPS[op]
    names = [*spec.entry_points]
    names += [n for n in (spec.build_id_fn, spec.compiled_fn) if n]
    missing = [n for n in names if ext is None or not hasattr(ext, n)]
    if missing:
        raise RuntimeError(
            f"{OVERLAY_ENV}=1 selects overlay op {op!r}, but rl_engine._C lacks {missing}; "
            f"rebuild _C from the overlay branch or set {OVERLAY_OPS_ENV} without it"
        )
    if spec.build_id_fn:
        got = getattr(ext, spec.build_id_fn)()
        if got != spec.build_id:
            raise RuntimeError(
                f"overlay op {op!r}: _C reports build {got!r}, need {spec.build_id!r}"
            )
    if spec.compiled_fn and not getattr(ext, spec.compiled_fn)():
        raise RuntimeError(
            f"overlay op {op!r}: _C.{spec.compiled_fn}() is False (build with "
            "KERNEL_ALIGN_DET_GEMM_SM90=1 for SM90)"
        )
    with _lock:
        _checked.add(op)


def note_ran(op: str, path: str) -> None:
    """Count a run of ``op``'s overlay kernels on ``path``; one stderr line per process and
    (op, path) the first time."""
    key = (op, path)
    with _lock:
        n = _counts.get(key, 0)
        _counts[key] = n + 1
        first = key not in _announced
        if first:
            _announced.add(key)
    if not first:
        return
    spec = OPS[op]
    print(
        f"[rlk-muse-overlay] pid={os.getpid()} op={op} path={path} commit={spec.commit} "
        f"kernels={'+'.join(spec.symbols[path])} kernel_id={spec.kernel_id((path,))}",
        file=sys.stderr,
        flush=True,
    )


def ran() -> tuple[tuple[str, str], ...]:
    """(op, path) pairs whose overlay kernels ran in this process."""
    return tuple(sorted(_announced))


def readback() -> dict[str, Any]:
    """Process-level readback: the switch, the selected ids and what actually ran (counts)."""
    return dict(
        enabled=bool(active_ops()),
        selected=active_ops(),
        kernel_ids=list(kernel_ids()),
        ran={f"{op}.{path}": n for (op, path), n in sorted(_counts.items())},
    )


def _reset_for_tests() -> None:
    with _lock:
        _announced.clear()
        _counts.clear()
        _checked.clear()
        _cache.clear()


__all__ = [
    "DEFAULT_OPS",
    "GATED_ATTN",
    "LMHEAD_LOGP",
    "OPS",
    "OVERLAY_ENV",
    "OVERLAY_OPS_ENV",
    "RES_F1",
    "OverlayOp",
    "active",
    "active_ops",
    "kernel_ids",
    "note_ran",
    "ran",
    "readback",
    "require",
]
