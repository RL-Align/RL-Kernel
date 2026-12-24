# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Muse kernel overlay switch: kernel-loop ops that pass their bitwise hard contract (same bits as
68edae5c7), selected per op at the reference call sites.

``RL_KERNEL_MUSE_OVERLAY=1`` turns the overlay on (default off: the reference kernels, exactly).
``RL_KERNEL_MUSE_OVERLAY_OPS=<comma list>`` narrows it (default: every integrated op). An entry
is an op name (``gated_attn``) or one path of it (``gated_attn.decode``); naming any other entry
raises, so a typo cannot silently run the reference.

Paths of ``gated_attn`` follow the kernel schedule: ``decode`` = the split schedule (single-token
rows), ``prefill`` = the paged monolithic forward, ``train`` = the packed forward and the backward.

An active op never falls back: if ``_C`` lacks its kernels, the call raises. It reports itself
twice: :func:`kernel_ids` (added to the L1 model's forward-evidence ``kernel_ids``, the readback
channel of the strict kernel set) and one stderr line per process and path when it first runs.
"""

from __future__ import annotations

import os
import sys
import threading
from dataclasses import dataclass

OVERLAY_ENV = "RL_KERNEL_MUSE_OVERLAY"
OVERLAY_OPS_ENV = "RL_KERNEL_MUSE_OVERLAY_OPS"


@dataclass(frozen=True)
class OverlayOp:
    name: str
    commit: str
    paths: tuple[str, ...]
    # L1 kernel backends whose call sites dispatch to the overlay.
    backends: tuple[str, ...]
    # _C entry points the overlay needs, and the build identity it must report.
    entry_points: tuple[str, ...]
    build_id_fn: str
    build_id: str
    # Kernel symbols per path (what torch.profiler / cuobjdump show for this build).
    symbols: dict[str, tuple[str, ...]]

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

OPS: dict[str, OverlayOp] = {GATED_ATTN.name: GATED_ATTN}

_lock = threading.Lock()
_announced: set[tuple[str, str]] = set()
_checked: set[str] = set()


def _selection() -> dict[str, frozenset[str]]:
    """Op name -> active paths under the current environment (empty when the overlay is off)."""
    flag = os.environ.get(OVERLAY_ENV, "0").strip()
    if flag in ("", "0"):
        return {}
    if flag != "1":
        raise ValueError(f"{OVERLAY_ENV} must be 0 or 1, got {flag!r}")
    raw = os.environ.get(OVERLAY_OPS_ENV)
    if raw is None or raw.strip().lower() in ("", "all"):
        return {name: frozenset(op.paths) for name, op in OPS.items()}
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


def active(op: str, path: str) -> bool:
    """Whether ``op`` runs its overlay kernels on ``path`` now."""
    return path in _selection().get(op, frozenset())


def active_ops() -> dict[str, tuple[str, ...]]:
    return {name: tuple(sorted(paths)) for name, paths in _selection().items() if paths}


def kernel_ids(backend: str | None = None) -> tuple[str, ...]:
    """Forward-evidence ids of the active ops (empty when the overlay is off), restricted to the
    ops that dispatch on ``backend`` when one is given."""
    return tuple(
        OPS[name].kernel_id(paths)
        for name, paths in sorted(active_ops().items())
        if backend is None or backend in OPS[name].backends
    )


def require(op: str, ext) -> None:
    """Fail closed unless ``ext`` (``rl_engine._C``) carries ``op``'s overlay build."""
    spec = OPS[op]
    if op in _checked:
        return
    missing = [n for n in (*spec.entry_points, spec.build_id_fn) if not hasattr(ext, n)]
    if missing:
        raise RuntimeError(
            f"{OVERLAY_ENV}=1 selects overlay op {op!r}, but rl_engine._C lacks {missing}; "
            f"rebuild _C from the overlay branch or set {OVERLAY_OPS_ENV} without it"
        )
    got = getattr(ext, spec.build_id_fn)()
    if got != spec.build_id:
        raise RuntimeError(f"overlay op {op!r}: _C reports build {got!r}, need {spec.build_id!r}")
    with _lock:
        _checked.add(op)


def note_ran(op: str, path: str) -> None:
    """One stderr line per process and (op, path) the first time the overlay kernels run."""
    key = (op, path)
    if key in _announced:
        return
    with _lock:
        if key in _announced:
            return
        _announced.add(key)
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


__all__ = [
    "GATED_ATTN",
    "OPS",
    "OVERLAY_ENV",
    "OVERLAY_OPS_ENV",
    "OverlayOp",
    "active",
    "active_ops",
    "kernel_ids",
    "note_ran",
    "ran",
    "require",
]
