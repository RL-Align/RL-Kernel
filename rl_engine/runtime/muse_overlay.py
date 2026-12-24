# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Opt-in Muse kernel-loop overlay switch (default OFF = the reference kernels).

``RL_KERNEL_MUSE_OVERLAY=1`` turns the overlay on. ``RL_KERNEL_MUSE_OVERLAY_OPS`` is a comma
list of overlay op names (default: every integrated op); an op not in the list runs its
reference kernel. An unknown op name raises, so a typo never silently runs the reference.

Every overlay kernel produces the same bytes as its reference kernel (the kernel loop's bit
gates against 68edae5c7). When an overlay kernel actually runs, its kernel id
(``overlay.<op>@<commit>:<symbol>``) is logged once per process and recorded; the Muse L1
model appends the recorded ids to its forward-evidence ``kernel_ids`` (the strict readback),
so a run proves which ops ran overlay. An op whose overlay does not apply to a call (for
example a bias, or a hidden size the kernel does not cover) runs the reference kernel for
that call and records nothing.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

logger = logging.getLogger(__name__)

OVERLAY_ENV = "RL_KERNEL_MUSE_OVERLAY"
OVERLAY_OPS_ENV = "RL_KERNEL_MUSE_OVERLAY_OPS"


@dataclass(frozen=True)
class OverlayKernel:
    op: str
    commit: str
    symbol: str
    kernel: str
    source: str

    @property
    def kernel_id(self) -> str:
        return f"overlay.{self.op}@{self.commit[:12]}:{self.symbol}"


INTEGRATED_OPS: dict[str, OverlayKernel] = {
    # Forward only; the backward stays the reference (projection recompute) backward.
    "lmhead_logp": OverlayKernel(
        op="lmhead_logp",
        commit="a944346a3dae0bc6ad51099a84b9754414214819",
        symbol="fused_softcap_linear_logp_wgmma_sm90",
        kernel="softcap_linear_logp_wgmma_sm90_kernel",
        source="csrc/cuda/logprob/softcap_linear_logp_wgmma_sm90.cu",
    ),
}

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"", "0", "false", "no", "off"}
_used: dict[str, str] = {}


def overlay_enabled() -> bool:
    value = os.environ.get(OVERLAY_ENV, "").strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise ValueError(f"{OVERLAY_ENV}={value!r}: expected 1/0")


def overlay_ops() -> frozenset[str]:
    """The ops the switch selects (empty when the overlay is off)."""
    if not overlay_enabled():
        return frozenset()
    raw = os.environ.get(OVERLAY_OPS_ENV)
    if raw is None or not raw.strip():
        return frozenset(INTEGRATED_OPS)
    names = frozenset(part.strip() for part in raw.split(",") if part.strip())
    unknown = sorted(names - INTEGRATED_OPS.keys())
    if unknown:
        raise ValueError(
            f"{OVERLAY_OPS_ENV} names unknown overlay ops {unknown}; "
            f"integrated: {sorted(INTEGRATED_OPS)}"
        )
    return names


def overlay_active(op: str) -> bool:
    if op not in INTEGRATED_OPS:
        raise KeyError(f"{op!r} is not an integrated overlay op")
    return op in overlay_ops()


def note_overlay_ran(op: str) -> str:
    """Record (and log once per process) that ``op`` ran its overlay kernel."""
    kernel_id = INTEGRATED_OPS[op].kernel_id
    if op not in _used:
        _used[op] = kernel_id
        logger.warning(
            "RL-Kernel Muse overlay: %s ran %s (%s, pid %d)",
            op,
            kernel_id,
            INTEGRATED_OPS[op].kernel,
            os.getpid(),
        )
    return kernel_id


def overlay_kernel_ids() -> tuple[str, ...]:
    """The kernel ids of the overlay ops that ran in this process, sorted."""
    return tuple(sorted(_used.values()))


__all__ = [
    "INTEGRATED_OPS",
    "OVERLAY_ENV",
    "OVERLAY_OPS_ENV",
    "OverlayKernel",
    "note_overlay_ran",
    "overlay_active",
    "overlay_enabled",
    "overlay_kernel_ids",
    "overlay_ops",
]
