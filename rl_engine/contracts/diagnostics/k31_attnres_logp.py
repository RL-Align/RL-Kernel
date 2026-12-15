# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Mismatch axes and ablation rows of the Kimi-K3.1 output chain (RFC #924 item 51).

The chain ``AttnRes mix -> RMSNorm -> LM head -> selected log-prob`` follows the #230 taxonomy
(``rl_engine.contracts.diagnostics.modules``): fixed replay, one factor at a time, no Cartesian
product. Each row names a *train* configuration (one full packed batch, with grad) and a
*rollout* configuration (decode/prefill slices of 1/7/64 tokens, no grad) as
``ChainConfig`` keyword arguments (``rl_engine.ops.norm.attn_res_logp_chain``). This module is
pure data and imports no torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from rl_engine.contracts.diagnostics.modules import ModuleDebugAxis

MODULE = "k31_attnres_logp"
SCHEMA_VERSION = "rlkernel.k31_attnres_logp.v1"

#: Operator boundaries of the chain in execution order; the first divergent boundary of a row
#: is the earliest one on which train and rollout differ.
BOUNDARIES = ("out", "x", "logits", "logp")

#: Rollout slice sizes (tokens per step, cycled), the decode/prefill shapes of the ablation.
ROLLOUT_CHUNKS = (1, 7, 64)

K31_ATTNRES_LOGP_AXES: tuple[ModuleDebugAxis, ...] = (
    ModuleDebugAxis(
        MODULE, "attnres_impl", "AttnRes mix implementation", "attn_res_native_vs_strict"
    ),
    ModuleDebugAxis(
        MODULE, "norm_impl", "Output RMSNorm implementation", "rmsnorm_native_vs_strict"
    ),
    ModuleDebugAxis(
        MODULE, "lm_head_gemm", "LM-head GEMM (cuBLAS vs deterministic)", "lm_head_cublas_vs_det"
    ),
    ModuleDebugAxis(
        MODULE, "logp_impl", "Selected log-softmax implementation", "log_softmax_native_vs_strict"
    ),
    ModuleDebugAxis(
        MODULE, "fusion_boundary", "Fused vs unfused strict paths", "fused_vs_unfused_strict"
    ),
)


@dataclass(frozen=True)
class AblationRow:
    """One ablation row: ``train`` and ``rollout`` are ``ChainConfig`` kwargs."""

    row_id: str
    axis_id: str | None
    label: str
    train: tuple[tuple[str, Any], ...]
    rollout: tuple[tuple[str, Any], ...]
    # "bitwise": must be 0; "drift": a non-zero signature is the expected outcome;
    # "report": bitwise or not is reported (and explained), neither fails
    expect: str
    # "train_vs_rollout" (A rows), "batch" (C0), "packing" (C1), "rerun" (C2)
    kind: str = "train_vs_rollout"

    def __post_init__(self) -> None:
        if self.expect not in {"bitwise", "drift", "report"}:
            raise ValueError(f"unknown expectation {self.expect!r}")
        if self.kind not in {"train_vs_rollout", "batch", "packing", "rerun"}:
            raise ValueError(f"unknown row kind {self.kind!r}")

    def train_kwargs(self) -> dict[str, Any]:
        return dict(self.train)

    def rollout_kwargs(self) -> dict[str, Any]:
        return dict(self.rollout)


def _kw(**kw: Any) -> tuple[tuple[str, Any], ...]:
    return tuple(sorted(kw.items()))


_STRICT = _kw()

ABLATION_ROWS: tuple[AblationRow, ...] = (
    AblationRow("A0", None, "all strict", _STRICT, _STRICT, "bitwise"),
    AblationRow(
        "A1",
        "attnres_impl",
        "AttnRes native (NeMo eager) on the train side",
        _kw(attnres="nemo_eager"),
        _STRICT,
        "drift",
    ),
    AblationRow(
        "A1t",
        "attnres_impl",
        "AttnRes native (NeMo Triton) on the train side",
        _kw(attnres="nemo_triton"),
        _STRICT,
        "drift",
    ),
    AblationRow(
        "A2",
        "norm_impl",
        "RMSNorm native (torch) on the train side",
        _kw(norm="native"),
        _STRICT,
        "drift",
    ),
    AblationRow(
        "A3",
        "lm_head_gemm",
        "LM-head cuBLAS on the train side, deterministic on rollout",
        _kw(lm_head="cublas"),
        _STRICT,
        "drift",
    ),
    AblationRow(
        "A4",
        "logp_impl",
        "native log_softmax on the train side, strict logp on rollout",
        _kw(logp="native"),
        _STRICT,
        "drift",
    ),
    AblationRow(
        "A5a",
        "fusion_boundary",
        "fused AttnRes+norm kernel (rollout) vs unfused strict (train)",
        _STRICT,
        _kw(fuse_attn_norm=True),
        "bitwise",
    ),
    AblationRow(
        "A5b",
        "fusion_boundary",
        "fused linear_logp (rollout) vs lm_head-then-logp (train), both strict",
        _STRICT,
        _kw(fuse_linear_logp=True),
        "report",
    ),
    AblationRow(
        "A5c",
        "fusion_boundary",
        "both fused (rollout) vs fully unfused strict (train)",
        _STRICT,
        _kw(fuse_attn_norm=True, fuse_linear_logp=True),
        "report",
    ),
    AblationRow(
        "C0",
        None,
        "batch invariance (strict, chunks 1/7/64 vs one batch)",
        _STRICT,
        _STRICT,
        "bitwise",
        "batch",
    ),
    AblationRow(
        "C1",
        None,
        "token-position / packing invariance (strict)",
        _STRICT,
        _STRICT,
        "bitwise",
        "packing",
    ),
    AblationRow("C2", None, "run-to-run (strict, fwd+bwd)", _STRICT, _STRICT, "bitwise", "rerun"),
)

_ROWS_BY_ID = MappingProxyType({r.row_id: r for r in ABLATION_ROWS})


def ablation_row(row_id: str) -> AblationRow:
    try:
        return _ROWS_BY_ID[row_id]
    except KeyError as exc:
        raise ValueError(f"unknown ablation row {row_id!r}") from exc


def k31_attnres_logp_matrix() -> dict[str, Any]:
    """Portable manifest (same method and edges as ``module_debug_matrix``)."""
    return {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE,
        "method": "fixed_replay_one_at_a_time",
        "cartesian_product": False,
        "boundaries": list(BOUNDARIES),
        "rollout_chunks": list(ROLLOUT_CHUNKS),
        "axes": [a.to_dict(row_id=f"A{i}") for i, a in enumerate(K31_ATTNRES_LOGP_AXES, start=1)],
        "rows": [
            {
                "row": r.row_id,
                "axis": r.axis_id,
                "label": r.label,
                "train": dict(r.train),
                "rollout": dict(r.rollout),
                "expect": r.expect,
                "kind": r.kind,
            }
            for r in ABLATION_ROWS
        ],
    }


__all__ = [
    "ABLATION_ROWS",
    "AblationRow",
    "BOUNDARIES",
    "K31_ATTNRES_LOGP_AXES",
    "MODULE",
    "ROLLOUT_CHUNKS",
    "SCHEMA_VERSION",
    "ablation_row",
    "k31_attnres_logp_matrix",
]
