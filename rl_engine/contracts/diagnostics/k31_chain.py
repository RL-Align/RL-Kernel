# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Mismatch axes and matrix rows of the reduced Kimi-K3.1 4-layer chain (RFC #924 item 27).

Fixed replay, one factor at a time, no Cartesian product (#230 taxonomy, see
``rl_engine.contracts.diagnostics.modules``). Layers are 0-based: layer 0 is KDA + dense MLP,
layers 1-2 KDA + latent MoE, layer 3 DSA + latent MoE; the chain adds the output AttnRes, the final
norm and the selected-token logp (layer ``-1`` = global boundaries). Every ablation names the
FIRST boundary at which its injected change must be seen: ``(layer, op names)``. This module is
pure data and imports no torch; ``rl_engine.validation.k31_chain.matrix`` consumes it.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from rl_engine.contracts.diagnostics.modules import ModuleDebugAxis

MODULE = "k31_chain"
SCHEMA_VERSION = "rlkernel.k31_chain.v1"

#: Layer schedule of the reduced chain (0-based layer -> (attention, mlp)).
LAYER_PLAN = (
    ("kda", "dense"),
    ("kda", "moe"),
    ("kda", "moe"),
    ("dsa", "moe"),
)

#: Boundary names recorded for every layer, by attention kind (program order inside a layer).
COMMON_BOUNDARIES = (
    "attn_mix",
    "input_norm",
    "attn_out",
    "prefix_attn",
    "mlp_mix",
    "post_norm",
    "layer_out",
)
KDA_BOUNDARIES = (
    "q_proj", "k_proj", "v_proj", "q_conv", "k_conv", "v_conv",
    "f_a_proj", "g_raw", "beta_raw", "kda_core", "g_proj", "o_norm",
)  # fmt: skip
DSA_BOUNDARIES = (
    "q_a_proj", "q_a_norm", "q_b_proj", "kv_a_proj", "kv_a_norm", "g_proj", "index_q", "index_k",
    "index_w", "dsa_topk", "kv_b_proj", "sparse_attn", "gated_attn",
)  # fmt: skip
DENSE_BOUNDARIES = ("gate_proj", "up_proj", "situ", "down_proj")
MOE_BOUNDARIES = (
    "gate_logits", "moe_ids", "moe_weights", "down_latent", "expert_out", "moe_combine",
    "routed_norm", "routed_up", "shared_out", "moe_out",
)  # fmt: skip
GLOBAL_BOUNDARIES = ("embed", "output_mix", "final_norm", "logp")
GRAD_BOUNDARIES = ("d_embed", "d_layer_input", "d_final_hidden")

K31_CHAIN_AXES: tuple[ModuleDebugAxis, ...] = (
    ModuleDebugAxis(MODULE, "dsa_tie_rule", "DSA top-k tie rule", "dsa_topk_torch_vs_stable"),
    ModuleDebugAxis(
        MODULE, "kda_state_dtype", "KDA recurrent-state precision between calls", "kda_state_fp16"
    ),
    ModuleDebugAxis(
        MODULE, "dense_gemm", "Dense projection GEMM (default cuBLAS vs det)", "gemm_cublas_vs_det"
    ),
    ModuleDebugAxis(
        MODULE, "moe_combine_order", "MoE expert-output combine order", "combine_arrival_vs_slot"
    ),
    ModuleDebugAxis(
        MODULE, "attnres_accum", "AttnRes accumulation precision", "attnres_bf16_vs_fp32"
    ),
)


@dataclass(frozen=True)
class ChainRow:
    """One matrix row. ``expect``: bitwise (must be 0), drift (must be detected), report."""

    row_id: str
    axis_id: str | None
    label: str
    expect: str
    # which side carries the injected change: "none", "rollout" or "both"
    injected_on: str = "none"
    kind: str = "train_vs_rollout"
    first_drift_layer: int | None = None
    first_drift_ops: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.expect not in {"bitwise", "drift", "report"}:
            raise ValueError(f"unknown expectation {self.expect!r}")
        if self.injected_on not in {"none", "rollout", "both"}:
            raise ValueError(f"unknown injection side {self.injected_on!r}")
        if self.kind not in {
            "train_vs_rollout", "batch", "packing", "rerun", "backward", "reference",
        }:  # fmt: skip
            raise ValueError(f"unknown row kind {self.kind!r}")
        if self.expect == "drift" and (self.first_drift_layer is None or not self.first_drift_ops):
            raise ValueError("a drift row must name its expected first-drift (layer, ops)")


CHAIN_ROWS: tuple[ChainRow, ...] = (
    ChainRow("A0", None, "all strict: train vs rollout", "bitwise"),
    ChainRow(
        "A1", "dsa_tie_rule", "torch.topk tie rule in the DSA selector", "drift", "rollout",
        first_drift_layer=3, first_drift_ops=("dsa_topk",),
    ),
    ChainRow(
        "A2", "kda_state_dtype", "FP16 round trip of the KDA state between calls", "drift",
        "rollout", first_drift_layer=0, first_drift_ops=("kda_core",),
    ),
    ChainRow(
        "A3", "dense_gemm", "default cuBLAS GEMM for the dense projections", "drift", "both",
        first_drift_layer=0,
        first_drift_ops=("q_proj", "k_proj", "v_proj", "f_a_proj", "g_raw", "beta_raw", "g_proj"),
    ),
    ChainRow(
        "A4", "moe_combine_order", "arrival-order (expert-id) MoE combine", "drift", "rollout",
        first_drift_layer=1, first_drift_ops=("moe_combine",),
    ),
    ChainRow(
        "A5", "attnres_accum", "BF16 AttnRes accumulation", "drift", "rollout",
        first_drift_layer=0, first_drift_ops=("mlp_mix",),
    ),
    ChainRow("C0", None, "batch composition / chunk schedule", "bitwise", kind="batch"),
    ChainRow("C1", None, "request reorder (pack order, slots, pages)", "bitwise", kind="packing"),
    ChainRow("C2", None, "run-to-run", "bitwise", kind="rerun"),
    ChainRow("B0", None, "backward: composition invariance", "bitwise", kind="backward"),
    ChainRow("B1", None, "backward: request reorder", "bitwise", kind="backward"),
    ChainRow("B2", None, "backward: run-to-run", "bitwise", kind="backward"),
    ChainRow("HF", None, "strict chain vs HF-transcription reference chain", "report",
             kind="reference"),
)  # fmt: skip

_ROWS_BY_ID = MappingProxyType({r.row_id: r for r in CHAIN_ROWS})


def chain_row(row_id: str) -> ChainRow:
    try:
        return _ROWS_BY_ID[row_id]
    except KeyError as exc:
        raise ValueError(f"unknown chain row {row_id!r}") from exc


def expected_first_drift() -> dict[str, tuple[int, frozenset]]:
    return {
        r.row_id: (r.first_drift_layer, frozenset(r.first_drift_ops))
        for r in CHAIN_ROWS
        if r.expect == "drift"
    }


def boundary_sequence(num_layers: int = len(LAYER_PLAN)) -> list[tuple[int, str]]:
    """``(layer, op)`` pairs in program order: embed, every layer, then the global tail."""
    out: list[tuple[int, str]] = [(-1, "embed")]
    for li in range(num_layers):
        attn, mlp = LAYER_PLAN[li] if li < len(LAYER_PLAN) else ("kda", "moe")
        out.append((li, "attn_mix")) if li else None
        out.append((li, "input_norm"))
        out += [(li, n) for n in (KDA_BOUNDARIES if attn == "kda" else DSA_BOUNDARIES)]
        out += [(li, n) for n in ("attn_out", "prefix_attn", "mlp_mix", "post_norm")]
        out += [(li, n) for n in (DENSE_BOUNDARIES if mlp == "dense" else MOE_BOUNDARIES)]
        out.append((li, "layer_out"))
    out += [(-1, n) for n in GLOBAL_BOUNDARIES[1:]]
    return out


def k31_chain_matrix() -> dict[str, Any]:
    """Portable manifest of axes, rows and boundaries."""
    return {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE,
        "method": "fixed_replay_one_at_a_time",
        "cartesian_product": False,
        "layer_plan": [list(p) for p in LAYER_PLAN],
        "axes": [a.to_dict(row_id=f"A{i}") for i, a in enumerate(K31_CHAIN_AXES, start=1)],
        "rows": [
            {
                "row": r.row_id,
                "axis": r.axis_id,
                "label": r.label,
                "expect": r.expect,
                "injected_on": r.injected_on,
                "kind": r.kind,
                "first_drift": (
                    None
                    if r.first_drift_layer is None
                    else {"layer": r.first_drift_layer, "ops": list(r.first_drift_ops)}
                ),
            }
            for r in CHAIN_ROWS
        ],
        "boundaries": [list(b) for b in boundary_sequence()],
    }


__all__ = [
    "CHAIN_ROWS",
    "ChainRow",
    "K31_CHAIN_AXES",
    "LAYER_PLAN",
    "MODULE",
    "SCHEMA_VERSION",
    "boundary_sequence",
    "chain_row",
    "expected_first_drift",
    "k31_chain_matrix",
]
