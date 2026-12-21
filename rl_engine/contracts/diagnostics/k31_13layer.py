# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Mismatch axes and matrix rows of the Kimi-K3.1 13-layer AttnRes-boundary chain (#924 item 28).

Extends the 4-layer chain rows (:mod:`rl_engine.contracts.diagnostics.k31_chain`, item 27) to
layers 0..12 (0-based). Layer kinds follow the 1-based official ``dsa_layers`` list: DSA at 0-based
layers 3, 7 and 11, KDA elsewhere (3 KDA : 1 DSA); layer 0 has the dense MLP, the rest latent MoE.

AttnRes block boundary (``modeling_kimi_linear.py``, 0-based ``layer_idx``): a layer with
``layer_idx % attn_res_block_size == 0`` (lines 995-998) appends the prefix sum entering it to the
block history and starts a fresh prefix, so a block spans layers ``12 * b .. 12 * b + 11``. Layer 12
is therefore the first layer that reads a COMPLETED block summary: its MLP-side mix (line 1028) and
every later mix see ``[embedding, sum of layers 0..11]`` + the current prefix. The 1-based flag of
the item-07 fixture (``layer_1b % 12 == 0``) marks the LAST layer of a block (0-based 11); the
commit happens at the start of the next layer. Two boundaries are traced for this state, in
addition to the per-layer boundaries of item 27 (layer ``-1`` = global):

* ``block_commit`` -- the prefix sum that becomes a block summary (recorded at commit layers);
* ``history`` -- the block history exactly as the mixes of that layer read it, zero padded to a
  fixed number of slots (recorded for every layer after the commit step).

Every ablation names the FIRST boundary at which its change must be seen. Pure data, no torch.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any

from rl_engine.contracts.diagnostics import k31_chain as base
from rl_engine.contracts.diagnostics.modules import ModuleDebugAxis
from rl_engine.validation.k31_capacity_fixture.capacity import KIMI_K31_OFFICIAL_DSA_LAYERS_1BASED

MODULE = "k31_13layer"
SCHEMA_VERSION = "rlkernel.k31_13layer.v1"
NUM_LAYERS = 13
ATTN_RES_BLOCK = 12
INDEX_TOPK = 2048


def layer_plan(num_layers: int = NUM_LAYERS) -> tuple[tuple[str, str], ...]:
    """0-based layer -> (attention kind, mlp kind) from the official 1-based DSA layer list."""
    return tuple(
        (
            "dsa" if (i + 1) in KIMI_K31_OFFICIAL_DSA_LAYERS_1BASED else "kda",
            "dense" if i == 0 else "moe",
        )
        for i in range(num_layers)
    )


LAYER_PLAN_13L = layer_plan()
DSA_LAYERS_0BASED = tuple(i for i, (a, _) in enumerate(LAYER_PLAN_13L) if a == "dsa")
#: 0-based layers that commit a block summary (``layer_idx % 12 == 0``) among layers 0..12
COMMIT_LAYERS = tuple(i for i in range(NUM_LAYERS) if i % ATTN_RES_BLOCK == 0)
#: 0-based layer whose MLP-side mix first reads a completed (non-embedding) block summary
FIRST_COMPLETED_BLOCK_READER = ATTN_RES_BLOCK

HISTORY_BOUNDARIES = ("block_commit", "history")

NEW_AXES: tuple[ModuleDebugAxis, ...] = (
    ModuleDebugAxis(
        MODULE, "attnres_commit_layer", "AttnRes block-summary commit layer", "commit_off_by_one"
    ),
    ModuleDebugAxis(
        MODULE, "attnres_history_order", "AttnRes block-history gather order", "history_order"
    ),
    ModuleDebugAxis(
        MODULE, "dsa_history_window", "DSA top-k candidate history (full vs last 2048)",
        "topk_history_truncated",
    ),
)  # fmt: skip
K31_13L_AXES: tuple[ModuleDebugAxis, ...] = base.K31_CHAIN_AXES + NEW_AXES

ChainRow = base.ChainRow

_NEW_ROWS: tuple[ChainRow, ...] = (
    ChainRow(
        "A6", "attnres_commit_layer", "block summary committed one layer LATE", "drift",
        "rollout", first_drift_layer=12, first_drift_ops=("history",),
    ),
    ChainRow(
        "A6b", "attnres_commit_layer", "block summary committed one layer EARLY", "drift",
        "rollout", first_drift_layer=11, first_drift_ops=("history",),
    ),
    ChainRow(
        "A7", "attnres_history_order", "block history gathered in reverse (newest-first) order",
        "drift", "rollout", first_drift_layer=12, first_drift_ops=("history",),
    ),
    ChainRow(
        "A8", "dsa_history_window", "top-k over a history truncated to the last 2048 keys",
        "drift", "rollout", first_drift_layer=3, first_drift_ops=("dsa_topk",),
    ),
)  # fmt: skip

#: A0-A5, C0-C2, B0-B2, HF of item 27 (same expectations on the 13-layer chain) + A6/A6b/A7/A8
CHAIN_ROWS_13L: tuple[ChainRow, ...] = base.CHAIN_ROWS[:6] + _NEW_ROWS + base.CHAIN_ROWS[6:]

_ROWS_BY_ID = MappingProxyType({r.row_id: r for r in CHAIN_ROWS_13L})


def chain_row_13l(row_id: str) -> ChainRow:
    try:
        return _ROWS_BY_ID[row_id]
    except KeyError as exc:
        raise ValueError(f"unknown 13-layer chain row {row_id!r}") from exc


def expected_first_drift_13l() -> dict[str, tuple[int, frozenset]]:
    return {
        r.row_id: (r.first_drift_layer, frozenset(r.first_drift_ops))
        for r in CHAIN_ROWS_13L
        if r.expect == "drift"
    }


def boundary_sequence_13l(num_layers: int = NUM_LAYERS) -> list[tuple[int, str]]:
    """``(layer, op)`` in program order, including the AttnRes history boundaries."""
    out: list[tuple[int, str]] = [(-1, "embed")]
    for li in range(num_layers):
        attn, mlp = layer_plan(num_layers)[li]
        if li:
            out.append((li, "attn_mix"))
        if li % ATTN_RES_BLOCK == 0:
            out.append((li, "block_commit"))
        out.append((li, "history"))
        out.append((li, "input_norm"))
        out += [(li, n) for n in (base.KDA_BOUNDARIES if attn == "kda" else base.DSA_BOUNDARIES)]
        out += [(li, n) for n in ("attn_out", "prefix_attn", "mlp_mix", "post_norm")]
        dense = base.DENSE_BOUNDARIES if mlp == "dense" else base.MOE_BOUNDARIES
        out += [(li, n) for n in dense]
        out.append((li, "layer_out"))
    out += [(-1, n) for n in base.GLOBAL_BOUNDARIES[1:]]
    return out


def k31_13layer_matrix() -> dict[str, Any]:
    """Portable manifest of axes, rows, layer plan and boundaries."""
    return {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE,
        "method": "fixed_replay_one_at_a_time",
        "cartesian_product": False,
        "layer_plan": [list(p) for p in LAYER_PLAN_13L],
        "dsa_layers_0based": list(DSA_LAYERS_0BASED),
        "attn_res_block_size": ATTN_RES_BLOCK,
        "commit_layers": list(COMMIT_LAYERS),
        "first_completed_block_reader": FIRST_COMPLETED_BLOCK_READER,
        "index_topk": INDEX_TOPK,
        "axes": [a.to_dict(row_id=f"A{i}") for i, a in enumerate(K31_13L_AXES, start=1)],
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
            for r in CHAIN_ROWS_13L
        ],
        "boundaries": [list(b) for b in boundary_sequence_13l()],
    }


__all__ = [
    "ATTN_RES_BLOCK",
    "CHAIN_ROWS_13L",
    "COMMIT_LAYERS",
    "DSA_LAYERS_0BASED",
    "FIRST_COMPLETED_BLOCK_READER",
    "HISTORY_BOUNDARIES",
    "K31_13L_AXES",
    "LAYER_PLAN_13L",
    "MODULE",
    "NUM_LAYERS",
    "SCHEMA_VERSION",
    "boundary_sequence_13l",
    "chain_row_13l",
    "expected_first_drift_13l",
    "k31_13layer_matrix",
    "layer_plan",
]
