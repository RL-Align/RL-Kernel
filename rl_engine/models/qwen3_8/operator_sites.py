# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Operator inventory of a Qwen3.8-27B layer stack, for operator traces (RFC #954 row 04).

One site per operator and tensor role, in the families of the RFC section 5 work items. The
layer schedule comes from the row 02 fingerprint, so a slice of ``n`` layers lists exactly the
sites of the checkpoint's first ``n`` layers.

    python -m rl_engine.models.qwen3_8.operator_sites --num-layers 4 train.json rollout.json

The command always checks: it raises under strict (``--mode``, else RL_KERNEL_MODE, which
defaults to strict), otherwise it audits and exits 1 on any problem.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable

from rl_engine.models.qwen3_8.arch_fingerprint import load_arch_fingerprint
from rl_engine.runtime.policy import rl_kernel_mode_policy
from rl_engine.runtime.provenance.operator_trace import (
    OPTIONAL_PHASES,
    SIDE_PHASES,
    OperatorSite,
    check_operator_trace,
    load_records,
)

GDN_LAYER = "linear_attention"
ATTENTION_LAYER = "full_attention"
MODEL_SCOPE = "model"

# (family, tensor_role) in execution order.
_PRE = (("rmsnorm", "input"),)
_GDN = (
    ("dense_gemm", "in_proj_qkv"),
    ("dense_gemm", "in_proj_z"),
    ("dense_gemm", "in_proj_b"),
    ("dense_gemm", "in_proj_a"),
    ("gdn_causal_conv", "qkv"),
    ("gdn_gates_l2norm", "gates"),
    ("gdn_gates_l2norm", "qk_l2norm"),
    ("gdn_recurrence", "state"),
    ("gdn_gated_norm", "core_output"),
    ("dense_gemm", "out_proj"),
)
_ATTENTION = (
    ("dense_gemm", "q_proj"),  # query and output gate
    ("dense_gemm", "k_proj"),
    ("dense_gemm", "v_proj"),
    ("qk_rmsnorm", "q"),
    ("qk_rmsnorm", "k"),
    ("partial_mrope", "qk"),
    ("attention_core", "qkv"),
    ("attn_output_gate", "output"),
    ("dense_gemm", "o_proj"),
)
_POST = (
    ("rmsnorm", "post_attention"),
    ("swiglu_ffn", "gate_up"),
    ("swiglu_ffn", "down"),
)
_HEAD = (("embedding", "tokens"),)
_TAIL = (("rmsnorm", "final"), ("lm_head_selected_logp", "logp"))

_STATE_SLOT_FAMILIES = {"gdn_causal_conv", "gdn_recurrence"}
_KV_PAGE_FAMILIES = {"attention_core"}


def _site(
    side: str, phase: str, layer_id: int | None, layer_type: str, operator: tuple[str, str]
) -> OperatorSite:
    family, role = operator
    stateful = side == "rollout"
    return OperatorSite(
        side=side,
        phase=phase,
        layer_id=layer_id,
        layer_type=layer_type,
        family=family,
        tensor_role=role,
        needs_state_slot=stateful and family in _STATE_SLOT_FAMILIES,
        needs_kv_page=stateful and family in _KV_PAGE_FAMILIES,
    )


def layer_types(num_layers: int) -> list[str]:
    types = load_arch_fingerprint().text_config["layer_types"]
    if not 1 <= num_layers <= len(types):
        raise ValueError(f"num_layers must be in 1..{len(types)}")
    return list(types[:num_layers])


def operator_sites(
    num_layers: int, sides: Iterable[str] = tuple(SIDE_PHASES)
) -> list[OperatorSite]:
    """Sites of the first ``num_layers`` layers, including the optional rollout phase."""

    types = layer_types(num_layers)
    sites: list[OperatorSite] = []
    for side in sides:
        for phase in SIDE_PHASES[side] + OPTIONAL_PHASES[side]:
            sites += [_site(side, phase, None, MODEL_SCOPE, op) for op in _HEAD]
            for layer_id, kind in enumerate(types):
                if kind not in (GDN_LAYER, ATTENTION_LAYER):
                    raise ValueError(f"layer {layer_id}: unknown layer type {kind!r}")
                mixer = _GDN if kind == GDN_LAYER else _ATTENTION
                sites += [_site(side, phase, layer_id, kind, op) for op in _PRE + mixer + _POST]
            sites += [_site(side, phase, None, MODEL_SCOPE, op) for op in _TAIL]
    return sites


def operator_families(num_layers: int) -> set[str]:
    return {site.family for site in operator_sites(num_layers)}


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check Qwen3.8 operator traces")
    parser.add_argument("traces", nargs="+", help="operator trace JSON files")
    parser.add_argument("--num-layers", type=int, required=True)
    parser.add_argument("--side", action="append", choices=sorted(SIDE_PHASES))
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument(
        "--mode",
        choices=("strict", "audit"),
        help="default: strict if RL_KERNEL_MODE is strict or unset, else audit",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    sides = tuple(args.side) if args.side else tuple(SIDE_PHASES)
    # The library check is skipped under auto and off; a check command must not report that
    # as a clean trace.
    strict = rl_kernel_mode_policy(args.mode).require_complete_trace
    problems = check_operator_trace(
        load_records(args.traces),
        operator_sites(args.num_layers, sides),
        world_size=args.world_size,
        mode="strict" if strict else "audit",
    )
    for problem in problems:
        print(problem)
    print(f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
