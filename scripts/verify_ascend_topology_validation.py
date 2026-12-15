#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CLI verification harness for Issue #563 Task 28 (Multi-device/topology validation).

Executes deterministic TP/CP/EP validation workloads (Tasks 23-25 primitives) across
explicit 2D/3D process-group meshes, aggregates ALL ranks' records fail-closed, and
emits both a machine-readable JSON report and a concise summary table strictly
separating ``validated_configurations`` from ``unvalidated_or_skipped_configurations``.

Examples
--------
Run progression matrix up to world_size=4 on CPU/Gloo:
    PYTHONPATH=. python3 scripts/verify_ascend_topology_validation.py \
        --backend gloo --world-size 4 --output-json /tmp/task28_gloo_ws4_report.json

Run one explicit topology (TP2 x EP2 on 4 ranks, P2P transport):
    PYTHONPATH=. python3 scripts/verify_ascend_topology_validation.py \
        --backend gloo --world-size 4 --tp 2 --cp 1 --ep 2 --transport-mode p2p

Run on real Ascend NPU hardware (8 NPUs, HCCL):
    PYTHONPATH=. python3 scripts/verify_ascend_topology_validation.py \
        --backend hccl --world-size 8 --matrix --output-json /tmp/task28_hccl_ws8_report.json
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from rl_engine.contracts.collectives import CollectiveOrder
from rl_engine.validation.distributed.ascend_runner import (
    DEFAULT_WORKER_TIMEOUT_SECONDS,
    run_ascend_topology_validation,
)
from rl_engine.validation.distributed.ascend_topology import (
    SUPPORTED_BACKENDS,
    SUPPORTED_DTYPES,
    SUPPORTED_REDUCTION_ORDERS,
    AscendTopologySpec,
    TopologyValidationError,
    build_progression_matrix,
    format_summary_table,
    infer_execution_scope,
    load_preset_topologies,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Task 28 multi-device/topology validation harness for Ascend TP/CP/EP."
    )
    parser.add_argument(
        "--backend",
        choices=SUPPORTED_BACKENDS,
        default="gloo",
        help="Distributed backend: 'gloo' (CPU simulation) or 'hccl' (Ascend NPU hardware).",
    )
    parser.add_argument(
        "--world-size",
        type=int,
        default=4,
        help="Available world size on this run (e.g. 2, 4, 8).",
    )
    parser.add_argument(
        "--num-nodes",
        type=int,
        default=1,
        help="Number of nodes in the run (default: 1).",
    )
    parser.add_argument(
        "--devices-per-node",
        type=int,
        default=None,
        help="Devices per node (defaults to world_size // num_nodes).",
    )
    parser.add_argument(
        "--matrix",
        action="store_true",
        help="Run the full progression matrix (default when --tp/--cp/--ep/--preset are omitted).",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default=None,
        help=(
            "Path to a JSON topology preset "
            "(e.g. configs/suites/ws2/ascend_topology_validation_matrix.json)."
        ),
    )
    parser.add_argument("--tp", type=int, default=None, help="Explicit TP size.")
    parser.add_argument("--cp", type=int, default=None, help="Explicit CP size.")
    parser.add_argument("--ep", type=int, default=None, help="Explicit EP size.")
    parser.add_argument(
        "--transport-mode",
        choices=("all_to_all", "p2p", "both"),
        default="all_to_all",
        help="EP transport mode to validate ('all_to_all', 'p2p', or 'both').",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bf16",
        help=f"Wire dtype or comma-separated list from {SUPPORTED_DTYPES} (default: bf16).",
    )
    parser.add_argument(
        "--num-experts",
        type=int,
        default=None,
        help="Number of MoE experts for explicit --tp/--cp/--ep mode (default: max(8, ep * 2)).",
    )
    parser.add_argument("--top-k", type=int, default=2, help="MoE top-k slots per token.")
    parser.add_argument("--hidden-dim", type=int, default=32, help="Hidden dimension.")
    parser.add_argument(
        "--order",
        choices=SUPPORTED_REDUCTION_ORDERS,
        default=CollectiveOrder.FIXED_TREE_PER_ADD_ROUND_V1.value,
        help="Deterministic TP float-sum reduction order.",
    )
    parser.add_argument(
        "--strict",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Strict fail-closed mode: fail on any raw bit mismatch, missing rank, or fallback.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=DEFAULT_WORKER_TIMEOUT_SECONDS,
        help="Per-configuration worker timeout in seconds before deterministic termination.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to write the machine-readable JSON validation report.",
    )
    return parser.parse_args(argv)


def _resolve_topologies(args: argparse.Namespace) -> list[AscendTopologySpec]:
    explicit_dims = (args.tp, args.cp, args.ep)
    has_explicit = any(v is not None for v in explicit_dims)

    if args.preset is not None and (args.matrix or has_explicit):
        raise TopologyValidationError("--preset cannot be combined with --matrix or --tp/--cp/--ep")
    if args.matrix and has_explicit:
        raise TopologyValidationError("--matrix cannot be combined with explicit --tp/--cp/--ep")

    if args.preset is not None:
        loaded = load_preset_topologies(args.preset)
        # Unify strictness across CLI flags and preset configs:
        # --strict overrides strict=false in presets; --no-strict propagates uniformly.
        return [replace(spec, strict=bool(args.strict)) for spec in loaded]

    transport_modes = (
        ("all_to_all", "p2p") if args.transport_mode == "both" else (args.transport_mode,)
    )
    dtypes = [d.strip() for d in args.dtype.split(",") if d.strip()]
    if not dtypes:
        raise TopologyValidationError("--dtype must specify at least one dtype")

    topologies: list[AscendTopologySpec] = []
    if has_explicit:
        tp = 1 if args.tp is None else int(args.tp)
        cp = 1 if args.cp is None else int(args.cp)
        ep = 1 if args.ep is None else int(args.ep)
        if args.world_size % args.num_nodes != 0:
            raise TopologyValidationError(
                f"world_size ({args.world_size}) must be divisible by num_nodes ({args.num_nodes})"
            )
        dev_per_node = (
            args.devices_per_node
            if args.devices_per_node is not None
            else args.world_size // args.num_nodes
        )
        scope = infer_execution_scope(backend=args.backend, num_nodes=args.num_nodes)
        num_experts = args.num_experts if args.num_experts is not None else max(8, ep * 2)
        for mode in transport_modes:
            for dtype in dtypes:
                topologies.append(
                    AscendTopologySpec(
                        num_nodes=args.num_nodes,
                        devices_per_node=dev_per_node,
                        world_size=args.world_size,
                        tp_size=tp,
                        cp_size=cp,
                        ep_size=ep,
                        backend=args.backend,
                        transport_mode=mode,
                        dtype=dtype,
                        execution_scope=scope,
                        num_experts=num_experts,
                        top_k=args.top_k,
                        hidden_dim=args.hidden_dim,
                        reduction_order=args.order,
                        strict=args.strict,
                    )
                )
        return topologies

    # Default or --matrix: build progression matrix for every requested (transport_mode, dtype).
    for mode in transport_modes:
        for dtype in dtypes:
            topologies.extend(
                build_progression_matrix(
                    backend=args.backend,
                    transport_mode=mode,
                    dtype=dtype,
                    include_npu_targets=True,
                    include_multi_node_targets=True,
                    strict=args.strict,
                )
            )
    return topologies


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        topologies = _resolve_topologies(args)
        report = run_ascend_topology_validation(
            topologies,
            requested_backend=args.backend,
            requested_world_size=args.world_size,
            available_num_nodes=args.num_nodes,
            strict=args.strict,
            timeout_seconds=args.timeout_seconds,
        )
    except TopologyValidationError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report.to_json(indent=2) + "\n", encoding="utf-8")

    print(format_summary_table(report))
    if args.output_json:
        print(f"\nJSON report written to: {args.output_json}")

    return 0 if report.overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
